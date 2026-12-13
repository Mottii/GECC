import hmac
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.inference import ArtifactNotReadyError, CancerInferenceEngine, InvalidInputError
from app.schemas import (
    ExpressionInput,
    PredictionResponse,
    ChatRequest,
    ChatResponse,
    FileUploadResponse,
)
from app.ai.providers import OfflineBioAgentProvider, UnsafeEndpointError, registry
from app.ai.pipeline import ClinicalInterpretationAgent
from app.ai.file_parser import parse_attached_file
from src.utils.config import DEMO_PROFILES_PATH, PCA_REFERENCE_PATH

load_dotenv()

logger = logging.getLogger(__name__)
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

app = FastAPI(
    title="Gene Expression Cancer Classifier API",
    description="Predict cancer type from RNA-Seq gene expression data.",
    version="1.0.0",
)

_raw_origins = os.environ.get(
    "CORS_ALLOWED_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000",
)
ALLOWED_ORIGINS = [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Reload-Token"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

engine = CancerInferenceEngine()


@app.get("/")
def root():
    return {"message": "Gene Expression Cancer Classifier API", "docs": "/docs", "frontend": "/frontend/index.html"}


@app.get("/health")
def health():
    return {
        "status": "ok" if engine.model_loaded else "setup_required",
        "model_loaded": engine.model_loaded,
        "detail": engine.readiness_message(),
        "model_metadata": engine.model_metadata(),
    }


@app.post("/reload")
def reload_artifacts(request: Request):
    expected_token = os.environ.get("RELOAD_API_TOKEN", "").strip()
    if expected_token:
        provided = request.headers.get("x-reload-token", "")
        if not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=403, detail="Forbidden: invalid or missing reload token.")
    else:
        client_host = request.client.host if request.client else ""
        if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
            raise HTTPException(
                status_code=403,
                detail="Forbidden: reload endpoint is restricted to local access.",
            )
    engine.reload()
    return health()


@app.get("/classes")
def get_classes():
    return {"classes": engine.class_names}


@app.get("/features")
def get_features():
    return {"feature_names": engine.feature_names, "count": len(engine.feature_names)}


@app.get("/metadata")
def get_metadata():
    return {"model_metadata": engine.model_metadata()}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ExpressionInput):
    if not engine.model_loaded:
        raise HTTPException(status_code=503, detail=engine.readiness_message())
    
    val = payload.gene_values
    if isinstance(val, list):
        if len(val) != len(engine.feature_names) and len(val) != 20531:
            raise HTTPException(
                status_code=422,
                detail=f"Expected {len(engine.feature_names)} features (or 20,531 raw features), got {len(val)}",
            )
    elif isinstance(val, dict):
        if not val:
            raise HTTPException(status_code=422, detail="gene_values dictionary cannot be empty.")
    else:
        raise HTTPException(status_code=422, detail="gene_values must be a list of floats or a dictionary.")

    try:
        result = engine.predict(payload.gene_values)
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InvalidInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(sample_id=payload.sample_id, **result)


@app.get("/pca_reference")
def get_pca_reference():
    if not PCA_REFERENCE_PATH.exists():
        return []
    try:
        with PCA_REFERENCE_PATH.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        logger.exception("Failed to load PCA references.")
        raise HTTPException(status_code=500, detail="Failed to load PCA references.") from exc


@app.get("/demo_profiles")
def get_demo_profiles():
    if not DEMO_PROFILES_PATH.exists():
        return {}
    try:
        with DEMO_PROFILES_PATH.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        logger.exception("Failed to load demo profiles.")
        raise HTTPException(status_code=500, detail="Failed to load demo profiles.") from exc


# -------------------------------------------------------------------------
# AI Architecture & Pipeline Endpoints
# -------------------------------------------------------------------------

@app.get("/ai/providers")
def get_ai_providers():
    """List available AI model providers and default resolution status."""
    return {
        "providers": registry.list_providers(),
        "active_default": registry.resolve_provider_name(),
    }


@app.post("/chat/upload", response_model=FileUploadResponse)
async def upload_chat_file(request: Request):
    """Upload and profile an attached clinical note or expression table for chat."""
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type:
        form = await request.form()
        uploaded_file = form.get("file")
        if not uploaded_file or not hasattr(uploaded_file, "filename"):
            raise HTTPException(status_code=400, detail="No file field uploaded in form data.")
        filename = uploaded_file.filename or "uploaded_file.txt"
        raw_bytes = await uploaded_file.read()
        if len(raw_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB size limit.")
        content = raw_bytes.decode("utf-8", errors="replace")
    elif "application/json" in content_type:
        raw_body = await request.body()
        if len(raw_body) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB size limit.")
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON payload must be an object.")
        filename = data.get("filename", "uploaded_file.txt")
        content = data.get("content", "")
        if not isinstance(filename, str) or not isinstance(content, str):
            raise HTTPException(status_code=400, detail="filename and content must be strings.")
    else:
        filename = "attached_file.txt"
        body = await request.body()
        if len(body) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB size limit.")
        content = body.decode("utf-8", errors="replace")

    res = parse_attached_file(
        filename=filename,
        content=content,
        feature_names=engine.feature_names if engine.model_loaded else None,
    )

    return FileUploadResponse(
        filename=res.filename,
        file_type=res.file_type,
        file_size_bytes=res.file_size_bytes,
        summary_text=res.summary_text,
        detected_entities=res.detected_entities,
        tabular_stats=res.tabular_stats,
        matched_genes=res.matched_genes,
        warnings=res.warnings,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """Multi-provider AI interpretation of predictions and attached files."""
    agent = ClinicalInterpretationAgent(
        provider_registry=registry,
        feature_names=engine.feature_names if engine.model_loaded else None,
    )
    try:
        return agent.run(payload)
    except UnsafeEndpointError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def generate_local_fallback_response(message: str, prediction: dict | None) -> str:
    """Backward-compatible fallback clinical reasoning engine."""
    agent_provider = OfflineBioAgentProvider()
    return agent_provider.interpret(message, prediction)
