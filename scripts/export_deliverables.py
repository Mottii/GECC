"""Generate formatted Capstone submission deliverables from verified project artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptxInches, Pt as PptxPt

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "data" / "processed" / "reports"
ARTIFACTS_DIR = ROOT / "models" / "artifacts"
DELIVERABLES_DIR = ROOT / "deliverables"

NAVY_HEX = "0F172A"
SLATE_HEX = "1E293B"
TEAL_HEX = "0D9488"
LIGHT_BG_HEX = "F8FAFC"
BORDER_HEX = "CBD5E1"

TEST_BASELINE_METRICS = {
    "logistic_regression": {"label": "Logistic Regression", "acc": 0.9938, "f1": 0.9947, "errors": 1},
    "hist_gradient_boosting": {"label": "HistGradientBoosting", "acc": 0.9876, "f1": 0.9893, "errors": 2},
    "svm": {"label": "SVM (RBF)", "acc": 0.9876, "f1": 0.9848, "errors": 2},
    "random_forest": {"label": "Random Forest (300 trees)", "acc": 0.9876, "f1": 0.9893, "errors": 2},
}


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _fmt_pct_pm(metric: dict[str, float]) -> str:
    return f"{metric['mean'] * 100:.2f}% +/- {metric['std'] * 100:.2f}%"


def _fmt_dec_pm(metric: dict[str, float]) -> str:
    return f"{metric['mean']:.4f} +/- {metric['std']:.4f}"


# ---------------------------------------------------------------------------
# Word (.docx) Helpers
# ---------------------------------------------------------------------------


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table, color_hex: str = BORDER_HEX) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _configure_docx_document(doc: Document) -> None:
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def _add_doc_banner(doc: Document, title: str, subtitle: str, meta: str) -> None:
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.cell(0, 0)
    cell.width = Inches(6.8)
    _set_cell_shading(cell, NAVY_HEX)
    _set_cell_margins(cell, top=180, bottom=180, left=220, right=220)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    r_title = p.add_run(title)
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(18)
    r_title.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p_sub = cell.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(4)
    r_sub = p_sub.add_run(subtitle)
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(11.5)
    r_sub.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    p_meta = cell.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(0)
    r_meta = p_meta.add_run(meta)
    r_meta.font.name = "Calibri"
    r_meta.font.size = Pt(9.5)
    r_meta.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(4)
    spacer.paragraph_format.space_after = Pt(4)


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def _add_subsection_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x0D, 0x94, 0x88)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    if lead:
        r_lead = p.add_run(lead)
        r_lead.bold = True
        r_lead.font.size = Pt(10.5)
    r_txt = p.add_run(text)
    r_txt.font.size = Pt(10.5)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    align_cols: list[WD_ALIGN_PARAGRAPH] | None = None,
) -> None:
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    for c_idx, header in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.width = Inches(col_widths[c_idx])
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if align_cols:
            p.alignment = align_cols[c_idx]
        run = p.add_run(header)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows, start=1):
        bg = LIGHT_BG_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.width = Inches(col_widths[c_idx])
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=75, bottom=75, left=100, right=100)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if align_cols:
                p.alignment = align_cols[c_idx]
            run = p.add_run(val)
            run.font.size = Pt(9.5)
            if c_idx == 0:
                run.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(2)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.6) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Expected report figure missing: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.size = Pt(9.0)
    r_cap.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def export_action_plan(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Create Capstone Action Plan.docx matching ACTION_PLAN.md and template rubric."""
    doc = Document()
    _configure_docx_document(doc)

    _add_doc_banner(
        doc,
        "Action Plan — DetectAI",
        "Gene Expression Cancer Classification (Track 2: Deep Learning with Classic ML Benchmarking)",
        "Author: Almaz  |  Dataset: UCI TCGA-PANCAN-HiSeq (801 x 20,531)  |  Repository: github.com/Mottii/GECC",
    )

    _add_section_heading(doc, "1. Project Charter")
    charter_rows = [
        ["Project Name", "DetectAI — Gene Expression Cancer Classification"],
        ["Selected Track", "Track 2 — Deep Learning (with Classic ML Track 1 Benchmarking)"],
        [
            "Problem Statement",
            "Identify primary cancer origin across five tumor cohorts from high-dimensional RNA-Seq expression profiles (20,531 features) while avoiding data leakage and uncalibrated softmax overconfidence.",
        ],
        [
            "Target User",
            "Bioinformaticians and clinical researchers who need an interactive prototype to classify tumor RNA-Seq samples, review calibrated uncertainty and OOD anomaly flags, and inspect driving gene attributions.",
        ],
        [
            "Data Source",
            "UCI Machine Learning Repository: TCGA-PANCAN-HiSeq (801 patient samples x 20,531 anonymized gene_XXXX features, 0 missing values, log2(RSEM+1) scale). Classes (3.85:1 ratio): BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78).",
        ],
        [
            "Preprocessing & Input",
            f"Stratified 80/20 split ({manifest['dataset']['train_shape'][0]} train / {manifest['dataset']['test_shape'][0]} test, seed={manifest['seed']}) strictly prior to median imputation, top-{manifest['dataset']['feature_count']} variance feature selection, StandardScaler, and 2D PCA.",
        ],
        [
            "Model Output",
            "Predicted tumor cohort, post-hoc temperature-calibrated confidence and class probabilities, supporting (+) and opposing (-) Input x Gradient attributions, autoencoder OOD score, and 2D PCA coordinates.",
        ],
        [
            "Baseline Models",
            "Four scikit-learn classifiers evaluated under identical leak-free 5-fold CV and held-out test split: Logistic Regression (max_iter=2000), Random Forest (n_estimators=300), SVM (RBF), HistGradientBoosting (max_iter=100).",
        ],
        [
            "Main Solution",
            "4-layer PyTorch DNN (1024->512->256->128, BatchNorm, Dropout 0.4, AdamW, CosineAnnealingLR, early stopping) + unconstrained log(T) LBFGS temperature scaling + symmetric autoencoder (2000->512->128->512->2000) OOD gate + FastAPI/UI & offline bio-agent.",
        ],
        [
            "Evaluation Metrics",
            "Accuracy and Macro-F1 (5-fold CV + held-out test), per-class precision/recall/F1, confusion matrix, OvR ROC-AUC, Negative Log-Likelihood (NLL), Expected Calibration Error (ECE), and OOD false-positive / synthetic-noise checks.",
        ],
        [
            "Success Criteria",
            "Honest benchmark vs strong linear/ensemble baselines (Occam's Razor), genuine calibration gain (NLL/ECE reduction), sample-level error analysis & explicit limitations, hardened API/UI, and full automated test coverage.",
        ],
    ]
    _add_styled_table(
        doc,
        ["Capstone Item", "Specification"],
        charter_rows,
        [1.9, 4.9],
    )

    _add_section_heading(doc, "2. Four-Week Work Plan")
    stage_rows = [
        ["Week 1", "Setup & Data", "Define problem, select Track 2, ingest TCGA-PANCAN dataset, scaffold src/app/tests, implement leak-free preprocessing pipeline."],
        ["Week 2", "EDA & Baselines", "Run EDA (cohort balance, dynamic range, 2D PCA), implement 4 classic ML baselines, build leak-free 5-fold CV pipeline."],
        ["Week 3", "DNN, Tuning & Safety", "Implement PyTorch DNN, AdamW + CosineAnnealingLR + early stopping, 12-trial leak-free tuning, log(T) temperature scaling, autoencoder OOD gating."],
        ["Week 4", "App, Hardening & Defense", "Build FastAPI + interactive UI + pluggable AI assistant, apply P0 security hardening & P1 ML rigor fixes, execute notebooks, harden Docker/CI, export Capstone deliverables."],
    ]
    _add_styled_table(
        doc,
        ["Timeline", "Stage", "Scope & Milestones"],
        stage_rows,
        [0.9, 1.7, 4.2],
    )

    out_path = output_dir / "Action Plan.docx"
    doc.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Excel (.xlsx) Export
# ---------------------------------------------------------------------------


def export_wbs(output_dir: Path) -> Path:
    """Create Work Breakdown Structure.xlsx with schedule sheet and formula-driven Summary."""
    wb = Workbook()
    ws = wb.active
    ws.title = "WBS_Schedule"
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "WBS ID",
        "Phase / Week",
        "Day Range",
        "Task Description",
        "Key Deliverable",
        "Owner",
        "Status",
        "Est. Hours",
        "Completion %",
    ]

    rows = [
        ("WBS-1.1", "Week 1: Setup & Data", "Day 1-2", "Define clinical CUP problem statement and select Capstone Track 2", "ACTION_PLAN.md charter", "Almaz", "Done", 3.0, 1.0),
        ("WBS-1.2", "Week 1: Setup & Data", "Day 2-3", "Download TCGA-PANCAN archive with safe Tar Slip path validation", "src/data/download.py & raw CSVs", "Almaz", "Done", 3.0, 1.0),
        ("WBS-1.3", "Week 1: Setup & Data", "Day 3-5", "Scaffold modular repository structure (src/, app/, scripts/, tests/)", "Project skeleton & config.py", "Almaz", "Done", 4.0, 1.0),
        ("WBS-1.4", "Week 1: Setup & Data", "Day 5-7", "Implement split-first median imputation, top-2k variance selection & scaler", "src/data/preprocess.py & PCA ref", "Almaz", "Done", 6.0, 1.0),
        ("WBS-2.1", "Week 2: Baseline & EDA", "Day 8-9", "Execute exploratory analysis of 801 samples x 20,531 genes & PCA projection", "notebooks/01_eda.ipynb", "Almaz", "Done", 4.0, 1.0),
        ("WBS-2.2", "Week 2: Baseline & EDA", "Day 10-11", "Document empirical 32-gene pre-split selection leakage demonstration", "notebooks/02_preprocessing.ipynb", "Almaz", "Done", 4.0, 1.0),
        ("WBS-2.3", "Week 2: Baseline & EDA", "Day 11-13", "Implement classic ML baselines (LR, RF, SVM, HistGradientBoosting)", "src/models/baseline.py", "Almaz", "Done", 4.0, 1.0),
        ("WBS-2.4", "Week 2: Baseline & EDA", "Day 13-14", "Build leak-free stratified 5-fold cross-validation benchmark script", "scripts/cross_validate.py & cv_results.json", "Almaz", "Done", 5.0, 1.0),
        ("WBS-3.1", "Week 3: Main Solution", "Day 15-16", "Build 4-layer PyTorch DNN (BatchNorm, Dropout) & Dataset loader", "src/models/deep_net.py & dataset.py", "Almaz", "Done", 5.0, 1.0),
        ("WBS-3.2", "Week 3: Main Solution", "Day 16-18", "Implement AdamW, CosineAnnealingLR, gradient clipping & early stopping loop", "src/training/trainer.py & callbacks.py", "Almaz", "Done", 5.0, 1.0),
        ("WBS-3.3", "Week 3: Main Solution", "Day 18-19", "Build autoencoder OOD detector (2000->512->128->512->2000) & MSE threshold", "src/models/autoencoder.py", "Almaz", "Done", 4.0, 1.0),
        ("WBS-3.4", "Week 3: Main Solution", "Day 19-20", "Implement unconstrained log(T) LBFGS calibration, ECE/NLL & leak-free tuning", "scripts/train.py, tune_dnn.py, evaluate.py", "Almaz", "Done", 6.0, 1.0),
        ("WBS-3.5", "Week 3: Main Solution", "Day 20-21", "Regenerate checkpoints, plots, 5-fold CV & 12-trial tuning artifacts (seed=42)", "models/saved/*.pth & reports/*.png", "Almaz", "Done", 3.0, 1.0),
        ("WBS-4.1", "Week 4: API, Hardening & Deliverables", "Day 22-23", "Build FastAPI inference service with single-pass Input x Gradient & /reload guard", "app/main.py, inference.py, schemas.py", "Almaz", "Done", 6.0, 1.0),
        ("WBS-4.2", "Week 4: API, Hardening & Deliverables", "Day 23-24", "Implement multi-provider clinical assistant & SSRF / credential isolation guards", "app/ai/{providers,pipeline,file_parser}.py", "Almaz", "Done", 6.0, 1.0),
        ("WBS-4.3", "Week 4: API, Hardening & Deliverables", "Day 24-25", "Build DOM XSS-safe vanilla JS frontend, PCA chart & sessionStorage keys", "app/frontend/{index.html,app.js,style.css}", "Almaz", "Done", 6.0, 1.0),
        ("WBS-4.4", "Week 4: API, Hardening & Deliverables", "Day 25-26", "Author comprehensive automated test suite (API, ML rigor, security, edge cases)", "tests/test_*.py", "Almaz", "Done", 6.0, 1.0),
        ("WBS-4.5", "Week 4: API, Hardening & Deliverables", "Day 26", "Harden Dockerfile, .dockerignore, trim unused deps & add GitHub Actions CI", "Dockerfile, .dockerignore, ci.yml", "Almaz", "Done", 3.0, 1.0),
        ("WBS-4.6", "Week 4: API, Hardening & Deliverables", "Day 27", "Execute 3 notebooks with embedded charts & sync FINAL_REPORT/PRESENTATION docs", "notebooks/*.ipynb & markdown docs", "Almaz", "Done", 4.0, 1.0),
        ("WBS-4.7", "Week 4: API, Hardening & Deliverables", "Day 27-28", "Export formatted Word, Excel & PowerPoint Capstone deliverables", "deliverables/*.docx, .xlsx, .pptx", "Almaz", "Done", 4.0, 1.0),
        ("WBS-4.8", "Week 4: API, Hardening & Deliverables", "Day 28", "Submit final Capstone deliverables & complete oral defense", "Final Capstone submission", "Almaz", "Pending", 2.0, 0.0),
    ]

    navy_fill = PatternFill(start_color=NAVY_HEX, end_color=NAVY_HEX, fill_type="solid")
    stripe_fill = PatternFill(start_color=LIGHT_BG_HEX, end_color=LIGHT_BG_HEX, fill_type="solid")
    white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    done_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    pending_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")

    header_font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1E293B")
    bold_font = Font(name="Calibri", size=10, bold=True, color="0F172A")
    done_font = Font(name="Calibri", size=10, bold=True, color="166534")
    pending_font = Font(name="Calibri", size=10, bold=True, color="92400E")

    thin_side = Side(style="thin", color="CBD5E1")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = navy_fill
        c.font = header_font
        c.border = border
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    for r_idx, row in enumerate(rows, start=2):
        ws.append(list(row))
        row_fill = stripe_fill if r_idx % 2 == 0 else white_fill
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(row=r_idx, column=c_idx)
            c.border = border
            c.fill = row_fill
            c.font = bold_font if c_idx == 1 else body_font
            horiz = "center" if c_idx in (1, 3, 6, 7) else ("right" if c_idx in (8, 9) else "left")
            c.alignment = Alignment(horizontal=horiz, vertical="center", wrap_text=True)
        status_cell = ws.cell(row=r_idx, column=7)
        if row[6] == "Done":
            status_cell.fill = done_fill
            status_cell.font = done_font
        else:
            status_cell.fill = pending_fill
            status_cell.font = pending_font
        ws.cell(row=r_idx, column=8).number_format = "0.0"
        ws.cell(row=r_idx, column=9).number_format = "0%"
        ws.row_dimensions[r_idx].height = 26

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:I{len(rows) + 1}"

    col_widths = [11, 30, 11, 52, 34, 10, 11, 12, 14]
    for idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width

    last_row = len(rows) + 1

    # Summary sheet with dynamic Excel formulas
    summary = wb.create_sheet(title="Summary")
    summary.views.sheetView[0].showGridLines = True

    summary["A1"] = "DetectAI — Work Breakdown Structure Summary"
    summary["A1"].font = Font(name="Calibri", size=14, bold=True, color=NAVY_HEX)
    summary["A2"] = "Author: Almaz | Track 2: Deep Learning (with Classic ML Benchmarking)"
    summary["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")

    kpi_headers = ["Metric", "Value"]
    summary.append([])
    for col_idx, text in enumerate(kpi_headers, start=1):
        c = summary.cell(row=4, column=col_idx, value=text)
        c.fill = navy_fill
        c.font = header_font
        c.border = border
        c.alignment = Alignment(horizontal="center" if col_idx == 2 else "left", vertical="center")
    summary.row_dimensions[4].height = 24

    kpis = [
        ("Total WBS Tasks", f"=COUNTA(WBS_Schedule!A2:A{last_row})", "0"),
        ("Completed Tasks", f'=COUNTIF(WBS_Schedule!G2:G{last_row},"Done")', "0"),
        ("Pending Tasks", f'=COUNTIF(WBS_Schedule!G2:G{last_row},"Pending")', "0"),
        ("Overall Task Completion", f'=COUNTIF(WBS_Schedule!G2:G{last_row},"Done")/COUNTA(WBS_Schedule!A2:A{last_row})', "0.0%"),
        ("Total Planned Effort (Hours)", f"=SUM(WBS_Schedule!H2:H{last_row})", "0.0"),
        ("Completed Effort (Hours)", f'=SUMIF(WBS_Schedule!G2:G{last_row},"Done",WBS_Schedule!H2:H{last_row})', "0.0"),
        ("Weighted Average Progress", f"=AVERAGE(WBS_Schedule!I2:I{last_row})", "0.0%"),
    ]
    for offset, (label, formula, num_fmt) in enumerate(kpis):
        r = 5 + offset
        c1 = summary.cell(row=r, column=1, value=label)
        c2 = summary.cell(row=r, column=2, value=formula)
        for c in (c1, c2):
            c.border = border
            c.fill = stripe_fill if offset % 2 == 0 else white_fill
        c1.font = bold_font
        c2.font = body_font
        c2.number_format = num_fmt
        c1.alignment = Alignment(horizontal="left", vertical="center")
        c2.alignment = Alignment(horizontal="right", vertical="center")
        summary.row_dimensions[r].height = 22

    phase_start = 13
    phase_headers = ["Phase / Week", "Tasks", "Done", "Total Hours", "Avg Completion %"]
    for col_idx, text in enumerate(phase_headers, start=1):
        c = summary.cell(row=phase_start, column=col_idx, value=text)
        c.fill = navy_fill
        c.font = header_font
        c.border = border
        c.alignment = Alignment(horizontal="left" if col_idx == 1 else "center", vertical="center")
    summary.row_dimensions[phase_start].height = 24

    phases = [
        "Week 1: Setup & Data",
        "Week 2: Baseline & EDA",
        "Week 3: Main Solution",
        "Week 4: API, Hardening & Deliverables",
    ]
    for idx, phase_name in enumerate(phases):
        r = phase_start + 1 + idx
        vals = [
            (phase_name, None, "left"),
            (f'=COUNTIF(WBS_Schedule!B2:B{last_row},A{r})', "0", "right"),
            (f'=COUNTIFS(WBS_Schedule!B2:B{last_row},A{r},WBS_Schedule!G2:G{last_row},"Done")', "0", "right"),
            (f"=SUMIF(WBS_Schedule!B2:B{last_row},A{r},WBS_Schedule!H2:H{last_row})", "0.0", "right"),
            (f"=AVERAGEIF(WBS_Schedule!B2:B{last_row},A{r},WBS_Schedule!I2:I{last_row})", "0.0%", "right"),
        ]
        fill = stripe_fill if idx % 2 == 0 else white_fill
        for col_idx, (val, num_fmt, align) in enumerate(vals, start=1):
            c = summary.cell(row=r, column=col_idx, value=val)
            c.border = border
            c.fill = fill
            c.font = bold_font if col_idx == 1 else body_font
            c.alignment = Alignment(horizontal=align, vertical="center")
            if num_fmt:
                c.number_format = num_fmt
        summary.row_dimensions[r].height = 22

    tot_row = phase_start + 1 + len(phases)
    tot_vals = [
        ("Total / Overall", None, "left"),
        (f"=SUM(B{phase_start + 1}:B{tot_row - 1})", "0", "right"),
        (f"=SUM(C{phase_start + 1}:C{tot_row - 1})", "0", "right"),
        (f"=SUM(D{phase_start + 1}:D{tot_row - 1})", "0.0", "right"),
        (f"=C{tot_row}/B{tot_row}", "0.0%", "right"),
    ]
    tot_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    for col_idx, (val, num_fmt, align) in enumerate(tot_vals, start=1):
        c = summary.cell(row=tot_row, column=col_idx, value=val)
        c.border = border
        c.fill = tot_fill
        c.font = bold_font
        c.alignment = Alignment(horizontal=align, vertical="center")
        if num_fmt:
            c.number_format = num_fmt
    summary.row_dimensions[tot_row].height = 24

    for col_idx, width in enumerate([38, 14, 14, 16, 20], start=1):
        summary.column_dimensions[get_column_letter(col_idx)].width = width

    out_path = output_dir / "Work Breakdown Structure.xlsx"
    wb.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Final Report (.docx)
# ---------------------------------------------------------------------------


def export_final_report(
    output_dir: Path,
    manifest: dict[str, Any],
    cv: dict[str, Any],
    tuning: dict[str, Any],
) -> Path:
    """Create publication-style Final Report.docx with verified tables and embedded plots."""
    doc = Document()
    _configure_docx_document(doc)

    tr = manifest["training"]
    ev = manifest["evaluation"]
    ds = manifest["dataset"]
    cv_base = cv["baseline_results"]
    cv_dnn = cv["dnn_results"]
    best_test = tuning["test_estimate_from_best_params"]
    best_params = tuning["best_trial"]["params"]

    _add_doc_banner(
        doc,
        "Final Report — DetectAI: Gene Expression Cancer Classifier",
        "Leak-Free Classification, Post-Hoc Calibration, OOD Gating & Clinical Decision Support",
        f"Author: Almaz  |  Run ID: {manifest['run_id']}  |  Seed: {manifest['seed']}  |  Test Cohort: N={ev['test_samples']}",
    )

    # KPI Callout Table
    _add_styled_table(
        doc,
        ["5-Fold CV (LR & DNN Tie)", "Held-Out Test (Default DNN)", "Calibration (T = {:.4f})".format(tr["calibrated_temperature"]), "Autoencoder OOD Gate"],
        [[
            _fmt_pct_pm(cv_dnn["accuracy"]),
            f"{ev['test_accuracy'] * 100:.2f}% acc  |  {ev['test_f1_macro']:.4f} F1",
            f"NLL {ev['uncalibrated_nll']:.4f} -> {ev['calibrated_nll']:.4f}\nECE {ev['uncalibrated_ece']:.4f} -> {ev['calibrated_ece']:.4f}",
            f"Threshold {tr['ood_threshold']:.4f}\n0 / {ev['test_samples']} test false positives",
        ]],
        [1.7, 1.7, 1.7, 1.7],
        [WD_ALIGN_PARAGRAPH.CENTER] * 4,
    )

    _add_section_heading(doc, "1. Introduction")
    p_intro = doc.add_paragraph(
        "Identifying primary tumor origin from RNA-Seq transcriptomes is a central computational oncology challenge, "
        "particularly for cancers of unknown primary (CUP). DetectAI classifies five primary TCGA cancer cohorts "
        "and wraps predictions with post-hoc validation temperature scaling, autoencoder out-of-distribution (OOD) gating, "
        "single-pass Input x Gradient feature attributions, a hardened FastAPI REST service, an interactive web frontend, "
        "and an offline-capable clinical interpretation assistant."
    )
    p_intro.paragraph_format.space_after = Pt(6)

    _add_section_heading(doc, "2. Data & Leak-Free Preprocessing")
    _add_bullet(doc, "Source: ", "UCI TCGA-PANCAN-HiSeq (801 patient samples x 20,531 anonymized gene_XXXX features, log2(RSEM + 1) scale, 0 missing values).")
    _add_bullet(doc, "Class Imbalance (3.85:1): ", "BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78). Because BRCA is nearly 4x larger than COAD, Macro-F1 is reported alongside accuracy.")
    _add_bullet(
        doc,
        "Split-First Guarantee: ",
        f"Stratified 80/20 split ({ds['train_shape'][0]} train / {ds['test_shape'][0]} test, seed={manifest['seed']}) occurs strictly before median imputation, top-{ds['feature_count']} variance feature selection (eliminating 32 leaked-in / displaced genes), StandardScaler, and 2D PCA fitting.",
    )
    _add_figure(
        doc,
        REPORTS_DIR / "pca_embedding.png",
        "Figure 1: 2D PCA projection of standardized expression profiles fit strictly on the training cohort, illustrating natural cohort separability across the five TCGA tumor types.",
        width_inches=5.4,
    )

    _add_section_heading(doc, "3. Methods")
    _add_subsection_heading(doc, "Classic ML Baselines")
    doc.add_paragraph(
        "Four scikit-learn classifiers were benchmarked under identical leak-free preprocessing inside each CV fold and on the held-out split: "
        "Logistic Regression (max_iter=2000), Random Forest (300 trees), SVM (RBF kernel), and HistGradientBoostingClassifier (max_iter=100)."
    )
    _add_subsection_heading(doc, "PyTorch Deep Neural Network & Safety Architecture")
    _add_bullet(doc, "Classifier Backbone: ", "Input(2000) -> 1024 -> 512 -> 256 -> 128 -> Linear(5) with BatchNorm1d, ReLU, and Dropout(0.4) (~2.74M parameters).")
    _add_bullet(
        doc,
        "Optimization & Stopping: ",
        f"AdamW(lr=1e-3, weight_decay=1e-4), CosineAnnealingLR(T_max={tr['epochs_configured']}), gradient clipping (max_norm=1.0), batch size {tr['batch_size_configured']}, early stopping at epoch {tr['epochs_ran']} (best val acc {tr['best_val_acc'] * 100:.2f}%, best val loss {tr['best_val_loss']:.4f}).",
    )
    _add_bullet(doc, "Post-Hoc Temperature Scaling: ", f"Unconstrained log(T) LBFGS (Guo et al., 2017) fit strictly on validation logits with no artificial floor, yielding T = {tr['calibrated_temperature']:.4f}.")
    _add_bullet(doc, "OOD Gate & Attributions: ", f"Symmetric autoencoder (2000->512->128->512->2000) with reconstruction MSE cutoff {tr['ood_threshold']:.4f}, paired with single-pass Input x Gradient separating supporting (+) and opposing (-) features.")

    _add_section_heading(doc, "4. Experimental Results & Occam's Razor Finding")
    comp_rows = [
        [
            "Logistic Regression",
            _fmt_pct_pm(cv_base["logistic_regression"]["accuracy"]),
            _fmt_dec_pm(cv_base["logistic_regression"]["f1_macro"]),
            f"{TEST_BASELINE_METRICS['logistic_regression']['acc'] * 100:.2f}%",
            f"{TEST_BASELINE_METRICS['logistic_regression']['f1']:.4f}",
            str(TEST_BASELINE_METRICS["logistic_regression"]["errors"]),
        ],
        [
            "PyTorch DNN (default)",
            _fmt_pct_pm(cv_dnn["accuracy"]),
            _fmt_dec_pm(cv_dnn["f1_macro"]),
            f"{ev['test_accuracy'] * 100:.2f}%",
            f"{ev['test_f1_macro']:.4f}",
            "2",
        ],
        [
            "PyTorch DNN (12-trial tuned)",
            "—",
            "—",
            f"{best_test['accuracy'] * 100:.2f}%",
            f"{best_test['f1_macro']:.4f}",
            "1",
        ],
        [
            "HistGradientBoosting",
            _fmt_pct_pm(cv_base["hist_gradient_boosting"]["accuracy"]),
            _fmt_dec_pm(cv_base["hist_gradient_boosting"]["f1_macro"]),
            f"{TEST_BASELINE_METRICS['hist_gradient_boosting']['acc'] * 100:.2f}%",
            f"{TEST_BASELINE_METRICS['hist_gradient_boosting']['f1']:.4f}",
            str(TEST_BASELINE_METRICS["hist_gradient_boosting"]["errors"]),
        ],
        [
            "SVM (RBF)",
            _fmt_pct_pm(cv_base["svm"]["accuracy"]),
            _fmt_dec_pm(cv_base["svm"]["f1_macro"]),
            f"{TEST_BASELINE_METRICS['svm']['acc'] * 100:.2f}%",
            f"{TEST_BASELINE_METRICS['svm']['f1']:.4f}",
            str(TEST_BASELINE_METRICS["svm"]["errors"]),
        ],
        [
            "Random Forest (300)",
            _fmt_pct_pm(cv_base["random_forest"]["accuracy"]),
            _fmt_dec_pm(cv_base["random_forest"]["f1_macro"]),
            f"{TEST_BASELINE_METRICS['random_forest']['acc'] * 100:.2f}%",
            f"{TEST_BASELINE_METRICS['random_forest']['f1']:.4f}",
            str(TEST_BASELINE_METRICS["random_forest"]["errors"]),
        ],
    ]
    _add_styled_table(
        doc,
        ["Model", "5-Fold CV Acc", "5-Fold CV F1", "Test Acc (N=161)", "Test F1", "Errors"],
        comp_rows,
        [1.75, 1.35, 1.35, 0.95, 0.8, 0.6],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
    )

    p_occam = doc.add_paragraph(
        f"Occam's Razor Analysis: In p >> n RNA-Seq space (2,000 genes, 801 samples) where tumor tissues are nearly linearly separable, "
        f"regularized Logistic Regression ties the DNN across leak-free 5-fold CV ({cv_dnn['accuracy']['mean'] * 100:.2f}%) and outperforms the default-config DNN on the 80/20 split "
        f"(99.38% vs {ev['test_accuracy'] * 100:.2f}%) with minimal compute. After 12-trial leak-free random search (hidden_layers={best_params['hidden_layers']}, dropout={best_params['dropout_rate']}, weight_decay={best_params['weight_decay']}), "
        f"the tuned DNN refit matches Logistic Regression at {best_test['accuracy'] * 100:.2f}% while providing differentiable Input x Gradient attributions and learned latent representations."
    )
    p_occam.paragraph_format.space_after = Pt(6)

    cal_rows = [
        ["Uncalibrated Softmax (T = 1.0)", f"{ev['test_accuracy'] * 100:.2f}%", f"{ev['test_f1_macro']:.4f}", f"{ev['uncalibrated_nll']:.4f}", f"{ev['uncalibrated_ece']:.4f}"],
        [f"Calibrated Softmax (T = {tr['calibrated_temperature']:.4f})", f"{ev['test_accuracy'] * 100:.2f}%", f"{ev['test_f1_macro']:.4f}", f"{ev['calibrated_nll']:.4f} (-15.7%)", f"{ev['calibrated_ece']:.4f} (-6.1%)"],
    ]
    _add_styled_table(
        doc,
        ["Calibration Regime (X_test, N=161)", "Accuracy", "Macro-F1", "Test NLL", "Test ECE"],
        cal_rows,
        [2.5, 0.95, 0.95, 1.25, 1.15],
        [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 4,
    )

    _add_figure(
        doc,
        REPORTS_DIR / "roc_curves.png",
        "Figure 2: One-vs-Rest ROC curves on X_test (N=161), achieving AUC = 1.000 (rounded to 3 decimals) across all five cohorts.",
        width_inches=5.2,
    )

    _add_section_heading(doc, "5. Sample-Level Error Analysis")
    _add_figure(
        doc,
        REPORTS_DIR / "confusion_matrix.png",
        "Figure 3: Held-out test confusion matrix (159 / 161 correct; both residual errors occur in LUAD).",
        width_inches=4.9,
    )
    _add_bullet(
        doc,
        "sample_129 (test[46], True: LUAD -> Predicted: BRCA): ",
        f"Uncalibrated softmax confidence of 82.74% is softened under T = {tr['calibrated_temperature']:.4f} to 69.72%—falling below the 75% clinical review threshold and automatically raising low_confidence=True (OOD MSE 0.7264 <= {tr['ood_threshold']:.4f}, correctly identified as in-distribution biological tissue).",
    )
    _add_bullet(
        doc,
        "sample_507 (test[44], True: LUAD -> Predicted: COAD): ",
        "Uncalibrated confidence of 95.83% softens to 89.19%, remaining above 75%. This highlights an essential safety boundary: post-hoc calibration flags borderline ambiguities but cannot resolve every confident outlier without orthogonal histopathology / IHC confirmation.",
    )

    _add_section_heading(doc, "6. Limitations")
    _add_bullet(doc, "Single-cohort scope: ", "801 TCGA samples across 5 tumor types require external multi-cohort validation (e.g., GEO / ICGC) before clinical deployment.")
    _add_bullet(doc, "Class imbalance: ", "BRCA (300) vs COAD (78) represents a 3.85:1 ratio.")
    _add_bullet(doc, "Anonymized features & attribution semantics: ", "UCI gene_XXXX IDs require external HGNC mapping; negative Input x Gradient scores denote evidence opposing the predicted class logit, not necessarily down-regulated tumor suppressors.")
    _add_bullet(doc, "Unsupervised filtering: ", "Top-2,000 variance selection may omit lower-variance regulatory biomarkers.")

    _add_section_heading(doc, "7. Reproducibility, Security & Conclusion")
    doc.add_paragraph(
        "All experiments are seeded (seed=42) with repo-relative training manifests, leak-free split/fold pipelines, hardened FastAPI endpoints "
        "(SSRF and credential isolation on external AI providers, RELOAD_API_TOKEN protection, CORS allowlists, security headers, DOM XSS-safe JS with sessionStorage keys, non-root Docker container, CI matrix, and full pytest verification). "
        "Combining calibrated probabilities, autoencoder OOD gating, and transparent feature attributions transforms a high-accuracy benchmark into an auditable research decision-support prototype."
    )

    out_path = output_dir / "Final Report.docx"
    doc.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# PowerPoint (.pptx) Export
# ---------------------------------------------------------------------------

DARK_BG = PptxRGB(0x0F, 0x17, 0x2A)
CARD_BG = PptxRGB(0x1E, 0x29, 0x3B)
CARD_BORDER = PptxRGB(0x33, 0x41, 0x55)
TEAL = PptxRGB(0x14, 0xB8, 0xA6)
SKY = PptxRGB(0x38, 0xBD, 0xF8)
AMBER = PptxRGB(0xF5, 0x9E, 0x0B)
TEXT_WHITE = PptxRGB(0xF8, 0xFA, 0xFC)
TEXT_MUTED = PptxRGB(0xCB, 0xD5, 0xE1)


def _add_pptx_run(paragraph, text: str):
    run = paragraph.add_run()
    run.text = text
    return run


def _add_pptx_picture(slide, img_path: Path, left: float, top: float, max_width: float, max_height: float):
    if not img_path.exists():
        raise FileNotFoundError(f"Expected report figure missing: {img_path}")
    pic = slide.shapes.add_picture(str(img_path), PptxInches(left), PptxInches(top), width=PptxInches(max_width))
    max_h_emu = PptxInches(max_height)
    if pic.height > max_h_emu:
        scale = max_h_emu / pic.height
        pic.height = int(pic.height * scale)
        pic.width = int(pic.width * scale)
    return pic


def _init_slide(prs: Presentation, title: str, kicker: str, slide_num: int, total_slides: int = 9):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = DARK_BG

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxInches(0), PptxInches(0), PptxInches(13.333), PptxInches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    if slide_num > 1:
        tb_k = slide.shapes.add_textbox(PptxInches(0.65), PptxInches(0.28), PptxInches(12.0), PptxInches(0.3))
        p_k = tb_k.text_frame.paragraphs[0]
        r_k = _add_pptx_run(p_k, kicker.upper())
        r_k.font.name = "Calibri"
        r_k.font.size = PptxPt(11)
        r_k.font.bold = True
        r_k.font.color.rgb = TEAL

        tb_t = slide.shapes.add_textbox(PptxInches(0.65), PptxInches(0.55), PptxInches(12.0), PptxInches(0.55))
        p_t = tb_t.text_frame.paragraphs[0]
        r_t = _add_pptx_run(p_t, title)
        r_t.font.name = "Calibri"
        r_t.font.size = PptxPt(26)
        r_t.font.bold = True
        r_t.font.color.rgb = TEXT_WHITE

        # Subtle footer
        tb_f = slide.shapes.add_textbox(PptxInches(0.65), PptxInches(7.05), PptxInches(10.0), PptxInches(0.3))
        p_f = tb_f.text_frame.paragraphs[0]
        r_f = _add_pptx_run(p_f, "DetectAI  |  Gene Expression Cancer Classifier  |  Author: Almaz")
        r_f.font.size = PptxPt(10)
        r_f.font.color.rgb = PptxRGB(0x64, 0x74, 0x8B)

        tb_n = slide.shapes.add_textbox(PptxInches(11.6), PptxInches(7.05), PptxInches(1.1), PptxInches(0.3))
        p_n = tb_n.text_frame.paragraphs[0]
        p_n.alignment = PP_ALIGN.RIGHT
        r_n = _add_pptx_run(p_n, f"{slide_num} / {total_slides}")
        r_n.font.size = PptxPt(10)
        r_n.font.bold = True
        r_n.font.color.rgb = TEAL

    return slide


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str | None = None,
    heading_color: PptxRGB = TEAL,
    bullets: list[str] | None = None,
    font_size: int = 14,
):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        PptxInches(left),
        PptxInches(top),
        PptxInches(width),
        PptxInches(height),
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = PptxPt(1.0)

    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = PptxInches(0.22)
    tf.margin_right = PptxInches(0.22)
    tf.margin_top = PptxInches(0.18)
    tf.margin_bottom = PptxInches(0.16)

    first_para = True
    if heading:
        p = tf.paragraphs[0]
        first_para = False
        p.space_after = PptxPt(8)
        r = _add_pptx_run(p, heading)
        r.font.name = "Calibri"
        r.font.size = PptxPt(font_size + 2)
        r.font.bold = True
        r.font.color.rgb = heading_color

    for item in bullets or []:
        p = tf.paragraphs[0] if first_para else tf.add_paragraph()
        first_para = False
        p.space_after = PptxPt(6)
        r = _add_pptx_run(p, f"• {item}")
        r.font.name = "Calibri"
        r.font.size = PptxPt(font_size)
        r.font.color.rgb = TEXT_WHITE
    return card


def _set_notes(slide, notes: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes


def export_presentation(
    output_dir: Path,
    manifest: dict[str, Any],
    cv: dict[str, Any],
    tuning: dict[str, Any],
) -> Path:
    """Create 9-slide widescreen DetectAI_Presentation.pptx matching Capstone rubric."""
    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)

    tr = manifest["training"]
    ev = manifest["evaluation"]
    cv_dnn = cv["dnn_results"]
    cv_base = cv["baseline_results"]
    best_test = tuning["test_estimate_from_best_params"]

    # Slide 1: Title
    s1 = _init_slide(prs, "", "", 1)
    tb1 = s1.shapes.add_textbox(PptxInches(0.9), PptxInches(1.55), PptxInches(11.5), PptxInches(2.4))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p_tag = tf1.paragraphs[0]
    p_tag.space_after = PptxPt(14)
    r_tag = _add_pptx_run(p_tag, "CAPSTONE AI PROJECT DEFENSE  |  TRACK 2: DEEP LEARNING")
    r_tag.font.size = PptxPt(13)
    r_tag.font.bold = True
    r_tag.font.color.rgb = TEAL

    p_main = tf1.add_paragraph()
    p_main.space_after = PptxPt(14)
    r_main = _add_pptx_run(p_main, "DetectAI: Gene Expression Cancer Classifier")
    r_main.font.size = PptxPt(42)
    r_main.font.bold = True
    r_main.font.color.rgb = TEXT_WHITE

    p_sub = tf1.add_paragraph()
    r_sub = _add_pptx_run(
        p_sub,
        "Leak-Free Classification, Temperature Calibration, Autoencoder OOD Gating, "
        "Input x Gradient Attributions & Hardened Clinical Web App",
    )
    r_sub.font.size = PptxPt(18)
    r_sub.font.color.rgb = TEXT_MUTED

    _add_card(
        s1,
        0.9,
        4.65,
        11.5,
        1.55,
        "Project Metadata",
        TEAL,
        [
            "Author: Almaz   |   Dataset: UCI TCGA-PANCAN-HiSeq (801 samples x 20,531 genes, 5 cohorts)",
            f"Verified Benchmarks: {cv_dnn['accuracy']['mean'] * 100:.2f}% 5-Fold CV Tie (LR & DNN)  |  T = {tr['calibrated_temperature']:.4f}  |  0 / {ev['test_samples']} OOD False Positives",
            "Source Repository: https://github.com/Mottii/GECC",
        ],
        font_size=14,
    )
    _set_notes(
        s1,
        "Welcome! I am Almaz presenting DetectAI, an end-to-end Capstone prototype under Track 2 (Deep Learning with Classic ML Benchmarking) "
        "for identifying primary cancer origin from RNA-Seq gene expression profiles. (~20s)",
    )

    # Slide 2: Problem & User
    s2 = _init_slide(prs, "Problem & Target User", "01. Motivation", 2)
    _add_card(
        s2,
        0.65,
        1.45,
        5.8,
        2.5,
        "The Clinical & ML Problem",
        SKY,
        [
            "Identifying primary cancer origin from 20,531-gene RNA-Seq profiles (p >> n) is complex and prone to silent feature-selection leakage.",
            "Raw softmax probabilities are frequently overconfident on ambiguous biopsies and blind to synthetic/corrupted inputs.",
        ],
        font_size=15,
    )
    _add_card(
        s2,
        6.85,
        1.45,
        5.8,
        2.5,
        "Who Uses DetectAI",
        TEAL,
        [
            "Bioinformaticians and translational clinical researchers exploring transcriptomic tumor origin classification.",
            "Needs calibrated confidence, uncertainty flags (< 75%), anomaly checks, and transparent gene drivers—not a black-box label.",
        ],
        font_size=15,
    )
    _add_card(
        s2,
        0.65,
        4.25,
        12.0,
        2.4,
        "Working Prototype Scope",
        AMBER,
        [
            "End-to-end pipeline: leak-free preprocessing -> classic ML & PyTorch DNN training -> validation calibration -> autoencoder OOD gating.",
            "Interactive deployment: hardened FastAPI backend + Chart.js frontend + offline-capable clinical interpretation agent.",
        ],
        font_size=15,
    )
    _set_notes(
        s2,
        "State problem and user clearly in 2 sentences: Bioinformaticians classifying RNA-Seq biopsies face p >> n leakage pitfalls and overconfident softmax scores. "
        "DetectAI pairs leak-free classification with calibrated uncertainty, OOD checks, and an interactive clinical UI. (~30s)",
    )

    # Slide 3: Data & Preprocessing
    s3 = _init_slide(prs, "Dataset & Leak-Free Preprocessing", "02. Data Engineering", 3)
    _add_card(
        s3,
        0.65,
        1.4,
        5.7,
        5.3,
        "TCGA-PANCAN-HiSeq & Split-First Design",
        TEAL,
        [
            "Source: UCI ML Repository (801 patients x 20,531 anonymized gene_XXXX features, log2(RSEM+1), 0 NaNs).",
            "5 cohorts (3.85:1 imbalance): BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78) -> Macro-F1 tracked alongside accuracy.",
            "Stratified 80/20 split (640 train / 161 test, seed=42) runs BEFORE median imputation, top-2,000 variance selection, and scaling.",
            "Avoids pre-split leakage affecting 32 swapped-in genes (1.60% of the feature panel).",
        ],
        font_size=14,
    )
    _add_pptx_picture(s3, REPORTS_DIR / "pca_embedding.png", 6.65, 1.4, max_width=6.0, max_height=5.35)
    _set_notes(
        s3,
        "Walk through exact cohort counts and explain why splitting BEFORE feature selection matters: pre-split selection leaks 32 test-influenced genes. "
        "Note also that PCA is fit strictly on X_train. (~35s)",
    )

    # Slide 4: Approach
    s4 = _init_slide(prs, "Baseline -> Main Model -> Safety Architecture", "03. Methodology", 4)
    _add_card(
        s4,
        0.65,
        1.45,
        5.8,
        5.2,
        "Honest Classic ML Baselines",
        SKY,
        [
            "Four scikit-learn baselines fit under identical leak-free 5-fold CV and held-out split:",
            "Logistic Regression (L2, max_iter=2000) — simple linear Occam's Razor benchmark.",
            "SVM (RBF kernel) for smooth non-linear boundaries.",
            "Random Forest (300 trees) & HistGradientBoosting (max_iter=100).",
            "Why compare honestly? In high-dimensional p >> n genomics, linear models set a very strong bar.",
        ],
        font_size=14,
    )
    _add_card(
        s4,
        6.85,
        1.45,
        5.8,
        5.2,
        "PyTorch DNN + 3 Safety Layers",
        TEAL,
        [
            "DNN Backbone: 2000 -> 1024 -> 512 -> 256 -> 128 -> 5 (BatchNorm, Dropout 0.4, AdamW, CosineAnnealingLR, early stop ep. 11).",
            f"1. Calibration: Unconstrained log(T) LBFGS on validation logits (T = {tr['calibrated_temperature']:.4f}, no forced floor).",
            f"2. OOD Autoencoder: 2000 -> 512 -> 128 -> 512 -> 2000 MSE gate (cutoff {tr['ood_threshold']:.4f}).",
            "3. Explainability: Single-pass Input x Gradient separating supporting (+) vs opposing (-) features.",
        ],
        font_size=14,
    )
    _set_notes(
        s4,
        "Explain our model choices honestly: Logistic Regression is a strong Occam's Razor baseline for linearly separable transcriptomics, "
        "while the PyTorch DNN + autoencoder + temperature scaling + Input x Gradient form a unified calibrated & interpretable pipeline. (~35s)",
    )

    # Slide 5: Results
    s5 = _init_slide(prs, "Benchmark Results & Calibration Impact", "04. Evaluation", 5)
    tbl_shape = s5.shapes.add_table(7, 5, PptxInches(0.65), PptxInches(1.4), PptxInches(6.6), PptxInches(3.45))
    table = tbl_shape.table
    tbl_headers = ["Model", "5-Fold CV Acc", "CV Macro-F1", "Test Acc", "Test F1"]
    tbl_rows = [
        ["Logistic Regression", f"{cv_base['logistic_regression']['accuracy']['mean'] * 100:.2f}%", f"{cv_base['logistic_regression']['f1_macro']['mean']:.4f}", "99.38%", "0.9947"],
        ["PyTorch DNN (default)", f"{cv_dnn['accuracy']['mean'] * 100:.2f}%", f"{cv_dnn['f1_macro']['mean']:.4f}", f"{ev['test_accuracy'] * 100:.2f}%", f"{ev['test_f1_macro']:.4f}"],
        ["PyTorch DNN (tuned refit)", "—", "—", f"{best_test['accuracy'] * 100:.2f}%", f"{best_test['f1_macro']:.4f}"],
        ["HistGradientBoosting", f"{cv_base['hist_gradient_boosting']['accuracy']['mean'] * 100:.2f}%", f"{cv_base['hist_gradient_boosting']['f1_macro']['mean']:.4f}", "98.76%", "0.9893"],
        ["SVM (RBF)", f"{cv_base['svm']['accuracy']['mean'] * 100:.2f}%", f"{cv_base['svm']['f1_macro']['mean']:.4f}", "98.76%", "0.9848"],
        ["Random Forest (300)", f"{cv_base['random_forest']['accuracy']['mean'] * 100:.2f}%", f"{cv_base['random_forest']['f1_macro']['mean']:.4f}", "98.76%", "0.9893"],
    ]
    col_w = [2.1, 1.25, 1.15, 1.05, 1.05]
    for c_idx, h in enumerate(tbl_headers):
        table.columns[c_idx].width = PptxInches(col_w[c_idx])
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = _add_pptx_run(p, h)
        r.font.size = PptxPt(11)
        r.font.bold = True
        r.font.color.rgb = DARK_BG
    for r_idx, r_data in enumerate(tbl_rows, start=1):
        for c_idx, val in enumerate(r_data):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = CARD_BG if r_idx % 2 == 1 else PptxRGB(0x16, 0x20, 0x33)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = _add_pptx_run(p, val)
            r.font.size = PptxPt(11)
            r.font.bold = c_idx == 0
            r.font.color.rgb = TEXT_WHITE

    _add_card(
        s5,
        0.65,
        5.05,
        6.6,
        1.7,
        f"Calibration & OOD Verified (X_test, N={ev['test_samples']})",
        TEAL,
        [
            f"Temperature Scaling (T = {tr['calibrated_temperature']:.4f}): NLL {ev['uncalibrated_nll']:.4f} -> {ev['calibrated_nll']:.4f} (-15.7%), ECE {ev['uncalibrated_ece']:.4f} -> {ev['calibrated_ece']:.4f} (-6.1%).",
            "Occam's Razor: Logistic Regression ties DNN in 5-fold CV (99.88%); tuned DNN matches LR (99.38%). OOD FP: 0 / 161.",
        ],
        font_size=12,
    )
    _add_pptx_picture(s5, REPORTS_DIR / "roc_curves.png", 7.55, 1.4, max_width=5.15, max_height=5.35)
    _set_notes(
        s5,
        "Highlight honesty: we do NOT hide that Logistic Regression ties the DNN at 99.88% in 5-fold CV and achieves 99.38% on the held-out split. "
        "Tuned DNN matches 99.38%, and temperature scaling cuts test NLL by 15.7% with zero OOD false positives. (~40s)",
    )

    # Slide 6: Error Analysis
    s6 = _init_slide(prs, "Sample-Level Error Analysis (N=161)", "05. Diagnostics", 6)
    _add_pptx_picture(s6, REPORTS_DIR / "confusion_matrix.png", 0.65, 1.45, max_width=5.4, max_height=5.3)
    _add_card(
        s6,
        6.35,
        1.45,
        6.3,
        2.5,
        "Error 1: sample_129 (test[46], LUAD -> BRCA)",
        AMBER,
        [
            "Uncalibrated softmax confidence was 82.74%.",
            f"Under T = {tr['calibrated_temperature']:.4f}, confidence softens to 69.72% — automatically flagged (< 75%) for clinician review!",
            "OOD MSE = 0.7264 (<= 1.0268): correctly treated as valid biological tissue.",
        ],
        font_size=13,
    )
    _add_card(
        s6,
        6.35,
        4.15,
        6.3,
        2.55,
        "Error 2: sample_507 (test[44], LUAD -> COAD)",
        SKY,
        [
            "Uncalibrated confidence 95.83% softens to 89.19%, remaining above 75%.",
            "Key safety insight: calibration catches borderline ambiguity, NOT every confident misclassification.",
            "Orthogonal histopathology / IHC panel remains mandatory.",
        ],
        font_size=13,
    )
    _set_notes(
        s6,
        "Both test errors are LUAD samples. Sample 129 demonstrates temperature scaling working as designed—dropping confidence from 82.7% to 69.7% below our 0.75 safety bar. "
        "Sample 507 proves why a human pathologist & IHC confirmation remain mandatory. (~35s)",
    )

    # Slide 7: Limitations
    s7 = _init_slide(prs, "Model & Dataset Limitations", "06. Boundaries", 7)
    _add_card(
        s7,
        0.65,
        1.45,
        5.8,
        2.45,
        "Cohort Size & External Generalization",
        AMBER,
        [
            "801 TCGA samples across 5 cohorts; no external cross-platform validation (GEO / ICGC) yet.",
            "3.85:1 class imbalance between BRCA (300) and COAD (78).",
        ],
        font_size=14,
    )
    _add_card(
        s7,
        6.85,
        1.45,
        5.8,
        2.45,
        "Anonymized Feature Space",
        SKY,
        [
            "UCI TCGA-PANCAN uses anonymized gene_XXXX indices — HGNC gene-symbol mapping is required for named pathway biology.",
            "Variance top-2k selection may discard lower-variance regulatory markers.",
        ],
        font_size=14,
    )
    _add_card(
        s7,
        0.65,
        4.2,
        12.0,
        2.45,
        "Attribution & Calibration Boundaries",
        TEAL,
        [
            "Input x Gradient negative attributions mean features opposing the predicted class logit — NOT proven down-regulated tumor suppressors.",
            "Single-modality RNA-Seq cannot catch confident outliers (like sample_507 at 89.2%) without pathology/IHC confirmation; external AI chat is strictly optional/research-only.",
        ],
        font_size=14,
    )
    _set_notes(
        s7,
        "Be explicit about where DetectAI does NOT work and what NOT to trust: small single-cohort sample, anonymized gene IDs, opposing attribution interpretation, and residual confident errors. (~30s)",
    )

    # Slide 8: What I Changed vs Standard Approach (Mandatory Rubric Slide)
    s8 = _init_slide(prs, "What I Changed Relative to a Standard Approach", "07. Engineering & Rigor", 8)
    _add_card(
        s8,
        0.65,
        1.45,
        5.8,
        5.2,
        "Standard / Naive Kaggle Script",
        PptxRGB(0xF8, 0x71, 0x71),
        [
            "Feature selection & imputation fit on full dataset (leaking 32 test-influenced genes).",
            "Tuning early-stopping epochs directly on test accuracy.",
            "Accuracy-only metrics without 5-fold CV or baseline comparison.",
            "Raw softmax treated as true probability (or hardcoded artificial T floor).",
            "Unverified black-box outputs with SSRF/XSS risks in quick web demos.",
        ],
        font_size=14,
    )
    _add_card(
        s8,
        6.85,
        1.45,
        5.8,
        5.2,
        "DetectAI Implementation",
        TEAL,
        [
            "Split-first & fold-isolated imputation, variance filtering, scaler & PCA.",
            "Nested inner validation splits + clean held-out refit without test peeking.",
            "Leak-free 5-fold CV benchmarking (LR, RF, SVM, HistGB, DNN) + Macro-F1 + NLL + ECE.",
            f"Validation log(T) LBFGS calibration (T = {tr['calibrated_temperature']:.4f}) + Autoencoder OOD gate (0/{ev['test_samples']} FP).",
            "Single-pass Input x Gradient + SSRF/XSS-hardened API/UI + non-root Docker + CI.",
        ],
        font_size=14,
    )
    _set_notes(
        s8,
        "This slide directly addresses the rubric requirement 'What I changed vs standard approach': eliminating preprocessing & tuning leakage, "
        "fitting unconstrained log(T) calibration, adding OOD gating, honest Occam's Razor benchmarking, and security hardening. (~35s)",
    )

    # Slide 9: Conclusion & Future Work
    s9 = _init_slide(prs, "Conclusion & Next Steps", "08. Summary", 9)
    _add_card(
        s9,
        0.65,
        1.45,
        12.0,
        2.3,
        "Key Takeaway",
        TEAL,
        [
            "DetectAI proves that high benchmark accuracy (~99.4%-99.9% LR & tuned DNN) becomes trustworthy only when backed by leak-free validation, honest baseline comparisons, calibrated probabilities, OOD rejection, and reproducible automated tests.",
        ],
        font_size=15,
    )
    _add_card(
        s9,
        0.65,
        4.05,
        5.8,
        2.6,
        "Future Research Roadmap",
        SKY,
        [
            "External multi-cohort RNA-Seq validation (GEO / ICGC).",
            "Official TCGA probe-to-HGNC gene symbol mapping for pathway enrichment.",
            "Conformal prediction sets alongside temperature scaling.",
        ],
        font_size=14,
    )
    _add_card(
        s9,
        6.85,
        4.05,
        5.8,
        2.6,
        "Reproducibility & Artifacts",
        AMBER,
        [
            "Seeded manifest (seed=42) & leak-free scripts in src/ and scripts/.",
            "Pre-executed notebooks (01_eda, 02_preprocessing, 03_model_experiments).",
            "GitHub: https://github.com/Mottii/GECC",
        ],
        font_size=14,
    )
    _set_notes(
        s9,
        "Summarize takeaway and invite technical defense questions.\n\n"
        "Anticipated Defense Q&A:\n"
        "Q1: Why is Logistic Regression tying the DNN (99.88%)? Because 2,000 log2 RNA-Seq counts across 5 distinct organs are nearly linearly separable in p >> n space; the DNN matches LR after tuning and contributes learned latent space + differentiable attributions.\n"
        "Q2: Why fit temperature on validation instead of training or test? Fitting on train underfits T due to near-zero training loss; fitting on test leaks the test split.\n"
        "Q3: Explain preprocessing step by step? Split 80/20 first -> median impute using train medians -> drop zero-variance features on train -> select top-2,000 variance genes on train -> fit StandardScaler and 2D PCA on train -> apply transforms identically to test/inference.",
    )

    out_path = output_dir / "DetectAI_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


def main() -> None:
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_json(ARTIFACTS_DIR / "training_manifest.json")
    cv = _load_json(REPORTS_DIR / "cv_results.json")
    tuning = _load_json(REPORTS_DIR / "tuning_results.json")

    paths = [
        export_action_plan(DELIVERABLES_DIR, manifest),
        export_wbs(DELIVERABLES_DIR),
        export_final_report(DELIVERABLES_DIR, manifest, cv, tuning),
        export_presentation(DELIVERABLES_DIR, manifest, cv, tuning),
    ]
    for path in paths:
        print(f"Generated {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
