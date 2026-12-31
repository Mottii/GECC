"""Lightweight zero-key probe for GTEx v2, HPA, Open Targets v4, and ClinicalTrials.gov v2."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "spike" / "api_cache.json"
REPORT_PATH = ROOT / "data" / "spike" / "api_probe_report.json"

API_LICENSES = {
    "gtex_v2": "https://gtexportal.org/home/license",
    "human_protein_atlas": "https://www.proteinatlas.org/about/licence",
    "open_targets_v4": "https://platform-docs.opentargets.org/licence",
    "clinical_trials_v2": "https://clinicaltrials.gov/",
}

TARGET_GENES = [
    {"symbol": "ERBB2", "ensembl_id": "ENSG00000141736", "condition": "breast invasive carcinoma"},
    {"symbol": "EGFR", "ensembl_id": "ENSG00000146648", "condition": "lung adenocarcinoma"},
    {"symbol": "NKX2-1", "ensembl_id": "ENSG00000136352", "condition": "lung adenocarcinoma"},
]

OT_QUERY_PRIMARY = """
query targetProbe($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    tractability { modality label value }
    safetyLiabilities { event datasource }
    associatedDiseases(page: {index: 0, size: 5}) {
      count
      rows {
        score
        disease { id name }
      }
    }
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug { id name drugType maximumClinicalStage }
      }
    }
  }
}
"""

OT_QUERY_FALLBACK_KNOWN_DRUGS = """
query targetProbe($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    tractability { modality label value }
    safetyLiabilities { event datasource }
    associatedDiseases(page: {index: 0, size: 5}) {
      count
      rows {
        score
        disease { id name }
      }
    }
    knownDrugs(size: 10) {
      count
      rows {
        phase
        status
        drug { id name drugType maximumClinicalStage }
      }
    }
  }
}
"""


class PoliteClient:
    """Thin throttled HTTP client with optional JSON cache benchmarking."""

    MIN_INTERVALS = {
        "gtex_v2": 1.05,
        "human_protein_atlas": 0.55,
        "open_targets_v4": 0.2,
        "clinical_trials_v2": 0.2,
    }

    def __init__(self, cache: dict[str, Any] | None = None, use_cache: bool = False) -> None:
        self.client = httpx.Client(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": "DetectAI-Feasibility-Probe/0.1"},
        )
        self.cache = cache if cache is not None else {}
        self.use_cache = use_cache
        self._last_call: dict[str, float] = {}

    def close(self) -> None:
        self.client.close()

    def _throttle(self, api_name: str) -> None:
        if self.use_cache:
            return
        min_gap = self.MIN_INTERVALS.get(api_name, 0.2)
        last = self._last_call.get(api_name)
        if last is not None:
            elapsed = time.perf_counter() - last
            if elapsed < min_gap:
                time.sleep(min_gap - elapsed)

    def request_json(
        self,
        api_name: str,
        cache_key: str,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.use_cache and cache_key in self.cache:
            t0 = time.perf_counter()
            payload = self.cache[cache_key]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return {
                "status_code": 200,
                "latency_ms": latency_ms,
                "payload_bytes": len(json.dumps(payload).encode("utf-8")),
                "from_cache": True,
                "data": payload,
            }

        self._throttle(api_name)
        t0 = time.perf_counter()
        if method.upper() == "POST":
            resp = self.client.post(url, params=params, json=json_body)
        else:
            resp = self.client.get(url, params=params)
        self._last_call[api_name] = time.perf_counter()
        latency_ms = round((self._last_call[api_name] - t0) * 1000.0, 2)
        payload_bytes = len(resp.content)
        resp.raise_for_status()
        data = resp.json()
        self.cache[cache_key] = data
        return {
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "payload_bytes": payload_bytes,
            "from_cache": False,
            "data": data,
        }


def query_gtex(fetcher: PoliteClient, symbol: str) -> dict[str, Any]:
    ref_url = "https://gtexportal.org/api/v2/reference/gene"
    ref_res = fetcher.request_json(
        "gtex_v2",
        f"gtex:ref:{symbol}",
        "GET",
        ref_url,
        params={"geneId": symbol, "gencodeVersion": "v39"},
    )
    rows = ref_res["data"].get("data", [])
    matched = None
    for row in rows:
        if str(row.get("geneSymbol", "")).upper() == symbol.upper():
            matched = row
            break
    if matched is None and rows:
        matched = rows[0]
    if not matched:
        raise RuntimeError(f"GTEx reference lookup returned no rows for {symbol}")

    gencode_id = matched["gencodeId"]
    expr_url = "https://gtexportal.org/api/v2/expression/medianGeneExpression"
    expr_res = fetcher.request_json(
        "gtex_v2",
        f"gtex:expr:{gencode_id}",
        "GET",
        expr_url,
        params={"gencodeId": gencode_id, "datasetId": "gtex_v10", "itemsPerPage": 250},
    )
    tissues = expr_res["data"].get("data", [])
    sorted_tissues = sorted(tissues, key=lambda x: float(x.get("median", 0.0)), reverse=True)
    top_5 = [
        {"tissue": item.get("tissueSiteDetailId"), "median_tpm": round(float(item.get("median", 0.0)), 3)}
        for item in sorted_tissues[:5]
    ]
    return {
        "api": "gtex_v2",
        "status": "ok",
        "latency_ms": round(ref_res["latency_ms"] + expr_res["latency_ms"], 3),
        "payload_bytes": ref_res["payload_bytes"] + expr_res["payload_bytes"],
        "gencode_id": gencode_id,
        "tissue_count": len(tissues),
        "top_5_tissues": top_5,
    }


def query_hpa(fetcher: PoliteClient, symbol: str, ensembl_id: str) -> dict[str, Any]:
    entry_url = f"https://www.proteinatlas.org/{ensembl_id}.json"
    entry_res = fetcher.request_json(
        "human_protein_atlas",
        f"hpa:entry:{ensembl_id}",
        "GET",
        entry_url,
    )
    raw_entry = entry_res["data"]
    if isinstance(raw_entry, list):
        raw_entry = raw_entry[0] if raw_entry else {}

    search_url = "https://www.proteinatlas.org/api/search_download.php"
    search_res = fetcher.request_json(
        "human_protein_atlas",
        f"hpa:search:{ensembl_id}",
        "GET",
        search_url,
        params={
            "search": ensembl_id,
            "columns": "g,eg,scl,scml,ectissue,pc,rnats",
            "format": "json",
            "compress": "no",
        },
    )
    search_rows = search_res["data"] if isinstance(search_res["data"], list) else []
    search_row = search_rows[0] if search_rows else {}

    subcell = (
        raw_entry.get("Subcellular main location")
        or raw_entry.get("Subcellular location")
        or search_row.get("Subcellular main location")
        or search_row.get("Subcellular location")
        or []
    )
    pathology_keys = [k for k in raw_entry.keys() if "cancer" in k.lower() or "pathology" in k.lower()]
    cancer_ihc = search_row.get("Pathology prognostics") or search_row.get("Cancer expression") or {}
    if not cancer_ihc:
        cancer_ihc = {k: raw_entry[k] for k in pathology_keys[:4]}

    return {
        "api": "human_protein_atlas",
        "status": "ok",
        "entry_latency_ms": entry_res["latency_ms"],
        "search_latency_ms": search_res["latency_ms"],
        "latency_ms": round(entry_res["latency_ms"], 3),
        "entry_payload_bytes": entry_res["payload_bytes"],
        "search_payload_bytes": search_res["payload_bytes"],
        "gene": raw_entry.get("Gene") or search_row.get("Gene") or symbol,
        "ensembl_id": raw_entry.get("Ensembl") or search_row.get("Ensembl") or ensembl_id,
        "subcellular_locations": subcell,
        "protein_class": raw_entry.get("Protein class") or search_row.get("Protein class"),
        "rna_tissue_specificity": raw_entry.get("RNA tissue specificity") or search_row.get("RNA tissue specificity"),
        "pathology_keys_sample": pathology_keys[:8],
        "cancer_summary_preview": cancer_ihc,
    }


def query_opentargets(fetcher: PoliteClient, ensembl_id: str) -> dict[str, Any]:
    url = "https://api.platform.opentargets.org/api/v4/graphql"
    schema_field = "drugAndClinicalCandidates"
    try:
        res = fetcher.request_json(
            "open_targets_v4",
            f"ot:primary:{ensembl_id}",
            "POST",
            url,
            json_body={"query": OT_QUERY_PRIMARY, "variables": {"ensemblId": ensembl_id}},
        )
        if res["data"].get("errors"):
            raise ValueError(f"GraphQL errors: {res['data']['errors']}")
    except Exception:
        schema_field = "knownDrugs"
        res = fetcher.request_json(
            "open_targets_v4",
            f"ot:fallback:{ensembl_id}",
            "POST",
            url,
            json_body={"query": OT_QUERY_FALLBACK_KNOWN_DRUGS, "variables": {"ensemblId": ensembl_id}},
        )
        if res["data"].get("errors"):
            raise RuntimeError(f"Open Targets GraphQL errors: {res['data']['errors']}")

    target = res["data"].get("data", {}).get("target") or {}
    tractability = [t for t in target.get("tractability", []) if t.get("value")]
    drugs_block = target.get(schema_field) or {}
    drug_names = [
        {
            "drug": row.get("drug", {}).get("name"),
            "stage": row.get("maxClinicalStage") or row.get("phase") or row.get("drug", {}).get("maximumClinicalStage"),
        }
        for row in drugs_block.get("rows", [])[:5]
    ]
    top_diseases = [
        {"disease": row.get("disease", {}).get("name"), "score": round(float(row.get("score", 0.0)), 3)}
        for row in (target.get("associatedDiseases") or {}).get("rows", [])[:5]
    ]
    return {
        "api": "open_targets_v4",
        "status": "ok",
        "schema_field_used": schema_field,
        "latency_ms": res["latency_ms"],
        "payload_bytes": res["payload_bytes"],
        "approved_symbol": target.get("approvedSymbol"),
        "positive_tractability_count": len(tractability),
        "positive_tractability": tractability[:5],
        "safety_liability_count": len(target.get("safetyLiabilities") or []),
        "drug_count": drugs_block.get("count", 0),
        "top_drugs": drug_names,
        "top_diseases": top_diseases,
    }


def query_clinical_trials(fetcher: PoliteClient, symbol: str, condition: str) -> dict[str, Any]:
    url = "https://clinicaltrials.gov/api/v2/studies"
    res = fetcher.request_json(
        "clinical_trials_v2",
        f"ctgov:{condition}:{symbol}",
        "GET",
        url,
        params={
            "query.cond": condition,
            "query.term": symbol,
            "filter.overallStatus": "RECRUITING",
            "fields": "NCTId,BriefTitle,OverallStatus,Phase",
            "pageSize": 5,
            "countTotal": "true",
        },
    )
    payload = res["data"]
    studies = payload.get("studies", [])
    previews = []
    for st in studies[:3]:
        proto = st.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        design_mod = proto.get("designModule", {})
        previews.append({
            "nct_id": ident.get("nctId"),
            "title": ident.get("briefTitle"),
            "status": status_mod.get("overallStatus"),
            "phases": design_mod.get("phases", []),
        })
    return {
        "api": "clinical_trials_v2",
        "status": "ok",
        "latency_ms": res["latency_ms"],
        "payload_bytes": res["payload_bytes"],
        "total_recruiting_count": payload.get("totalCount", len(studies)),
        "returned_count": len(studies),
        "top_studies": previews,
    }


def _run_pass(fetcher: PoliteClient) -> dict[str, Any]:
    genes_out: dict[str, Any] = {}
    fanout_latencies_ms: list[float] = []
    for item in TARGET_GENES:
        sym = item["symbol"]
        ens = item["ensembl_id"]
        cond = item["condition"]
        t0 = time.perf_counter()
        gtex = query_gtex(fetcher, sym)
        hpa = query_hpa(fetcher, sym, ens)
        ot = query_opentargets(fetcher, ens)
        ct = query_clinical_trials(fetcher, sym, cond)
        fanout_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        api_sum_ms = round(gtex["latency_ms"] + hpa["latency_ms"] + ot["latency_ms"] + ct["latency_ms"], 2)
        fanout_latencies_ms.append(api_sum_ms)
        genes_out[sym] = {
            "gtex_v2": gtex,
            "human_protein_atlas": hpa,
            "open_targets_v4": ot,
            "clinical_trials_v2": ct,
            "sum_api_latency_ms": api_sum_ms,
            "wall_clock_including_throttle_ms": fanout_ms,
        }
    return {"genes": genes_out, "per_gene_sum_api_latency_ms": fanout_latencies_ms}


def _summarize_api_latencies(pass_data: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    genes = pass_data["genes"]
    for api_key in ("gtex_v2", "human_protein_atlas", "open_targets_v4", "clinical_trials_v2"):
        latencies = sorted(genes[g][api_key]["latency_ms"] for g in genes)
        payloads = [genes[g][api_key].get("payload_bytes") or genes[g][api_key].get("entry_payload_bytes", 0) for g in genes]
        summary[api_key] = {
            "status": "ok",
            "median_ms": latencies[len(latencies) // 2],
            "max_ms": latencies[-1],
            "max_payload_bytes": max(payloads),
        }
    return summary


def main() -> int:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_store: dict[str, Any] = {}

    cold_client = PoliteClient(cache=cache_store, use_cache=False)
    try:
        cold_pass = _run_pass(cold_client)
    finally:
        cold_client.close()

    CACHE_PATH.write_text(json.dumps(cache_store, indent=2), encoding="utf-8")

    loaded_cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    warm_client = PoliteClient(cache=loaded_cache, use_cache=True)
    try:
        warm_pass = _run_pass(warm_client)
    finally:
        warm_client.close()

    cold_summary = _summarize_api_latencies(cold_pass)
    warm_summary = _summarize_api_latencies(warm_pass)

    nkx_tissues = [t["tissue"] for t in cold_pass["genes"]["NKX2-1"]["gtex_v2"]["top_5_tissues"]]
    erbb2_ot = cold_pass["genes"]["ERBB2"]["open_targets_v4"]
    erbb2_hpa = cold_pass["genes"]["ERBB2"]["human_protein_atlas"]
    egfr_ct = cold_pass["genes"]["EGFR"]["clinical_trials_v2"]

    assertions = {
        "gtex_54_tissues_for_all_genes": all(
            cold_pass["genes"][g]["gtex_v2"]["tissue_count"] >= 50 for g in cold_pass["genes"]
        ),
        "nkx2_1_peaks_in_thyroid_or_lung": any(
            "thyroid" in (t or "").lower() or "lung" in (t or "").lower() for t in nkx_tissues[:2]
        ),
        "erbb2_hpa_has_subcellular_location": bool(erbb2_hpa["subcellular_locations"]),
        "erbb2_opentargets_has_tractability_and_drugs": (
            erbb2_ot["positive_tractability_count"] > 0 and erbb2_ot["drug_count"] > 0
        ),
        "egfr_luad_has_recruiting_trials": egfr_ct["total_recruiting_count"] > 0,
    }

    report = {
        "licenses": API_LICENSES,
        "cold_summary": cold_summary,
        "warm_summary": warm_summary,
        "cold_4api_single_gene_max_ms": max(cold_pass["per_gene_sum_api_latency_ms"]),
        "warm_4api_single_gene_max_ms": max(warm_pass["per_gene_sum_api_latency_ms"]),
        "assertions": assertions,
        "cold_details": cold_pass["genes"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("## 4 Zero-Key Science API Probe")
    print("| API | Cold Median (ms) | Cold Max (ms) | Warm Cache Max (ms) | Max Payload (KB) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for api_key in ("gtex_v2", "human_protein_atlas", "open_targets_v4", "clinical_trials_v2"):
        c = cold_summary[api_key]
        w = warm_summary[api_key]
        kb = c["max_payload_bytes"] / 1024.0
        print(f"| {api_key} | {c['median_ms']:.1f} | {c['max_ms']:.1f} | {w['max_ms']:.3f} | {kb:.1f} |")

    print(f"\n- Cold 4-API fan-out max (per gene, excluding throttle sleep): {report['cold_4api_single_gene_max_ms']:.1f} ms")
    print(f"- Warm cached 4-API fan-out max: {report['warm_4api_single_gene_max_ms']:.3f} ms")
    print(f"- Schema assertions: {assertions}")
    print(f"- Report saved: {REPORT_PATH}")

    return 0 if all(assertions.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
