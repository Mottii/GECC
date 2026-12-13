"""Structural integrity and hygiene tests for P2 notebooks, Docker/CI configs, and deliverables."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_demo_profiles_single_source_of_truth():
    assert not (ROOT / "app" / "frontend" / "demo_profiles.json").exists()
    artifact_demo = ROOT / "models" / "artifacts" / "demo_profiles.json"
    assert artifact_demo.exists()
    data = json.loads(artifact_demo.read_text(encoding="utf-8"))
    assert set(data.keys()) >= {"brca", "kirc", "sample46"}


def test_docker_dependencies_and_ci_configs():
    dockerignore = ROOT / ".dockerignore"
    assert dockerignore.exists()
    ignore_lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines() if line.strip()}
    for required in (".git", ".venv", ".env", "data/raw", "*.zip"):
        assert required in ignore_lines, f".dockerignore missing '{required}'"

    req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for unused in ("torchvision", "xgboost", "plotly", "umap-learn"):
        assert unused not in req_txt, f"Unused package '{unused}' still in requirements.txt"

    assert (ROOT / "requirements-dev.txt").exists()

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER app" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists()
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in ci and "test" in ci["jobs"]


def test_notebooks_are_executed_without_errors():
    notebooks = [
        ("01_eda.ipynb", 4),
        ("02_preprocessing.ipynb", 1),
        ("03_model_experiments.ipynb", 3),
    ]
    for name, expected_min_pngs in notebooks:
        nb_path = ROOT / "notebooks" / name
        assert nb_path.exists()
        raw_text = nb_path.read_text(encoding="utf-8")
        assert "/Users/" not in raw_text, f"Local machine path leaked in {name}"
        nb = json.loads(raw_text)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert code_cells, f"{name} must contain code cells"
        png_count = 0
        for cell in code_cells:
            assert cell.get("execution_count") is not None, f"Unexecuted cell in {name}"
            for output in cell.get("outputs", []):
                assert output.get("output_type") != "error", f"Error output in {name}: {output}"
                if "image/png" in output.get("data", {}):
                    png_count += 1
        assert png_count >= expected_min_pngs, f"{name} expected >= {expected_min_pngs} PNGs, got {png_count}"


def test_capstone_deliverables_exist_and_valid():
    deliv_dir = ROOT / "deliverables"
    action_plan = deliv_dir / "Action Plan.docx"
    wbs = deliv_dir / "Work Breakdown Structure.xlsx"
    report = deliv_dir / "Final Report.docx"
    deck = deliv_dir / "DetectAI_Presentation.pptx"

    for path in (action_plan, wbs, report, deck):
        assert path.exists(), f"Missing deliverable: {path}"
        assert path.stat().st_size > 5_000, f"Deliverable unexpectedly small: {path}"

    # Verify Action Plan.docx
    with zipfile.ZipFile(action_plan) as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "DetectAI" in doc_xml
        assert "Track 2" in doc_xml

    # Verify Final Report.docx contains 3 embedded PNG figures and verified metrics
    with zipfile.ZipFile(report) as zf:
        names = zf.namelist()
        media_pngs = [n for n in names if n.startswith("word/media/") and n.endswith(".png")]
        assert len(media_pngs) == 3, f"Expected 3 embedded PNG figures in Final Report.docx, found {media_pngs}"
        report_xml = zf.read("word/document.xml").decode("utf-8")
        assert "99.88%" in report_xml
        assert "1.4451" in report_xml

    # Verify Work Breakdown Structure.xlsx has WBS_Schedule + Summary with live formulas
    with zipfile.ZipFile(wbs) as zf:
        workbook_xml = zf.read("xl/workbook.xml").decode("utf-8")
        assert "WBS_Schedule" in workbook_xml
        assert "Summary" in workbook_xml
        sheet_xmls = [zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("xl/worksheets/sheet")]
        combined_sheets = "\n".join(sheet_xmls)
        assert "COUNTIF(" in combined_sheets
        assert "SUM(" in combined_sheets
        assert "SUMIF(" in combined_sheets

    # Verify DetectAI_Presentation.pptx has 9 slides + speaker notes
    with zipfile.ZipFile(deck) as zf:
        slide_files = [
            n for n in zf.namelist()
            if n.startswith("ppt/slides/slide") and n.endswith(".xml")
        ]
        note_files = [
            n for n in zf.namelist()
            if n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml")
        ]
        assert len(slide_files) == 9, f"Expected 9 slides, found {len(slide_files)}"
        assert len(note_files) == 9, f"Expected 9 speaker notes slides, found {len(note_files)}"
        slide8_text = "".join(ET.fromstring(zf.read("ppt/slides/slide8.xml")).itertext())
        assert "Standard Approach" in slide8_text

    # Deeper structural validation when python-docx / openpyxl / python-pptx are installed (requirements-dev.txt)
    try:
        from docx import Document as DocxDocument
        from openpyxl import load_workbook
        from pptx import Presentation as PptxPresentation
    except ImportError:
        return

    ap_doc = DocxDocument(str(action_plan))
    assert len(ap_doc.tables) >= 2

    rep_doc = DocxDocument(str(report))
    assert len(rep_doc.inline_shapes) == 3

    wb = load_workbook(str(wbs), data_only=False)
    assert set(wb.sheetnames) == {"WBS_Schedule", "Summary"}
    assert wb["Summary"]["B5"].value.startswith("=COUNTA(")

    prs = PptxPresentation(str(deck))
    assert len(prs.slides) == 9
    assert all(s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip() for s in prs.slides)
