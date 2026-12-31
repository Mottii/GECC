"""Local CLI orchestrator for DetectAI Stage 2 Kaggle jobs (enforces $0 golden rules)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
KAGGLE_DIR = Path(__file__).resolve().parent
STAGE_DIR = ROOT / "data" / "spike" / "kaggle_stage"

JOB_MAP: dict[str, dict[str, str]] = {
    "01": {
        "folder": "01_prepare_data",
        "notebook": "01_prepare_data.ipynb",
        "slug": "detectai-stage2-01-prepare-data",
    },
    "02": {
        "folder": "02_cpu_benchmark",
        "notebook": "02_cpu_benchmark.ipynb",
        "slug": "detectai-stage2-02-cpu-benchmark",
    },
    "03": {
        "folder": "03_gpu_bulkrnabert",
        "notebook": "03_gpu_bulkrnabert.ipynb",
        "slug": "detectai-stage2-03-gpu-bulkrnabert",
    },
}


def validate_kernel_metadata(job_key: str, meta: dict[str, Any], username: str) -> None:
    """Validate Kaggle kernel metadata against the three zero-cost golden rules."""
    expected_prefix = f"{username}/"
    if not str(meta.get("id", "")).startswith(expected_prefix):
        raise ValueError(f"Job {job_key} metadata id must start with '{expected_prefix}', got '{meta.get('id')}'.")
    if meta.get("enable_tpu") is not False:
        raise ValueError(f"Job {job_key} must keep enable_tpu=False.")

    if job_key in ("01", "02"):
        if meta.get("enable_gpu") is not False:
            raise ValueError(f"Golden Rule #1 violated: Job {job_key} MUST keep enable_gpu=False (0 GPU hours).")
    elif job_key == "03":
        if meta.get("enable_gpu") is not True:
            raise ValueError("Job 03 must set enable_gpu=True.")
        if meta.get("machine_shape") != "NvidiaTeslaT4":
            raise ValueError("Job 03 must explicitly specify machine_shape='NvidiaTeslaT4' to target T4 x2.")

    ks = meta.get("kernel_sources", [])
    if job_key == "02" and f"{username}/{JOB_MAP['01']['slug']}" not in ks:
        raise ValueError("Golden Rule #2 violated: Job 02 must mount Job 01 via kernel_sources.")
    if job_key == "03":
        for req in ("01", "02"):
            if f"{username}/{JOB_MAP[req]['slug']}" not in ks:
                raise ValueError(f"Golden Rule #2 violated: Job 03 must mount Job {req} via kernel_sources.")


def render_job_bundle(
    job_key: str,
    username: str,
    stage_root: Path = STAGE_DIR,
    repo_url: str | None = None,
    branch: str | None = None,
) -> Path:
    """Render kernel-metadata.json and notebook into gitignored staging directory."""
    spec = JOB_MAP[job_key]
    src_dir = KAGGLE_DIR / spec["folder"]
    tpl_path = src_dir / "kernel-metadata.template.json"
    nb_path = src_dir / spec["notebook"]

    raw_tpl = tpl_path.read_text(encoding="utf-8")
    rendered_text = raw_tpl.replace("__KAGGLE_USERNAME__", username)
    meta = json.loads(rendered_text)
    validate_kernel_metadata(job_key, meta, username)

    dest_dir = Path(stage_root) / spec["folder"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    nb_text = nb_path.read_text(encoding="utf-8")
    if repo_url:
        nb_text = nb_text.replace("https://github.com/Mottii/GECC.git", repo_url)
    if branch:
        nb_text = nb_text.replace("spike/v2-feasibility", branch)
    (dest_dir / spec["notebook"]).write_text(nb_text, encoding="utf-8")

    return dest_dir


def _run_kaggle_cmd(cmd: list[str], dry_run: bool) -> int:
    printable = " ".join(cmd)
    if dry_run:
        print(f"[dry-run] {printable}")
        return 0
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle CLI not found on PATH. Install with `pip install kaggle` and place credentials at ~/.kaggle/kaggle.json."
        )
    print(f"[exec] {printable}", flush=True)
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Push, check, or pull DetectAI Stage 2 Kaggle jobs.")
    parser.add_argument("--job", choices=("01", "02", "03", "all"), default="all")
    parser.add_argument("--action", choices=("push", "status", "pull"), required=True)
    parser.add_argument("--username", default=os.environ.get("KAGGLE_USERNAME", ""))
    parser.add_argument("--stage-dir", type=Path, default=STAGE_DIR)
    parser.add_argument("--pull-dir", type=Path, default=ROOT / "data" / "spike" / "kaggle_outputs")
    parser.add_argument("--repo-url", default=None)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    username = args.username.strip()
    if not username:
        parser.error("Provide --username or set KAGGLE_USERNAME environment variable.")

    jobs = ["01", "02", "03"] if args.job == "all" else [args.job]
    for job_key in jobs:
        spec = JOB_MAP[job_key]
        kernel_id = f"{username}/{spec['slug']}"

        if args.action == "push":
            staged_dir = render_job_bundle(
                job_key,
                username=username,
                stage_root=args.stage_dir,
                repo_url=args.repo_url,
                branch=args.branch,
            )
            rc = _run_kaggle_cmd(["kaggle", "kernels", "push", "-p", str(staged_dir)], dry_run=args.dry_run)
        elif args.action == "status":
            rc = _run_kaggle_cmd(["kaggle", "kernels", "status", kernel_id], dry_run=args.dry_run)
        else:
            out_dir = args.pull_dir / spec["folder"]
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
            rc = _run_kaggle_cmd(
                ["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)],
                dry_run=args.dry_run,
            )
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
