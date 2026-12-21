"""Build the submission archive Yersultan_Nurdaulet_final.zip.

Usage (from the project root):
    python tools/make_submission_zip.py

The archive contains one folder, Yersultan_Nurdaulet_final/, with every project file that
git tracks or would track (code, notebooks, data, model, reports, README, requirements).
Ignored files (.venv, logs, scraper checkpoints and caches) are left out.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

NAME = "Yersultan_Nurdaulet_final"
ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ["pipeline.py", "final_project.ipynb", "README.md", "requirements.txt", "models/model.joblib",
            "data/raw/air_conditioners_raw.csv", "data/new_records.csv", "reports/metrics.json",
            "reports/cv_results.csv", "reports/predictions.csv"]


def project_files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    return sorted(f for f in listed if (ROOT / f).is_file() and not f.endswith(".zip"))


def main() -> int:
    files = project_files()
    missing = [f for f in REQUIRED if f not in files]
    if missing:
        print("Error: missing before packing (run `python pipeline.py run-all --skip-scrape` and "
              f"`python pipeline.py predict --file data/new_records.csv`): {', '.join(missing)}", file=sys.stderr)
        return 1
    out = ROOT / f"{NAME}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(ROOT / f, f"{NAME}/{f}")
    print(f"{out.name}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
