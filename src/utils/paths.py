from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
MODEL_DIR = PROJECT_ROOT / "models"


def ensure_project_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)

