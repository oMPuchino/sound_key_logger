"""Central path helper: keeps data, models and results in their own folders."""
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
TUNER_DIR = os.path.join(RESULTS_DIR, "tuner")

_BY_EXT = {
    ".h5": MODELS_DIR, ".keras": MODELS_DIR, ".npy": MODELS_DIR,
    ".wav": DATA_DIR, ".csv": DATA_DIR, ".txt": DATA_DIR,
    ".png": RESULTS_DIR,
}


def resolve(*parts):
    """Return the absolute path of a project file, chosen by its extension."""
    parts = [p.replace("\\", "/") for p in parts]  # CSV metadata uses Windows separators
    ext = os.path.splitext(parts[-1])[1].lower()
    return os.path.join(_BY_EXT.get(ext, ROOT_DIR), *parts)