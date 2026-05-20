from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DEBUG_DIR = BASE_DIR / "debug_images"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

CSV_PATH = DATA_DIR / "gestures.csv"

LABELS = ["A", "B", "C", "L", "O", "V", "F", "I", "P", "U", "W", "Y", "M"]