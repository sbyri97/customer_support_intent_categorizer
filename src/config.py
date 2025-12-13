import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "complaints.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "complaints_clean.csv"
MODELS_DIR = BASE_DIR / "models"

os.makedirs(DATA_DIR / "raw", exist_ok=True)
os.makedirs(DATA_DIR / "processed", exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
MIN_TEXT_LENGTH = 20
RANDOM_STATE = 42
TEST_SIZE = 0.2
