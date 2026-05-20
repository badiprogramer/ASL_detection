import pandas as pd

from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from config import CSV_PATH

df = pd.read_csv(CSV_PATH)

print("Liczba wszystkich próbek:", len(df))
print("\nLiczba próbek na literę:")
print(df["label"].value_counts())

print("\nProcentowy udział klas:")
print((df["label"].value_counts(normalize=True) * 100).round(2))