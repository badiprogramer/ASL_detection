import os
import shutil

from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from config import CSV_PATH, DEBUG_DIR, LABELS, MODELS_DIR, RESULTS_DIR

def ask_yes_no(message):
    return input(f"{message} wpisz YES: ") == "YES"


def delete_csv():
    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
        print(f"Usunięto plik: {CSV_PATH}")
    else:
        print(f"Plik {CSV_PATH} nie istnieje.")


def clear_debug_images():
    if os.path.exists(DEBUG_DIR):
        shutil.rmtree(DEBUG_DIR)
        print(f"Usunięto folder: {DEBUG_DIR}")

    os.makedirs(DEBUG_DIR, exist_ok=True)

    for label in LABELS:
        os.makedirs(os.path.join(DEBUG_DIR, label), exist_ok=True)

    print("Utworzono puste foldery debug_images dla liter.")


def clear_folder(folder_path, recreate=True):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
        print(f"Usunięto folder: {folder_path}")
    else:
        print(f"Folder {folder_path} nie istnieje.")

    if recreate:
        os.makedirs(folder_path, exist_ok=True)
        print(f"Utworzono pusty folder: {folder_path}")


def main():
    print("UWAGA: Ten skrypt może usunąć gestures.csv oraz wybrane foldery.")
    confirm = input("Czy chcesz przejść do czyszczenia? wpisz YES: ")

    if confirm != "YES":
        print("Anulowano.")
        return

    if ask_yes_no(f"Czy usunąć plik {CSV_PATH}?"):
        delete_csv()

    if ask_yes_no(f"Czy wyczyścić folder {DEBUG_DIR}?"):
        clear_debug_images()

    if ask_yes_no(f"Czy wyczyścić folder {MODELS_DIR}?"):
        clear_folder(MODELS_DIR)

    if ask_yes_no(f"Czy wyczyścić folder {RESULTS_DIR}?"):
        clear_folder(RESULTS_DIR)

    print("Czyszczenie zakończone.")


if __name__ == "__main__":
    main()