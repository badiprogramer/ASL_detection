import cv2
import csv
import os
import mediapipe as mp


from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from config import DATA_DIR, CSV_PATH, DEBUG_DIR, LABELS





# PRZYGOTOWANIE FOLDERÓW

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)

# Dla każdej litery tworzymy osobny folder na obrazki
for label in LABELS:
    os.makedirs(os.path.join(DEBUG_DIR, label), exist_ok=True)



# MEDIAPIPE

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def create_csv_header():
    """
    Tworzy nagłówek CSV:
    x0, y0, x1, y1, ..., x20, y20, label

    MediaPipe zwraca 21 punktów dłoni.
    Każdy punkt ma współrzędne x oraz y.
    """
    header = []

    for i in range(21):
        header.append(f"x{i}")
        header.append(f"y{i}")

    header.append("label")

    return header


def landmarks_to_array(hand_landmarks, label):
    """
    Zamienia punkty dłoni z MediaPipe na jeden wiersz danych.

    hand_landmarks:
        21 punktów dłoni

    label:
        litera, np. "A", "B", "L"

    Wynik:
        lista 42 liczb + etykieta
    """
    row = []

    # Punkt 0 = wrist (nadgarstek)
    wrist_x = hand_landmarks.landmark[0].x
    wrist_y = hand_landmarks.landmark[0].y

    for point in hand_landmarks.landmark:

        normalized_x = point.x - wrist_x
        normalized_y = point.y - wrist_y

        row.append(normalized_x)
        row.append(normalized_y)

    row.append(label)

    return row


def save_to_csv(hand_landmarks, label):
    """
    Zapisuje jedną próbkę do pliku CSV.

    Jedna próbka = 21 punktów dłoni + etykieta litery.
    """
    file_exists = os.path.isfile(CSV_PATH)

    row = landmarks_to_array(hand_landmarks, label)

    with open(CSV_PATH, mode="a", newline="") as file:
        writer = csv.writer(file)

        # Jeżeli plik CSV jeszcze nie istnieje,
        # dodajemy pierwszy wiersz z nazwami kolumn.
        if not file_exists:
            writer.writerow(create_csv_header())

        writer.writerow(row)


def save_debug_image(frame, label):
    label_dir = os.path.join(DEBUG_DIR, label)

    image_count = len(os.listdir(label_dir))
    image_path = os.path.join(label_dir, f"{label}_{image_count}.jpg")

    cv2.imwrite(image_path, frame)

    return image_count + 1


def save_sample(hand_landmarks, label, frame):
    save_to_csv(hand_landmarks, label)
    debug_count = save_debug_image(frame, label)

    print(f"Zapisano próbkę: {label} | Obrazków debugowych dla {label}: {debug_count}")


def draw_instruction_text(frame):
    """
    Rysuje instrukcje na obrazie z kamerki.
    """
    available_labels = " ".join(LABELS)

    cv2.putText(
        frame,
        f"Pokaz gest i nacisnij: {available_labels}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "ESC = koniec",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


def main():
    """
    Główna funkcja programu.

    Program:
    1. uruchamia kamerkę,
    2. wykrywa dłoń,
    3. rysuje punkty dłoni,
    4. po naciśnięciu litery zapisuje próbkę.
    """

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Nie udało się uruchomić kamerki.")
        return

    # ---------
    # TODO: resize to full screen
    # ---------

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Nie udało się odczytać obrazu z kamerki.")
                break

            # Odbicie lustrzane — wygodniejsze przy pokazywaniu gestów
            frame = cv2.flip(frame, 1)

            # MediaPipe wymaga obrazu RGB, a OpenCV używa BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Wykrycie dłoni
            results = hands.process(rgb_frame)

            detected_landmarks = None

            if results.multi_hand_landmarks:
                # Bierzemy pierwszą wykrytą dłoń
                detected_landmarks = results.multi_hand_landmarks[0]

                # Rysujemy punkty dłoni i połączenia na obrazie
                mp_draw.draw_landmarks(
                    frame,
                    detected_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            draw_instruction_text(frame)

            # Pokazujemy obraz z kamerki
            cv2.imshow("Collect gesture data", frame)

            # Odczyt klawisza
            key = cv2.waitKey(1) & 0xFF

            # ESC kończy program
            if key == 27:
                break

            # Jeżeli naciśnięto literę z listy LABELS,
            # zapisujemy próbkę.
            if key != 255:
                key_char = chr(key).upper()

                if key_char in LABELS:
                    if detected_landmarks is not None:
                        save_sample(detected_landmarks, key_char, frame)
                    else:
                        print("Nie wykryto dłoni — próbka nie została zapisana.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()