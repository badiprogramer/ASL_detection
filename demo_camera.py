import cv2
import mediapipe as mp
import numpy as np
import joblib
import time

from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))


# =========================
# WCZYTANIE MODELU
# =========================

from config import MODELS_DIR
import joblib

model = joblib.load(MODELS_DIR / "rf_model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")


# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def landmarks_to_array(hand_landmarks):
    """
    Zamienia 21 punktów dłoni na tablicę liczb:
    [x0, y0, x1, y1, ..., x20, y20]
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

    return np.array(row).reshape(1, -1)


def predict_letter(hand_landmarks):
    """
    Przewiduje literę oraz confidence.
    """

    features = landmarks_to_array(hand_landmarks)
    features = scaler.transform(features)

    probabilities = model.predict_proba(features)[0]

    predicted_index = np.argmax(probabilities)
    confidence = probabilities[predicted_index]

    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    return predicted_label, confidence


def draw_ui(frame, predicted_letter, confidence, fps):
    """
    Rysuje wynik predykcji, confidence i FPS.
    """

    cv2.putText(
        frame,
        f"Predicted: {predicted_letter}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence * 100:.1f}%",
        (10, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    # cv2.putText(
    #     frame,
    #     f"FPS: {fps:.1f}",
    #     (10, 135),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.9,
    #     (255, 255, 255),
    #     2
    # )

    cv2.putText(
        frame,
        "ESC = exit",
        (10, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


def main():

    cap = cv2.VideoCapture(0)
    prev_time = time.time()

    if not cap.isOpened():
        print("Nie udalo sie uruchomic kamerki.")
        return

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:

            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            ret, frame = cap.read()

            if not ret:
                print("Nie udalo sie odczytac obrazu.")
                break

            # Odbicie lustrzane
            frame = cv2.flip(frame, 1)

            # Konwersja BGR -> RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detekcja dłoni
            results = hands.process(rgb_frame)

            predicted_letter = "..."
            confidence = 0.0

            if results.multi_hand_landmarks:

                hand_landmarks = results.multi_hand_landmarks[0]

                # Rysowanie dłoni
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Predykcja litery
                predicted_letter, confidence = predict_letter(hand_landmarks)

            # UI
            draw_ui(frame, predicted_letter, confidence, fps)

            # Wyświetlenie obrazu
            cv2.imshow("Sign Language Recognition", frame)

            # ESC = wyjście
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()