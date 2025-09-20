import cv2
import mediapipe as mp
import screen_brightness_control as sbc
import numpy as np
from collections import deque

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Smoothing buffer
smooth_values = deque(maxlen=5)  # keeps last 5 values

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, c = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    brightness = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Thumb & Index tip
            x1, y1 = lm_list[4]
            x2, y2 = lm_list[8]

            # Draw circles & line
            cv2.circle(img, (x1, y1), 8, (255, 0, 0), -1)
            cv2.circle(img, (x2, y2), 8, (255, 0, 0), -1)
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Distance between fingers
            distance = np.hypot(x2 - x1, y2 - y1)

            # Map distance to brightness
            raw_brightness = np.interp(distance, [20, 200], [0, 100])

            # Smoothing
            smooth_values.append(raw_brightness)
            brightness = int(np.mean(smooth_values))

            # Set brightness
            sbc.set_brightness(brightness)

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Draw brightness bar
    if brightness is not None:
        bar_y = np.interp(brightness, [0, 100], [h - 50, 50])
        cv2.rectangle(img, (50, 50), (100, h - 50), (200, 200, 200), 3)
        cv2.rectangle(img, (50, int(bar_y)), (100, h - 50), (0, 255, 0), -1)
        cv2.putText(img, f'{brightness}%', (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Brightness Control (Smooth + Bar)", img)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()