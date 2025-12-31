import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []
            h, w, _ = img.shape

            for lm in handLms.landmark:
                lmList.append((int(lm.x * w), int(lm.y * h)))

            x1, y1 = lmList[4]   # Thumb tip
            x2, y2 = lmList[8]   # Index tip

            length = math.hypot(x2 - x1, y2 - y1)

            brightness = np.interp(length, [30, 200], [0, 100])
            sbc.set_brightness(int(brightness))

            cv2.circle(img, (x1, y1), 8, (255, 0, 0), -1)
            cv2.circle(img, (x2, y2), 8, (255, 0, 0), -1)
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Brightness Control", img)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
