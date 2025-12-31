import cv2
import mediapipe as mp
import pyautogui

pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm = handLms.landmark

            index_x = int(lm[8].x * w)
            index_y = int(lm[8].y * h)

            screen_x = screen_w * lm[8].x
            screen_y = screen_h * lm[8].y

            pyautogui.moveTo(screen_x, screen_y)

            # Click gesture (index + middle close)
            if abs(lm[8].y - lm[12].y) < 0.02:
                pyautogui.click()

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Cursor Control", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
