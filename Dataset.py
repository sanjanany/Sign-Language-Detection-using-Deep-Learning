import cv2
import mediapipe as mp
import numpy as np
import os

GESTURES = ["HELLO", "STOP", "YES", "NO", "I_LOVE_YOU", "OK"]
DATA_DIR = r"C:\Users\shind\OneDrive\Desktop\sign_mini_Project_"

for g in GESTURES:
    os.makedirs(os.path.join(DATA_DIR, g), exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print("\n📸 Ready to capture gesture data.")
print("➡ Show gesture when prompted.")
print("➡ Press 'C' to capture frame, 'Q' to move to next gesture.\n")

for gesture in GESTURES:
    count = 0
    print(f"\nShow gesture: {gesture}")

    while count < 120:
        ret, frame = cap.read()
        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(imgRGB)

        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"{gesture} Samples: {count}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Collecting Data", frame)

        key = cv2.waitKey(1)
        if key & 0xFF == ord('c'):
            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                data = []
                for lm in hand.landmark:
                    data.extend([lm.x, lm.y, lm.z])

                np.save(os.path.join(DATA_DIR, gesture, f"{count}.npy"), np.array(data))
                count += 1

        elif key & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Data collection finished.")
