import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

GESTURES = ["HELLO", "STOP", "YES", "NO", "I_LOVE_YOU", "OK"]

model = tf.keras.models.load_model("hand_gesture_model.h5")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(imgRGB)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        data = []
        hand = result.multi_hand_landmarks[0]
        for lm in hand.landmark:
            data.extend([lm.x, lm.y, lm.z])

        data = np.array(data).reshape(1, -1)
        pred = model.predict(data)
        class_id = np.argmax(pred)
        gesture_name = GESTURES[class_id]

        cv2.putText(frame, gesture_name, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 0), 3)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
