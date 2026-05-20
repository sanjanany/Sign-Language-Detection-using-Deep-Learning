import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

DATA_DIR = DATA_DIR = r"C:\Users\shind\OneDrive\Desktop\sign_mini_Project_"


GESTURES = ["HELLO", "STOP", "YES", "NO", "I_LOVE_YOU", "OK"]

X = []
Y = []

for idx, gesture in enumerate(GESTURES):
    gesture_folder = os.path.join(DATA_DIR, gesture)
    for file in os.listdir(gesture_folder):
        data = np.load(os.path.join(gesture_folder, file))
        X.append(data)
        Y.append(idx)

X = np.array(X)
Y = tf.keras.utils.to_categorical(Y, num_classes=len(GESTURES))

# Build Model
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(GESTURES), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(X, Y, epochs=25, batch_size=16)

model.save("hand_gesture_model.h5")

print("\n✅ Model training completed and saved successfully!")
