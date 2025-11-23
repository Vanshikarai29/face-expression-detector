import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('emotion_cnn_model.h5')
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Helper function to predict emotion
def predict_emotion(face_img):
    img = cv2.resize(face_img, (48, 48))
    img = img / 255.0
    img = np.expand_dims(img, axis=(0, -1))  # shape: (1, 48, 48, 1)
    pred = model.predict(img)
    emotion = emotion_labels[np.argmax(pred)]
    return emotion

# Start webcam
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        if face_img.shape[0] > 0 and face_img.shape[1] > 0:
            emotion = predict_emotion(face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imshow('Facial Emotion Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
