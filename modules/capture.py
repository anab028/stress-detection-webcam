import cv2
import numpy as np

class FaceCapture:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def get_face_and_forehead(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return None, frame

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        fx1 = x + int(0.25 * w)
        fx2 = x + int(0.75 * w)
        fy1 = y + int(0.1 * h)
        fy2 = y + int(0.25 * h)

        roi = frame[fy1:fy2, fx1:fx2]
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 255, 0), 2)
        return roi, frame
