from fer import FER
import cv2

detector = FER()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = detector.detect_emotions(frame)

    if results:
        emotions = results[0]['emotions']
        print(emotions)

    cv2.imshow("Emotion Detection Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
