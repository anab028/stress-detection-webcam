from modules.capture import FaceCapture
import cv2

cap = FaceCapture(0)  # 0 = default webcam

while True:
    frame, roi = cap.get_frame()
    if frame is None:
        break

    cv2.imshow("Webcam", frame)
    if roi is not None:
        cv2.imshow("ROI (Forehead)", roi)

    # press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
