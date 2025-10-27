import cv2
import numpy as np
import time
from collections import deque
from fer import FER                         # 👈 Emotion detection library
from modules.capture import FaceCapture
from modules.pulse import Pulse
from modules.stress_estimator import StressEstimator

# ===================== INITIALIZATION =====================
facecap = FaceCapture()
pulse = Pulse(framerate=30, signal_size=300, batch_size=30)
stress_est = StressEstimator()
emotion_detector = FER()                    # 👈 Initialize emotion detector

color_buffer = deque(maxlen=pulse.signal_size)
signal_window = deque(maxlen=300)
prev_gray = None                            # 👈 Used for motion detection

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found")
    exit()

print("Press q to quit")
start_time = time.time()
frame_count = 0

# ===================== MAIN LOOP =====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    roi, annotated = facecap.get_face_and_forehead(frame)

    if roi is not None and roi.size > 0:
        # ---------- Collect color data ----------
        mean_rgb = np.mean(np.mean(roi, axis=0), axis=0)
        color_buffer.append(mean_rgb)

        # ---------- Process when enough frames ----------
        if len(color_buffer) == pulse.signal_size:
            mean_rgb_array = np.array(color_buffer)
            hr_signal = pulse.get_pulse(mean_rgb_array)
            hr = pulse.get_rfft_hr(hr_signal)
            stress = stress_est.update(hr)

            # ---------- Normalize HR signal for plotting ----------
            hr_signal = (hr_signal - np.mean(hr_signal)) / (np.std(hr_signal) + 1e-6)
            hr_signal *= 1.5
            signal_window.extend(hr_signal[-10:])
            signal = np.array(signal_window)

            # ---------- Create ECG-like waveform ----------
            plot_h, plot_w = 200, 400
            plot = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
            if len(signal) > 1:
                norm_signal = cv2.normalize(signal, None, -1, 1, cv2.NORM_MINMAX)
                center_y = plot_h // 2
                pts = np.array([
                    [int(i * plot_w / len(norm_signal)),
                     int(center_y - norm_signal[i] * 60)]
                    for i in range(len(norm_signal))
                ])
                cv2.polylines(plot, [pts], isClosed=False, color=(0, 255, 0), thickness=2)
            cv2.putText(plot, "rPPG Waveform", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # ---------- MOTION ANALYSIS ----------
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_score = 0
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_score = np.sum(diff) / diff.size
            prev_gray = gray

            # ---------- EMOTION ANALYSIS ----------
            emotion_type = "Neutral"
            try:
                emotions = emotion_detector.detect_emotions(frame)
                if emotions:
                    dominant_emotion = emotions[0]['emotions']
                    emotion_type = max(dominant_emotion, key=dominant_emotion.get)
            except Exception as e:
                print("Emotion detection error:", e)

            # ---------- STRESSOR CLASSIFICATION ----------
            if emotion_type in ["angry", "fear", "sad"]:
                stressor = "Emotional stress"
            elif motion_score > 10000:
                stressor = "Physical stress"
            elif emotion_type == "neutral" and hr > 95:
                stressor = "Cognitive stress"
            else:
                stressor = "Calm"

            # ---------- DISPLAY INFO ----------
            cv2.putText(annotated, f"HR: {int(hr)} BPM", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated, f"Stress: {stress}", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(annotated, f"Emotion: {emotion_type}", (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(annotated, f"Stressor: {stressor}", (30, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # ---------- Combine waveform + camera feed ----------
            resized_plot = cv2.resize(plot, (400, 480))
            resized_cam = cv2.resize(annotated, (640, 480))
            combined = np.hstack((resized_cam, resized_plot))
            cv2.imshow("Context-Aware Stress Detection", combined)

        else:
            # ---------- Not enough frames yet ----------
            cv2.putText(annotated,
                        f"Collecting frames: {len(color_buffer)}/{pulse.signal_size}",
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Context-Aware Stress Detection", annotated)
    else:
        # ---------- No face detected ----------
        cv2.putText(frame, "No face detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Context-Aware Stress Detection", frame)

    # ---------- Quit ----------
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ===================== CLEANUP =====================
elapsed_time = time.time() - start_time
fps = frame_count / elapsed_time
print(f"Average FPS: {fps:.2f}")

cap.release()
cv2.destroyAllWindows()
