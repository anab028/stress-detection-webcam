import cv2
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fftpack import fft, fftfreq

class RPPGExtractor:
    def __init__(self, fps=30):
        self.fps = fps
        self.buffer_size = fps * 10   # store 10 s of frames
        self.signal_buffer = []
        self.freq_range = (0.7, 3.0)  # 42–180 BPM

    def extract_mean_green(self, frame):
        """Return mean green-channel intensity from skin area."""
        roi = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(roi, (200, 200))
        return np.mean(roi[:, :, 1])  # green channel

    def bandpass_filter(self, data):
        b, a = butter(3, [self.freq_range[0]/(self.fps/2),
                          self.freq_range[1]/(self.fps/2)], btype='band')
        return filtfilt(b, a, data)

    def get_heart_rate(self, frame):
        value = self.extract_mean_green(frame)
        self.signal_buffer.append(value)
        if len(self.signal_buffer) > self.buffer_size:
            self.signal_buffer.pop(0)

        if len(self.signal_buffer) < self.fps * 5:  # wait 5 s before estimate
            return None

        filtered = self.bandpass_filter(np.array(self.signal_buffer))
        N = len(filtered)
        freqs = fftfreq(N, 1/self.fps)
        fft_mag = np.abs(fft(filtered))[:N//2]
        freqs = freqs[:N//2]

        # find peak in physiological band
        mask = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])
        peak_freq = freqs[mask][np.argmax(fft_mag[mask])]
        bpm = 60 * peak_freq
        return bpm
