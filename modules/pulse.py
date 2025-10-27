import numpy as np
from numpy.linalg import inv
from modules.cdf import CDF
from modules.asf import ASF

# Optional preprocessing flags
PRE_STEP_ASF = False
PRE_STEP_CDF = False

class Pulse:
    def __init__(self, framerate, signal_size, batch_size, image_size=256):
        self.framerate = float(framerate)
        self.signal_size = signal_size
        self.batch_size = batch_size
        self.minFreq = 0.9   # minimum heart rate frequency (Hz)
        self.maxFreq = 3.0   # maximum heart rate frequency (Hz)
        self.fft_spec = []   # store frequency spectra for plotting
        self.prev_HR = None  # previous HR value for smoothing

    def get_pulse(self, mean_rgb):
        seg_t = 3.2  # segment time in seconds
        l = int(self.framerate * seg_t)
        H = np.zeros(self.signal_size)
        B = [int(0.8 // (self.framerate / l)), int(4 // (self.framerate / l))]

        for t in range(0, (self.signal_size - l + 1)):
            C = mean_rgb[t:t+l, :].T

            # optional preprocessing
            if PRE_STEP_CDF:
                C = CDF(C, B)
            if PRE_STEP_ASF:
                C = ASF(C)

            # POS algorithm
            mean_color = np.mean(C, axis=1)
            diag_mean_color_inv = np.linalg.inv(np.diag(mean_color))
            Cn = np.matmul(diag_mean_color_inv, C)

            # project signals to pulsatile subspace
            projection_matrix = np.array([[0, 1, -1], [-2, 1, 1]])
            S = np.matmul(projection_matrix, Cn)

            # normalize
            std0 = np.std(S[0, :]) + 1e-6
            std1 = np.std(S[1, :]) + 1e-6
            std_ratio = std0 / std1

            # weighted sum
            P = np.matmul(np.array([1, std_ratio]), S)
            P = P - np.mean(P)

            H[t:t+l] += P

        # normalize final signal
        H = (H - np.mean(H)) / (np.std(H) + 1e-6)
        return H

    def get_rfft_hr(self, signal):
        signal = signal.flatten()
        signal = signal - np.mean(signal)

        # apply hamming window
        window = np.hamming(len(signal))
        signal = signal * window

        # compute FFT
        fft_data = np.abs(np.fft.rfft(signal))
        freq = np.fft.rfftfreq(len(signal), 1.0 / self.framerate)

        # keep only heart rate frequencies
        fft_data[(freq < self.minFreq) | (freq > self.maxFreq)] = 0

        bpm_freq = 60.0 * freq
        max_index = np.argmax(fft_data)
        peak_freq = freq[max_index]
        HR = 60.0 * peak_freq

        # clip to physiological range
        HR = np.clip(HR, 50, 120)

        # smooth HR updates
        if self.prev_HR is None:
            self.prev_HR = HR
        else:
            HR = 0.7 * self.prev_HR + 0.3 * HR
            self.prev_HR = HR

        self.fft_spec.append(fft_data)
        return HR
