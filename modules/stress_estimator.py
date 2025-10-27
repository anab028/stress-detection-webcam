import numpy as np
from collections import deque

class StressEstimator:
    """
    Estimates stress level based on heart rate variability (HRV).
    Low variability = higher stress.
    """

    def __init__(self, window_size=30):
        self.hr_window = deque(maxlen=window_size)

    def update(self, hr):
        # Save latest HR value
        self.hr_window.append(hr)

        # Not enough samples yet
        if len(self.hr_window) < 5:
            return "Calibrating..."

        # Compute short-term HRV (standard deviation)
        hrv = np.std(self.hr_window)

        # Heuristic classification
        if hrv > 5:
            level = "Low Stress 😌"
        elif 2 < hrv <= 5:
            level = "Medium Stress 😐"
        else:
            level = "High Stress 😰"

        return level
