# Stress Detection via Webcam

This project uses computer vision and physiological signal processing to estimate **stress levels in real time** from a webcam feed. It combines **remote photoplethysmography (rPPG)**, motion analysis, and emotion detection to provide a multimodal stress classification pipeline.

---

## 🚀 Features
- Capture face ROI (forehead region) via OpenCV
- Extract heart rate using rPPG signal processing
- Classify stress levels (low / medium / high) using a machine learning model
- Facial Emotion Recognition (FER) for contextual understanding
- Motion detection from video frames
- Extensible design for future integrations (e.g., eye-gaze tracking, Chrome extension)

---

## 📂 Project Structure
\`\`\`
stress-detection-webcam/
│── main.py              # Entry point
│── modules/             # Core modules (signal processing, estimators, etc.)
│── data/                # (Optional) Data storage
│── test_camera.py       # Webcam test script
│── test_fer.py          # Facial emotion recognition test
│── requirements.txt     # Dependencies
│── README.md            # Project documentation
\`\`\`

---

## ⚙️ Installation
Clone the repo and install dependencies:
\`\`\`bash
git clone https://github.com/anab028/stress-detection-webcam.git
cd stress-detection-webcam
pip install -r requirements.txt
\`\`\`

---

## ▶️ Usage
Run the main script:
\`\`\`bash
python main.py
\`\`\`

Test camera feed only:
\`\`\`bash
python test_camera.py
\`\`\`

Test FER (facial emotion recognition):
\`\`\`bash
python test_fer.py
\`\`\`

---

## 🔮 Currently Working
- Integrating Logitech webcam support for improved motion tracking  
- Building a Chrome extension for real-time browser feedback  

---

## 🛠️ Tech Stack
- **Python 3.11+**
- **OpenCV** (video processing, face detection)
- **NumPy / SciPy** (signal processing)
- **Machine Learning** (stress classification)
- **Deep Learning** (FER models)

---

## 📜 License
MIT License – feel free to use and modify with attribution.

---

## 👤 Author
**Ahanab Hafiz Anab**  
📧 [anab028](https://github.com/anab028)  
M.S. in Computer Science – Georgia State University  
