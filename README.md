# Drowsiness Detector 😴

A real-time driver drowsiness detection system using a webcam, OpenCV, and Python. Built as a TinyML portfolio project.

## What it does

- Detects your face and eyes in real time using your laptop webcam
- Triggers a **red alert overlay + beep sound** if your eyes stay closed for too long
- Logs every drowsiness event with **timestamp and duration** to a CSV file
- Shows a live progress bar indicating how close you are to triggering an alert

## Demo

> Run the script, sit in front of your webcam, and close your eyes for ~1 second to trigger the alert.

## Tech Stack

- Python 3.11+
- OpenCV — face and eye detection using Haar Cascade classifiers
- Pygame — beep alert sound
- NumPy — signal generation and math
- CSV — event logging

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/YOUR_USERNAME/drowsiness-detector.git
   cd drowsiness-detector
   ```

2. Install dependencies:
   ```
   pip install opencv-python pygame numpy
   ```

3. Run the detector:
   ```
   py detector.py
   ```

## How it works

1. Webcam captures frames in real time
2. Histogram equalisation improves contrast for better detection
3. Haar Cascade detects the largest face in the frame
4. A second Haar Cascade checks for eyes in the upper 55% of the face region
5. If no eyes are detected for 15+ consecutive frames, a drowsiness alert triggers
6. The event is logged to `drowsiness_log.csv` with timestamp and duration

## Output Files

| File | Description |
|------|-------------|
| `detector.py` | Main detection script |
| `drowsiness_log.csv` | Auto-generated log of all drowsiness events |

## Controls

- Press **Q** to quit the detector window

## Project Structure

```
drowsiness-detector/
├── detector.py
├── drowsiness_log.csv
└── README.md
```

## Author

Built by Samrat — BTech Biotechnology, D.Y. Patil School of Biotechnology & Bioinformatics
