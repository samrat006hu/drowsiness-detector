import cv2
import numpy as np
import pygame
import csv
import os
from datetime import datetime

pygame.mixer.init()

def make_beep():
    t = np.linspace(0, 0.3, int(22050 * 0.3), False)
    wave = (4096 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    stereo = np.column_stack([wave, wave])
    pygame.sndarray.make_sound(stereo).play()

def log_event(timestamp, duration_seconds, max_frames):
    log_file = "drowsiness_log.csv"
    file_exists = os.path.exists(log_file)
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Duration (s)", "Max Closed Frames"])
        writer.writerow([timestamp, f"{duration_seconds:.1f}", max_frames])
    print(f"[LOG] Drowsiness event at {timestamp} — {duration_seconds:.1f}s")

# Cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

CLOSED_FRAMES_LIMIT = 15
NO_FACE_LIMIT       = 30
closed_frames  = 0
no_face_frames = 0
alert_on       = False
beep_cooldown  = 0

# Logging variables
event_start_time = None
event_logged     = False

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("Press Q to quit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(120, 120)
    )

    eyes_detected = False

    if len(faces) == 0:
        no_face_frames += 1
        if no_face_frames > NO_FACE_LIMIT:
            closed_frames = 0
            alert_on = False
            event_start_time = None
            event_logged = False
    else:
        no_face_frames = 0
        faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        fx, fy, fw, fh = faces[0]

        roi_gray  = gray[fy:fy+int(fh*0.55), fx:fx+fw]
        roi_color = frame[fy:fy+int(fh*0.55), fx:fx+fw]

        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 255, 0), 2)

        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=8, minSize=(25, 25)
        )
        valid_eyes = [e for e in eyes if e[1] < int(fh * 0.4)]

        if len(valid_eyes) >= 2:
            eyes_detected = True
            for (ex, ey, ew, eh) in valid_eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

        if not eyes_detected:
            closed_frames += 1
            # Start timing the event
            if event_start_time is None:
                event_start_time = datetime.now()
                event_logged = False
        else:
            # Eyes opened again — log if an event was active
            if event_start_time is not None and not event_logged and alert_on:
                duration = (datetime.now() - event_start_time).total_seconds()
                log_event(event_start_time.strftime("%Y-%m-%d %H:%M:%S"), duration, closed_frames)
                event_logged = True
            closed_frames = max(0, closed_frames - 2)
            if closed_frames == 0:
                alert_on = False
                event_start_time = None
                event_logged = False

        if closed_frames >= CLOSED_FRAMES_LIMIT:
            alert_on = True

    # Alert overlay
    if alert_on:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        cv2.putText(frame, "DROWSINESS ALERT!", (w//2 - 200, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        if beep_cooldown == 0:
            make_beep()
            beep_cooldown = 30

    if beep_cooldown > 0:
        beep_cooldown -= 1

    # Status display
    status = "Eyes OPEN" if eyes_detected else "Eyes CLOSED"
    color  = (0, 255, 0) if eyes_detected else (0, 0, 255)
    cv2.putText(frame, status, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Closed frames: {closed_frames}/{CLOSED_FRAMES_LIMIT}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Show last log time on screen
    if os.path.exists("drowsiness_log.csv"):
        with open("drowsiness_log.csv") as f:
            lines = f.readlines()
        if len(lines) > 1:
            last = lines[-1].split(",")[0]
            cv2.putText(frame, f"Last alert: {last}", (30, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Progress bar
    bar_pct = min(closed_frames / CLOSED_FRAMES_LIMIT, 1.0)
    cv2.rectangle(frame, (30, 100), (30 + int(300 * bar_pct), 120), (0, 0, 255), -1)
    cv2.rectangle(frame, (30, 100), (330, 120), (255, 255, 255), 1)

    cv2.imshow("Drowsiness Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()