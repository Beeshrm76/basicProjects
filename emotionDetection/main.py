import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import sys
import numpy as np
import pygame
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from keras.models import load_model
from collections import deque

def resource_path(relative_path):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)

BASE_DIR = resource_path("")

pygame.mixer.init()

model = load_model(
    os.path.join(BASE_DIR, "fer2013_mini_XCEPTION.102-0.66.hdf5"),
    compile=False
)

face_cascade = cv2.CascadeClassifier(
    os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
)

cap = cv2.VideoCapture(0)

emotion_labels = {
    0: "angry",
    1: "disgust",
    2: "scared",
    3: "happy",
    4: "sad",
    5: "surprised",
    6: "neutral"
}

# Emoji + accent color per emotion, used to theme the UI live
emotion_style = {
    "angry":     {"emoji": "😠", "color": "#e74c3c"},
    "disgust":   {"emoji": "🤢", "color": "#7d8f45"},
    "scared":    {"emoji": "😨", "color": "#8e44ad"},
    "happy":     {"emoji": "😄", "color": "#f1c40f"},
    "sad":       {"emoji": "😢", "color": "#3498db"},
    "surprised": {"emoji": "😲", "color": "#e67e22"},
    "neutral":   {"emoji": "😐", "color": "#95a5a6"},
}

music_map = {
    "angry": os.path.join(BASE_DIR, "music/angry.mp3"),
    "happy": os.path.join(BASE_DIR, "music/happy.mp3"),
    "sad": os.path.join(BASE_DIR, "music/sad.mp3"),
    "scared": os.path.join(BASE_DIR, "music/scared.mp3"),
    "surprised": os.path.join(BASE_DIR, "music/surprised.mp3"),
    "neutral": os.path.join(BASE_DIR, "music/neutral.mp3"),
    "disgust": os.path.join(BASE_DIR, "music/disgust.mp3")
}

paused = False
current_emotion = None
music_locked = False
user_started = False

emotion_buffer = deque(maxlen=10)

# ---------- Colors ----------
BG_DARK = "#1e1e2e"
BG_PANEL = "#282838"
FG_TEXT = "#f2f2f2"
FG_MUTED = "#9a9ab0"
ACCENT = "#6c5ce7"
ACCENT_HOVER = "#5849c2"


def play_music(emotion):
    global current_emotion, music_locked
    if not user_started:
        return
    if music_locked:
        return
    if emotion in music_map:
        file = music_map[emotion]
        if os.path.exists(file):
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.load(file)
                pygame.mixer.music.play(-1)
                current_emotion = emotion
                music_locked = True
                set_status(f"Now Playing: {emotion.capitalize()}",
                           "Press Pause to pause, or Stop to end")
            except Exception as e:
                set_status(f"Error: {e}", "")


def pause_music():
    global paused
    pygame.mixer.music.pause()
    paused = True
    set_status("Paused", "Press Resume to continue, or Try Again for a new mood")


def resume_music():
    global paused
    pygame.mixer.music.unpause()
    paused = False
    set_status("Resumed", "")


def stop_music():
    pygame.mixer.music.stop()
    set_status("Stopped", "Press Play or Try Again to continue")


def try_again():
    global music_locked, current_emotion, user_started
    pygame.mixer.music.stop()
    music_locked = False
    current_emotion = None
    user_started = True
    emotion_buffer.clear()
    set_status("Listening for a new mood...", "")
    update_emotion_panel(None, 0.0)


def start_music():
    global user_started, music_locked
    user_started = True
    music_locked = False
    set_status("Detection activated", "Show your face to the camera")


def set_status(text, hint=""):
    status_label.config(text=text)
    hint_label.config(text=hint)


def update_emotion_panel(emotion, confidence):
    if emotion is None:
        emoji_label.config(text="🙂")
        emotion_name_label.config(text="Waiting for face...", fg=FG_MUTED)
        confidence_bar["value"] = 0
        confidence_pct.config(text="")
        return
    style = emotion_style.get(emotion, {"emoji": "🙂", "color": ACCENT})
    emoji_label.config(text=style["emoji"])
    emotion_name_label.config(text=emotion.capitalize(), fg=style["color"])
    confidence_bar["value"] = confidence * 100
    confidence_pct.config(text=f"{confidence * 100:.0f}%")


def show_face_not_detected():
    emoji_label.config(text="🚫")
    emotion_name_label.config(text="Face not detected", fg=FG_MUTED)
    confidence_bar["value"] = 0
    confidence_pct.config(text="")


def detect_emotion():
    ret, frame = cap.read()
    if not ret:
        return

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)

    detected_emotion = None
    detected_conf = 0.0

    for (x, y, w, h) in faces:
        roi = gray_frame[y:y + h, x:x + w]
        roi = cv2.resize(roi, (64, 64))
        roi = roi / 255.0
        roi = np.reshape(roi, (1, 64, 64, 1))
        prediction = model.predict(roi, verbose=0)
        pred_index = np.argmax(prediction)
        confidence = float(prediction[0][pred_index])
        raw_emotion = emotion_labels[pred_index]
        emotion_buffer.append(raw_emotion)
        emotion = max(set(emotion_buffer), key=emotion_buffer.count)

        detected_emotion = emotion
        detected_conf = confidence

        if not music_locked:
            play_music(emotion)

        color = emotion_style.get(emotion, {}).get("color", "#00ff00")
        bgr = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0))
        cv2.rectangle(frame, (x, y), (x + w, y + h), bgr, 2)
        cv2.putText(frame, f"{emotion} {confidence:.0%}",
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, bgr, 2)

    if len(faces) == 0:
        show_face_not_detected()
        cv2.putText(frame, "No face detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if user_started and not music_locked:
            set_status("Face not detected", "Make sure your face is visible to the camera")
    else:
        update_emotion_panel(detected_emotion, detected_conf)

    # Render frame into the Tkinter video panel instead of a separate cv2 window
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (480, 360))
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)


def update_loop():
    detect_emotion()
    root.after(15, update_loop)


def on_close():
    cap.release()
    pygame.mixer.quit()
    root.destroy()


# ---------------- UI ----------------
root = tk.Tk()
root.title("Mood-Based Music Player")
root.geometry("760x520")
root.configure(bg=BG_DARK)
root.resizable(False, False)

style = ttk.Style()
style.theme_use("clam")
style.configure("TProgressbar", troughcolor=BG_PANEL, background=ACCENT,
                thickness=14, borderwidth=0)

# --- Header ---
header = tk.Frame(root, bg=BG_DARK)
header.pack(fill="x", pady=(18, 8), padx=20)

tk.Label(header, text="🎵 Mood-Based Music Player", font=("Segoe UI", 18, "bold"),
          bg=BG_DARK, fg=FG_TEXT).pack(side="left")

status_col = tk.Frame(header, bg=BG_DARK)
status_col.pack(side="right")

status_label = tk.Label(status_col, text="Press Play to begin", font=("Segoe UI", 10, "bold"),
                         bg=BG_DARK, fg=FG_TEXT, anchor="e", justify="right")
status_label.pack(anchor="e")

hint_label = tk.Label(status_col, text="", font=("Segoe UI", 9),
                       bg=BG_DARK, fg=FG_MUTED, anchor="e", justify="right")
hint_label.pack(anchor="e")

# --- Main content: video (left) + emotion panel (right) ---
content = tk.Frame(root, bg=BG_DARK)
content.pack(fill="both", expand=True, padx=20, pady=10)

# Video panel
video_frame = tk.Frame(content, bg=BG_PANEL, bd=0)
video_frame.pack(side="left", padx=(0, 16))

video_label = tk.Label(video_frame, bg="#000000", width=480, height=360)
video_label.pack(padx=6, pady=6)

# Emotion / info panel
info_panel = tk.Frame(content, bg=BG_PANEL, width=220, height=372)
info_panel.pack(side="left", fill="y")
info_panel.pack_propagate(False)

tk.Label(info_panel, text="DETECTED MOOD", font=("Segoe UI", 9, "bold"),
          bg=BG_PANEL, fg=FG_MUTED).pack(pady=(20, 0))

emoji_label = tk.Label(info_panel, text="🙂", font=("Segoe UI Emoji", 48), bg=BG_PANEL)
emoji_label.pack(pady=(10, 0))

emotion_name_label = tk.Label(info_panel, text="Waiting for face...",
                               font=("Segoe UI", 14, "bold"), bg=BG_PANEL, fg=FG_MUTED)
emotion_name_label.pack(pady=(4, 16))

confidence_bar = ttk.Progressbar(info_panel, style="TProgressbar",
                                  orient="horizontal", length=170, mode="determinate")
confidence_bar.pack()

confidence_pct = tk.Label(info_panel, text="", font=("Segoe UI", 9),
                           bg=BG_PANEL, fg=FG_MUTED)
confidence_pct.pack(pady=(4, 0))

# --- Controls ---
controls = tk.Frame(root, bg=BG_DARK)
controls.pack(fill="x", pady=(6, 20), padx=20)


def make_button(parent, text, command, primary=False):
    bg = ACCENT if primary else BG_PANEL
    fg = "#ffffff" if primary else FG_TEXT
    btn = tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                     activebackground=ACCENT_HOVER if primary else "#33334a",
                     activeforeground="#ffffff", relief="flat",
                     font=("Segoe UI", 10, "bold"), padx=18, pady=10,
                     bd=0, cursor="hand2")
    return btn


btn_play = make_button(controls, "▶  Play", start_music, primary=True)
btn_pause = make_button(controls, "⏸  Pause", pause_music)
btn_resume = make_button(controls, "⏵  Resume", resume_music)
btn_stop = make_button(controls, "⏹  Stop", stop_music)
btn_retry = make_button(controls, "🔄  Try Again", try_again)

for b in (btn_play, btn_pause, btn_resume, btn_stop, btn_retry):
    b.pack(side="left", padx=6, expand=True, fill="x")

root.protocol("WM_DELETE_WINDOW", on_close)

try:
    update_loop()
    root.mainloop()
finally:
    if cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()