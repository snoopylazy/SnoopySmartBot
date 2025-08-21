import sys
import math
import random
import numpy as np
import os
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QTextEdit,
    QVBoxLayout,
    QPushButton,
    QHBoxLayout,
    QLabel,
)
from PyQt6.QtCore import QTimer, QThread, pyqtSignal, Qt, QTime
from PyQt6.QtGui import QPainter, QColor, QPen
import speech_recognition as sr
import pyttsx3
import openai
import pyaudio

# ===== CONFIG =====
openai.api_key = ""
engine = pyttsx3.init()
engine.setProperty("rate", 160)


# ===== Wake Word Thread =====
class WakeWordThread(QThread):
    wake_signal = pyqtSignal(str)

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            while True:
                try:
                    audio = r.listen(source, timeout=2, phrase_time_limit=3)
                    text = r.recognize_google(audio).lower()
                    self.wake_signal.emit(text)
                except:
                    continue


# ===== GPT Thread =====
class GPTThread(QThread):
    result_signal = pyqtSignal(str)

    def __init__(self, question):
        super().__init__()
        self.question = question

    def run(self):
        try:
            response = (
                openai.ChatCompletion.create(
                    model="gpt-4", messages=[{"role": "user", "content": self.question}]
                )
                .choices[0]
                .message.content
            )
            self.result_signal.emit(response)
        except:
            self.result_signal.emit("Sorry, I couldn't get a response.")


# ===== Waveform Thread =====
class WaveformThread(QThread):
    waveform_signal = pyqtSignal(list)

    def __init__(self, pyaudio_stream, chunk=1024):
        super().__init__()
        self.stream = pyaudio_stream
        self.chunk = chunk
        self.running = True

    def run(self):
        while self.running:
            try:
                data = self.stream.read(self.chunk, exception_on_overflow=False)
                data_int = np.frombuffer(data, dtype=np.int16)
                rms = np.sqrt(np.mean(data_int**2))
                val = min(int(rms / 500), 50)
                waveform = [val + random.randint(-1, 1) for _ in range(40)]
                self.waveform_signal.emit(waveform)
            except:
                continue

    def stop(self):
        self.running = False


# ===== Sidebar HUD =====
class SidebarSnoopyHUD(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Snoopy Sidebar HUD")
        self.setGeometry(50, 50, 350, 500)
        self.setStyleSheet("background: rgba(0,0,0,150); color: #00FFFF;")

        # Layouts
        self.main_layout = QVBoxLayout()
        self.setLayout(self.main_layout)

        # Clock
        self.clock_label = QLabel()
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock_label.setStyleSheet("font-size: 24px;")
        self.main_layout.addWidget(self.clock_label)

        # Chat preview
        self.chat_preview = QTextEdit()
        self.chat_preview.setReadOnly(True)
        self.chat_preview.setFixedHeight(150)
        self.chat_preview.setStyleSheet("background: rgba(0,0,0,80); font-size:14px;")
        self.main_layout.addWidget(self.chat_preview)

        # Shortcut buttons
        self.button_layout = QHBoxLayout()
        self.btn_notepad = QPushButton("Notepad")
        self.btn_calc = QPushButton("Calculator")
        self.btn_youtube = QPushButton("YouTube")
        self.btn_music = QPushButton("Music")
        for btn in [self.btn_notepad, self.btn_calc, self.btn_youtube, self.btn_music]:
            btn.setStyleSheet(
                "background-color: #00FFFF; color:black; font-weight:bold;"
            )
            self.button_layout.addWidget(btn)
        self.main_layout.addLayout(self.button_layout)

        # Signals
        self.btn_notepad.clicked.connect(lambda: os.system("start notepad"))
        self.btn_calc.clicked.connect(lambda: os.system("start calc"))
        self.btn_youtube.clicked.connect(
            lambda: os.system("start https://www.youtube.com")
        )
        self.btn_music.clicked.connect(lambda: os.system("start wmplayer"))

        # Animation variables
        self.glow_radius = 60
        self.waveform = [0] * 40
        self.rotation_angle = 0
        self.pulse = 0
        self.particles = [
            [
                random.randint(0, self.width()),
                random.randint(0, self.height()),
                random.random() * 2,
            ]
            for _ in range(40)
        ]

        # PyAudio with AirPods detection
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 44100
        self.p = pyaudio.PyAudio()

        # Detect AirPods mic automatically
        self.airpods_index = None
        for i in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(i)
            if "AirPods" in info["name"] and info["maxInputChannels"] > 0:
                self.airpods_index = i
                print("Using AirPods mic:", info["name"])
                break
        if self.airpods_index is None:
            print("AirPods not found. Using default microphone.")

        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            input_device_index=self.airpods_index,
            frames_per_buffer=self.CHUNK,
        )

        # Start waveform thread
        self.waveform_thread = WaveformThread(self.stream, self.CHUNK)
        self.waveform_thread.waveform_signal.connect(self.update_waveform)
        self.waveform_thread.start()

        # Timer for animation & clock
        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(30)
        self.clock_timer = QTimer()
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        self.update_clock()

        # Wake word
        self.wake_thread = WakeWordThread()
        self.wake_thread.wake_signal.connect(self.handle_wake_word)
        self.wake_thread.start()

    def update_clock(self):
        self.clock_label.setText(QTime.currentTime().toString("HH:mm:ss"))

    def update_waveform(self, waveform):
        self.waveform = waveform
        self.update()

    # ===== Paint HUD visuals =====
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() // 2, self.height() // 2 + 50

        # Neon rings reacting to volume
        vol_factor = sum(self.waveform) / (40 * 50)  # normalized 0-1
        for i in range(4):
            color = QColor(
                0,
                int(200 - 30 * i + vol_factor * 55),
                255,
                150 + int(vol_factor * 100),
            )
            radius = (
                self.glow_radius
                + i * 20
                + int(math.sin(self.rotation_angle / (15 + i)) * 6)
                + int(vol_factor * 10)
            )
            painter.setPen(QPen(color, 2))
            painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)

        # Voice waveform
        for i, val in enumerate(self.waveform):
            painter.setPen(QPen(QColor(0, 255, 255, 200), 2))
            painter.drawLine(
                50 + i * 5, self.height() - 50, 50 + i * 5, self.height() - 50 - val
            )

        # Particles
        for p in self.particles:
            size = max(1, int(p[2] * 2 + vol_factor * 8))
            color = QColor(
                0,
                int(200 + vol_factor * 55),
                255,
                150 + int(vol_factor * 100),
            )
            painter.setPen(QPen(color, size))
            painter.drawPoint(int(p[0]), int(p[1]))

            speed = p[2] * 2 + vol_factor * 5
            angle = self.rotation_angle / 50 + p[2]
            p[0] += speed * math.cos(angle)
            p[1] += speed * math.sin(angle)

            # Wrap around screen
            if p[0] > self.width():
                p[0] = 0
            if p[1] > self.height():
                p[1] = 0
            if p[0] < 0:
                p[0] = self.width()
            if p[1] < 0:
                p[1] = self.height()

        self.rotation_angle += 2

    # ===== Wake word =====
    def handle_wake_word(self, text):
        if "hey snoopy" in text or "snoopy" in text:
            self.chat_preview.append("<span style='color:#00FFFF'>Listening...</span>")
            QTimer.singleShot(100, self.listen_for_question)

    def listen_for_question(self):
        r = sr.Recognizer()
        mic = (
            sr.Microphone(device_index=self.airpods_index)
            if self.airpods_index is not None
            else sr.Microphone()
        )
        try:
            with mic as source:
                audio = r.listen(source, timeout=6)
                question = r.recognize_google(audio)
                self.chat_preview.append(
                    f"<span style='color:#00FF00'>You: {question}</span>"
                )
                self.handle_voice_command(question)
                self.gpt_thread = GPTThread(question)
                self.gpt_thread.result_signal.connect(self.handle_gpt_response)
                self.gpt_thread.start()
        except:
            self.chat_preview.append(
                "<span style='color:red'>I didn't catch that.</span>"
            )

    def handle_gpt_response(self, response):
        self.chat_preview.append(
            f"<span style='color:#00FFFF'>Snoopy: {response}</span>"
        )
        engine.say(response)
        engine.runAndWait()

    def handle_voice_command(self, command):
        cmd = command.lower()
        if "open notepad" in cmd:
            os.system("start notepad")
        elif "calculator" in cmd:
            os.system("start calc")
        elif "play music" in cmd:
            os.system("start wmplayer")
        elif "open youtube" in cmd:
            os.system("start https://www.youtube.com")
        elif "shutdown" in cmd:
            os.system("shutdown /s /t 10")


# ===== RUN APP =====
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SidebarSnoopyHUD()
    window.show()
    sys.exit(app.exec())
