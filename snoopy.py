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
    QToolButton,
    QMessageBox,
    QInputDialog,
)
from PyQt6.QtCore import (
    QTimer,
    QThread,
    pyqtSignal,
    Qt,
    QTime,
    QSize,
    QPropertyAnimation,
)
from PyQt6.QtGui import QPainter, QColor, QPen
import speech_recognition as sr
import pyttsx3

# Try to import optional dependencies
try:
    import openai

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("OpenAI not available - using fallback responses")

try:
    import pyaudio

    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False
    print("PyAudio not available - using simulated waveform")

# ===== CONFIG =====
# OpenAI API key will be requested from user
OPENAI_API_KEY = None
engine = None


def initialize_tts():
    """Initialize text-to-speech engine safely"""
    global engine
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        voices = engine.getProperty("voices")
        if voices:
            engine.setProperty("voice", voices[0].id)
        return True
    except Exception as e:
        print(f"TTS initialization failed: {e}")
        return False


def get_fallback_response(question):
    """Provide fallback responses when OpenAI is not available"""
    question_lower = question.lower()

    fallback_responses = {
        "hello": "Hello! I'm Snoopy, your AI assistant. How can I help you today?",
        "hi": "Hi there! What would you like to know?",
        "time": f"The current time is {QTime.currentTime().toString('HH:mm:ss')}",
        "weather": "I don't have access to weather data right now, but you can check your local weather app!",
        "joke": "Why don't scientists trust atoms? Because they make up everything!",
        "name": "I'm Snoopy, your friendly AI assistant!",
        "help": "I can answer questions, tell jokes, and chat with you. Try asking me about the time, for a joke, or just say hello!",
    }

    for key, response in fallback_responses.items():
        if key in question_lower:
            return response

    return f"I heard you say: '{question}'. I don't have OpenAI connected right now, but I'm listening! Try asking about time, weather, or say hello!"


# ===== Wake Word Thread =====
class WakeWordThread(QThread):
    wake_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def run(self):
        try:
            r = sr.Recognizer()
            # r.energy_threshold = 300
            r.energy_threshold = 200
            r.pause_threshold = 0.8

            with sr.Microphone() as source:
                print("Adjusting for ambient noise...")
                r.adjust_for_ambient_noise(source, duration=1)
                print("Wake word detection started...")

                while True:
                    try:
                        audio = r.listen(source, timeout=2, phrase_time_limit=3)
                        text = r.recognize_google(audio).lower()
                        self.wake_signal.emit(text)
                    except sr.WaitTimeoutError:
                        continue
                    except sr.UnknownValueError:
                        continue
                    except sr.RequestError as e:
                        self.error_signal.emit(f"Speech recognition error: {e}")
                        continue
                    except Exception as e:
                        self.error_signal.emit(f"Wake word detection error: {e}")
                        continue
        except Exception as e:
            self.error_signal.emit(f"Failed to initialize wake word detection: {e}")


# ===== GPT Thread =====
class GPTThread(QThread):
    result_signal = pyqtSignal(str)
    start_signal = pyqtSignal()
    finish_signal = pyqtSignal()

    def __init__(self, question):
        super().__init__()
        self.question = question

    def run(self):
        self.start_signal.emit()
        try:
            if HAS_OPENAI and OPENAI_API_KEY:
                # Use new OpenAI client format
                client = openai.OpenAI(api_key=OPENAI_API_KEY)
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",  # Using more affordable model
                    messages=[
                        {
                            "role": "system",
                            "content": "You are Snoopy, a helpful and friendly AI assistant. Keep responses concise and helpful.",
                        },
                        {"role": "user", "content": self.question},
                    ],
                    max_tokens=150,
                    temperature=0.7,
                )
                result = response.choices[0].message.content
                self.result_signal.emit(result)
            else:
                # Use fallback response
                result = get_fallback_response(self.question)
                self.result_signal.emit(result)

        except Exception as e:
            fallback = f"I couldn't process that request, but I heard: '{self.question}'. {get_fallback_response(self.question)}"
            self.result_signal.emit(fallback)

        self.finish_signal.emit()


# ===== Waveform Thread =====
class WaveformThread(QThread):
    waveform_signal = pyqtSignal(list)
    amplitude_signal = pyqtSignal(float)

    def __init__(self, pyaudio_stream=None, chunk=1024):
        super().__init__()
        self.stream = pyaudio_stream
        self.chunk = chunk
        self.running = True
        self.simulate = pyaudio_stream is None

    def run(self):
        while self.running:
            try:
                if self.simulate:
                    # Simulate waveform when no audio input
                    waveform = [random.randint(5, 25) for _ in range(40)]
                    amp = random.uniform(0.1, 0.3)
                else:
                    data = self.stream.read(self.chunk, exception_on_overflow=False)
                    data_int = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    rms = np.sqrt(np.mean(data_int**2)) if len(data_int) > 0 else 0
                    val = min(int(rms / 500), 50)
                    waveform = [val + random.randint(-1, 1) for _ in range(40)]

                    # Calculate amplitude safely
                    try:
                        import audioop

                        amp = audioop.rms(data, 2) / 32768
                    except:
                        amp = rms / 32768

                self.waveform_signal.emit(waveform)
                self.amplitude_signal.emit(amp)
                self.msleep(30)  # ~33 FPS

            except Exception as e:
                print(f"Waveform error: {e}")
                continue

    def stop(self):
        self.running = False


# ===== Main Application =====
class SidebarSnoopyHUD(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Snoopy AI Assistant")
        self.setGeometry(100, 100, 400, 600)
        self.setStyleSheet(
            """
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(0,20,40,180), stop:1 rgba(0,40,80,180));
                color: #00FFFF;
                border-radius: 15px;
            }
        """
        )
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.setup_ui()
        self.setup_audio()
        self.setup_timers()
        self.setup_ai()

        # Show startup message
        self.show_startup_message()

    def setup_ui(self):
        """Setup the user interface"""
        # Title bar
        self.btn_close = QToolButton(self)
        self.btn_close.setText("✕")
        self.btn_min = QToolButton(self)
        self.btn_min.setText("—")
        self.btn_settings = QToolButton(self)
        self.btn_settings.setText("⚙")

        for btn in [self.btn_close, self.btn_min, self.btn_settings]:
            btn.setStyleSheet(
                """
                QToolButton {
                    background: rgba(0,255,255,100);
                    border: none;
                    border-radius: 12px;
                    font-weight: bold;
                    color: white;
                }
                QToolButton:hover {
                    background: rgba(0,255,255,200);
                }
            """
            )
            btn.setFixedSize(QSize(25, 25))

        self.btn_close.clicked.connect(self.fade_out)
        self.btn_min.clicked.connect(self.showMinimized)
        self.btn_settings.clicked.connect(self.show_settings)

        # Main layout
        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(15, 40, 15, 15)
        self.setLayout(self.main_layout)

        # Status indicator
        self.status_label = QLabel("🎤 Initializing...")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.main_layout.addWidget(self.status_label)

        # Clock
        self.clock_label = QLabel()
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock_label.setStyleSheet("font-size: 28px; font-weight: bold;")
        self.main_layout.addWidget(self.clock_label)

        # Chat preview
        self.chat_preview = QTextEdit()
        self.chat_preview.setReadOnly(True)
        self.chat_preview.setFixedHeight(200)
        self.chat_preview.setStyleSheet(
            """
            QTextEdit {
                background: rgba(0,0,0,120);
                border: 2px solid rgba(0,255,255,100);
                border-radius: 10px;
                padding: 10px;
                font-size: 14px;
            }
        """
        )
        self.main_layout.addWidget(self.chat_preview)

        # Control buttons
        self.button_layout = QHBoxLayout()
        self.btn_listen = QPushButton("🎤 Listen")
        self.btn_test = QPushButton("🧪 Test")

        for btn in [self.btn_listen, self.btn_test]:
            btn.setStyleSheet(
                """
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 rgba(0,255,255,200), stop:1 rgba(0,200,255,200));
                    color: black;
                    font-weight: bold;
                    border-radius: 8px;
                    padding: 8px;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 rgba(0,255,255,255), stop:1 rgba(0,200,255,255));
                }
                QPushButton:pressed {
                    background: rgba(0,180,180,200);
                }
            """
            )
            self.button_layout.addWidget(btn)

        self.main_layout.addLayout(self.button_layout)

        # Connect buttons
        self.btn_listen.clicked.connect(self.manual_listen)
        self.btn_test.clicked.connect(self.test_system)

        # Position title buttons
        self.btn_close.move(self.width() - 35, 10)
        self.btn_min.move(self.width() - 65, 10)
        self.btn_settings.move(self.width() - 95, 10)

        # Animation variables
        self.glow_radius = 80
        self.waveform = [10] * 40
        self.rotation_angle = 0
        self.particles = self.generate_particles()
        self.gpt_speaking = False
        self.gpt_amplitude = 0.0

    def generate_particles(self):
        """Generate particle system"""
        return [
            {
                "x": random.uniform(0, self.width()),
                "y": random.uniform(0, self.height()),
                "z": random.uniform(0.1, 3),
                "speed": random.uniform(0.5, 2),
            }
            for _ in range(30)
        ]

    def setup_audio(self):
        """Setup audio system"""
        self.stream = None
        if HAS_PYAUDIO:
            try:
                self.p = pyaudio.PyAudio()

                # Try to find the best microphone
                best_device = None
                for i in range(self.p.get_device_count()):
                    info = self.p.get_device_info_by_index(i)
                    if info["maxInputChannels"] > 0:
                        if "AirPods" in info["name"] or "Headset" in info["name"]:
                            best_device = i
                            print(f"Found preferred microphone: {info['name']}")
                            break
                        elif best_device is None:
                            best_device = i

                if best_device is not None:
                    self.stream = self.p.open(
                        format=pyaudio.paInt16,
                        channels=1,
                        rate=44100,
                        input=True,
                        input_device_index=best_device,
                        frames_per_buffer=1024,
                    )
                    print(
                        f"Using microphone: {self.p.get_device_info_by_index(best_device)['name']}"
                    )

            except Exception as e:
                print(f"Audio setup failed: {e}")
                self.stream = None

        # Start waveform thread (works with or without audio)
        self.waveform_thread = WaveformThread(self.stream, 1024)
        self.waveform_thread.waveform_signal.connect(self.update_waveform)
        self.waveform_thread.amplitude_signal.connect(self.update_amplitude)
        self.waveform_thread.start()

    def setup_timers(self):
        """Setup update timers"""
        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(50)  # 20 FPS for smooth animation

        self.clock_timer = QTimer()
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        self.update_clock()

    def setup_ai(self):
        """Setup AI components"""
        # Initialize TTS
        if initialize_tts():
            print("Text-to-speech initialized successfully")
        else:
            print("Text-to-speech initialization failed")

        # Start wake word detection
        self.wake_thread = WakeWordThread()
        self.wake_thread.wake_signal.connect(self.handle_wake_word)
        self.wake_thread.error_signal.connect(self.handle_error)
        self.wake_thread.start()

        # Fade in animation
        self.anim = QPropertyAnimation(self, b"windowOpacity")
        self.setWindowOpacity(0)
        self.fade_in()

    def show_startup_message(self):
        """Show welcome message"""
        welcome_msg = """
        <div style='color: #00FFFF; text-align: center;'>
        <h3>🐕 Welcome to Snoopy AI Assistant!</h3>
        <p><b>Wake word:</b> Say "Hey Snoopy" or "Snoopy"</p>
        <p><b>Manual mode:</b> Click the 🎤 Listen button</p>
        <p><b>Test:</b> Click 🧪 Test to verify the system</p>
        </div>
        """
        self.chat_preview.setHtml(welcome_msg)
        self.status_label.setText("🎤 Ready - Say 'Hey Snoopy'")

    def show_settings(self):
        """Show settings dialog"""
        if not HAS_OPENAI:
            QMessageBox.information(
                self,
                "Settings",
                "Install OpenAI library to configure API key:\npip install openai",
            )
            return

        global OPENAI_API_KEY
        api_key, ok = QInputDialog.getText(
            self,
            "OpenAI Settings",
            "Enter your OpenAI API Key:",
            text=OPENAI_API_KEY or "",
        )

        if ok and api_key.strip():
            OPENAI_API_KEY = api_key.strip()
            QMessageBox.information(self, "Settings", "API Key updated successfully!")

    def test_system(self):
        """Test system functionality"""
        self.chat_preview.append(
            "<div style='color: #00FF00;'>🧪 <b>System Test</b></div>"
        )

        # Test TTS
        if engine:
            self.chat_preview.append("✅ Text-to-Speech: OK")
            if engine:
                engine.say("System test successful!")
                engine.runAndWait()
        else:
            self.chat_preview.append("❌ Text-to-Speech: Failed")

        # Test Audio
        if self.stream:
            self.chat_preview.append("✅ Microphone: OK")
        else:
            self.chat_preview.append("⚠️ Microphone: Using simulation")

        # Test AI
        if HAS_OPENAI and OPENAI_API_KEY:
            self.chat_preview.append("✅ OpenAI: Configured")
        else:
            self.chat_preview.append("⚠️ OpenAI: Using fallback responses")

        self.chat_preview.append("<div style='color: #00FFFF;'>Test completed!</div>")

    def manual_listen(self):
        """Manual listening mode"""
        self.chat_preview.append(
            "<div style='color: #00FFFF;'>🎤 <b>Listening... Speak now!</b></div>"
        )
        self.status_label.setText("🎤 Listening...")
        QTimer.singleShot(100, self.listen_for_question)

    def fade_in(self, duration=800):
        """Fade in animation"""
        self.anim.stop()
        self.anim.setDuration(duration)
        self.anim.setStartValue(0)
        self.anim.setEndValue(0.95)
        self.anim.start()

    def fade_out(self, duration=500):
        """Fade out animation"""
        self.anim.stop()
        self.anim.setDuration(duration)
        self.anim.setStartValue(0.95)
        self.anim.setEndValue(0)
        self.anim.finished.connect(self.close)
        self.anim.start()

    def update_clock(self):
        """Update clock display"""
        current_time = QTime.currentTime().toString("HH:mm:ss")
        self.clock_label.setText(current_time)

    def update_waveform(self, waveform):
        """Update waveform data"""
        self.waveform = waveform

    def update_amplitude(self, amp):
        """Update audio amplitude"""
        self.gpt_amplitude = amp

    def paintEvent(self, event):
        """Paint visual effects"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx, cy = self.width() // 2, self.height() // 2
        vol_factor = sum(self.waveform) / (40 * 50)
        boost = 2.0 if self.gpt_speaking else 1.0
        vol_factor *= boost

        # Background glow
        for i in range(5):
            alpha = max(20, 60 - i * 10)
            color = QColor(0, int(150 + vol_factor * 100), 255, alpha)
            radius = self.glow_radius + i * 20 + int(vol_factor * 20)
            pen = QPen(color, max(1, 3 - i))
            painter.setPen(pen)
            painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)

        # Waveform visualization
        bar_width = max(2, self.width() // 50)
        for i, val in enumerate(self.waveform):
            x = 20 + i * (self.width() - 40) // len(self.waveform)
            dynamic_val = int(val * (1 + self.gpt_amplitude * 3))

            # Gradient effect
            for j in range(dynamic_val):
                alpha = 255 - (j * 3)
                color = QColor(0, 255, 255, max(50, alpha))
                painter.setPen(QPen(color, bar_width))
                painter.drawPoint(x, self.height() - 60 - j)

        # Particles
        for p in self.particles:
            scale = 1 / max(0.1, p["z"])
            x = int((p["x"] - cx) * scale + cx)
            y = int((p["y"] - cy) * scale + cy)

            if 0 <= x <= self.width() and 0 <= y <= self.height():
                size = max(1, int(p["speed"] * scale))
                alpha = int(150 * (1 / max(0.5, p["z"])) + vol_factor * 100)
                color = QColor(0, 200, 255, min(255, alpha))
                painter.setPen(QPen(color, size))
                painter.drawPoint(x, y)

            # Update particle position
            p["x"] += math.cos(self.rotation_angle / 50) * p["speed"]
            p["y"] += math.sin(self.rotation_angle / 50) * p["speed"]
            p["z"] += 0.01

            # Wrap particles
            if p["x"] < 0:
                p["x"] = self.width()
            if p["x"] > self.width():
                p["x"] = 0
            if p["y"] < 0:
                p["y"] = self.height()
            if p["y"] > self.height():
                p["y"] = 0
            if p["z"] > 3:
                p["z"] = 0.1

        self.rotation_angle += 2

    def mousePressEvent(self, event):
        """Handle mouse press for dragging"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_position = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )

    def mouseMoveEvent(self, event):
        """Handle mouse move for dragging"""
        if (
            hasattr(self, "drag_position")
            and event.buttons() == Qt.MouseButton.LeftButton
        ):
            self.move(event.globalPosition().toPoint() - self.drag_position)

    def handle_wake_word(self, text):
        """Handle wake word detection"""
        if "hey snoopy" in text or "snoopy" in text:
            self.status_label.setText("🎤 Wake word detected!")
            self.chat_preview.append(
                "<div style='color: #00FFFF;'>🎤 <b>Wake word detected! Listening...</b></div>"
            )
            QTimer.singleShot(200, self.listen_for_question)

    def handle_error(self, error):
        """Handle system errors"""
        print(f"Error: {error}")
        self.status_label.setText("❌ System Error")

    def listen_for_question(self):
        """Listen for user question"""
        r = sr.Recognizer()
        r.energy_threshold = 300

        try:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=8, phrase_time_limit=10)
                question = r.recognize_google(audio)

                self.chat_preview.append(
                    f"<div style='color: #00FF00;'><b>You:</b> {question}</div>"
                )
                self.status_label.setText("🤖 Processing...")

                # Start GPT processing
                self.gpt_thread = GPTThread(question)
                self.gpt_thread.result_signal.connect(self.handle_gpt_response)
                self.gpt_thread.start_signal.connect(self.start_gpt_pulse)
                self.gpt_thread.finish_signal.connect(self.stop_gpt_pulse)
                self.gpt_thread.start()

        except sr.WaitTimeoutError:
            self.chat_preview.append(
                "<div style='color: #FF6600;'>⏰ Listening timeout - try again!</div>"
            )
            self.status_label.setText("🎤 Ready - Say 'Hey Snoopy'")
        except sr.UnknownValueError:
            self.chat_preview.append(
                "<div style='color: #FF6600;'>❓ I didn't catch that - please repeat!</div>"
            )
            self.status_label.setText("🎤 Ready - Say 'Hey Snoopy'")
        except Exception as e:
            self.chat_preview.append(
                f"<div style='color: #FF0000;'>❌ Error: {str(e)}</div>"
            )
            self.status_label.setText("🎤 Ready - Say 'Hey Snoopy'")

    def handle_gpt_response(self, response):
        """Handle AI response"""
        self.chat_preview.append(
            f"<div style='color: #00FFFF;'><b>🤖 Snoopy:</b> {response}</div>"
        )
        self.status_label.setText("🗣️ Speaking...")

        # Speak response
        if engine:
            try:
                engine.say(response)
                engine.runAndWait()
            except Exception as e:
                print(f"TTS Error: {e}")

        self.status_label.setText("🎤 Ready - Say 'Hey Snoopy'")

    def start_gpt_pulse(self):
        """Start visual pulse during AI processing"""
        self.gpt_speaking = True

    def stop_gpt_pulse(self):
        """Stop visual pulse after AI processing"""
        self.gpt_speaking = False
        self.gpt_amplitude = 0.0

    def closeEvent(self, event):
        """Clean shutdown"""
        if hasattr(self, "waveform_thread"):
            self.waveform_thread.stop()
        if hasattr(self, "wake_thread"):
            self.wake_thread.terminate()
        if hasattr(self, "stream") and self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, "p"):
            self.p.terminate()
        event.accept()


# ===== MAIN =====
def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)

    # Check dependencies
    missing_deps = []
    if not HAS_OPENAI:
        missing_deps.append("openai")
    if not HAS_PYAUDIO:
        missing_deps.append("pyaudio")

    if missing_deps:
        print(f"Missing optional dependencies: {', '.join(missing_deps)}")
        print("Install with: pip install " + " ".join(missing_deps))
        print("The app will work with limited functionality.\n")

    try:
        window = SidebarSnoopyHUD()
        window.show()
        return app.exec()
    except Exception as e:
        print(f"Failed to start application: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
