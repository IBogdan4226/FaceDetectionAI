"""
AI Emotion Detection Application

A real-time face detection and emotion recognition application that uses your laptop's
camera to detect faces, identify emotions, and analyze facial attributes including age,
gender, and race.
"""
import cv2
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
from deepface import DeepFace
import threading
import queue


# ==================== CONFIGURATION ====================
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

DETECTOR_BACKEND = 'retinaface'
ANALYSIS_TIMEOUT = 0.5
ACTIONS = ['age', 'gender', 'race', 'emotion']

SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
MIN_SIZE = (30, 30)

FONT_PATH = "/System/Library/Fonts/Helvetica.ttc"
FONT_SIZE = 16
LINE_HEIGHT = 22
CONFIDENCE_THRESHOLD = 50


# ==================== CORE LOGIC ====================
class FaceAnalyzer:
    """Handles face detection and analysis"""

    def __init__(self):
        self.running = True
        self.emotion_result = None
        self.result_lock = threading.Lock()
        self.analysis_queue = queue.Queue(maxsize=1)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.analysis_thread = threading.Thread(target=self._analyze_loop, daemon=True)
        self.analysis_thread.start()

    def detect_faces(self, frame):
        """Detect faces using Haar Cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=SCALE_FACTOR, minNeighbors=MIN_NEIGHBORS, minSize=MIN_SIZE
        )
        return faces

    def get_largest_face(self, faces):
        """Return the largest face from detected faces"""
        if len(faces) == 0:
            return None
        return max(faces, key=lambda face: face[2] * face[3])

    def queue_frame_for_analysis(self, frame):
        """Add frame to analysis queue"""
        if self.analysis_queue.empty():
            try:
                self.analysis_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

    def get_result(self):
        """Get the latest analysis result"""
        with self.result_lock:
            return self.emotion_result

    def _analyze_loop(self):
        """Background thread for face analysis"""
        while self.running:
            try:
                frame_data = self.analysis_queue.get(timeout=ANALYSIS_TIMEOUT)
                try:
                    result = DeepFace.analyze(
                        frame_data, actions=ACTIONS, enforce_detection=False,
                        detector_backend=DETECTOR_BACKEND, silent=True
                    )
                    with self.result_lock:
                        self.emotion_result = result
                except Exception:
                    with self.result_lock:
                        self.emotion_result = None
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Analysis error: {e}")

    def stop(self):
        """Stop the analysis thread"""
        self.running = False


class FaceDrawer:
    """Handles drawing bounding boxes and labels"""

    def __init__(self):
        try:
            self.font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
        except:
            self.font = ImageFont.load_default()

    def draw_face_info(self, img_pil, x, y, w, h, analysis_result):
        """Draw bounding box and attribute labels"""
        draw = ImageDraw.Draw(img_pil)
        draw.rectangle([x, y, x + w, y + h], outline='green', width=3)

        if not analysis_result:
            return

        try:
            attributes = analysis_result[0] if isinstance(analysis_result, list) else analysis_result

            age = attributes.get('age', 'N/A')
            gender = attributes.get('dominant_gender', attributes.get('gender', 'N/A'))
            race = self._format_attribute(attributes.get('race', {}), attributes.get('dominant_race', 'N/A'))
            emotion = self._format_attribute(attributes.get('emotion', {}), attributes.get('dominant_emotion', 'N/A'))

            labels = [f"Age: {age}", f"Gender: {gender}", f"Race: {race}", f"Emotion: {emotion}"]

            y_offset = y - (len(labels) * LINE_HEIGHT) - 10
            if y_offset < 0:
                y_offset = y + h + 10

            for i, label in enumerate(labels):
                label_y = y_offset + (i * LINE_HEIGHT)
                bbox = draw.textbbox((x, label_y), label, font=self.font)
                draw.rectangle(bbox, fill='green')
                draw.text((x, label_y), label, fill='white', font=self.font)
        except Exception as e:
            print(f"Drawing error: {e}")

    def _format_attribute(self, attr_dict, dominant):
        """Format attribute, showing top 2 if confidence is low"""
        if isinstance(attr_dict, dict) and attr_dict:
            sorted_attrs = sorted(attr_dict.items(), key=lambda x: x[1], reverse=True)
            if sorted_attrs[0][1] < CONFIDENCE_THRESHOLD and len(sorted_attrs) >= 2:
                return f"{sorted_attrs[0][0]} ({sorted_attrs[0][1]:.1f}%), {sorted_attrs[1][0]} ({sorted_attrs[1][1]:.1f}%)"
        return dominant


# ==================== APPLICATION ====================
class EmotionDetectionApp:
    """Main application class"""

    def __init__(self, window):
        self.window = window
        self.window.title("AI Emotion Detection")
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.face_analyzer = FaceAnalyzer()
        self.face_drawer = FaceDrawer()
        self.cap = None
        self.camera_mode = False

        self.setup_ui()
        self.start_camera()

    def setup_ui(self):
        """Setup the user interface"""
        main_frame = ttk.Frame(self.window, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        button_frame = ttk.Frame(main_frame, padding="5")
        button_frame.grid(row=0, column=0, columnspan=2, pady=5)

        self.upload_btn = ttk.Button(button_frame, text="Upload Photo", command=self.upload_photo)
        self.upload_btn.grid(row=0, column=0, padx=5)

        self.camera_btn = ttk.Button(button_frame, text="Stop Live Camera", command=self.toggle_camera)
        self.camera_btn.grid(row=0, column=1, padx=5)

        self.video_label = ttk.Label(main_frame)
        self.video_label.grid(row=1, column=0, columnspan=2, pady=10)

    def upload_photo(self):
        """Handle photo upload"""
        file_path = filedialog.askopenfilename(
            title="Select a photo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.webp"), ("All files", "*.*")]
        )

        if file_path:
            if self.camera_mode:
                self.stop_camera()

            photo = cv2.imread(file_path)
            if photo is not None:
                faces = self.face_analyzer.detect_faces(photo)
                frame_rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)

                if len(faces) > 0:
                    largest_face = self.face_analyzer.get_largest_face(faces)
                    x, y, w, h = largest_face

                    try:
                        result = DeepFace.analyze(
                            photo, actions=ACTIONS, enforce_detection=False,
                            detector_backend=DETECTOR_BACKEND, silent=True
                        )
                        self.face_drawer.draw_face_info(img_pil, x, y, w, h, result)
                    except Exception as e:
                        print(f"Analysis error: {e}")

                img_pil = img_pil.resize((DISPLAY_WIDTH, DISPLAY_HEIGHT), Image.Resampling.LANCZOS)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                self.video_label.img_tk = img_tk
                self.video_label.configure(image=img_tk)

    def toggle_camera(self):
        """Toggle camera on/off"""
        if self.camera_mode:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        """Start live camera"""
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.camera_mode = True
        self.camera_btn.config(text="Stop Live Camera")
        self.update_frame()

    def stop_camera(self):
        """Stop live camera"""
        self.camera_mode = False
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.cap = None
        self.camera_btn.config(text="Start Live Camera")

    def update_frame(self):
        """Update video frame from camera"""
        if not self.camera_mode or self.cap is None:
            return

        ret, frame = self.cap.read()

        if ret:
            frame = cv2.flip(frame, 1)  # Flip for selfie mode
            faces = self.face_analyzer.detect_faces(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)

            if len(faces) > 0:
                largest_face = self.face_analyzer.get_largest_face(faces)
                x, y, w, h = largest_face
                self.face_analyzer.queue_frame_for_analysis(frame)
                result = self.face_analyzer.get_result()
                self.face_drawer.draw_face_info(img_pil, x, y, w, h, result)

            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            img_pil = img_pil.resize((width, height), Image.Resampling.LANCZOS)

            img_tk = ImageTk.PhotoImage(image=img_pil)
            self.video_label.img_tk = img_tk
            self.video_label.configure(image=img_tk)

        self.window.after(10, self.update_frame)

    def on_closing(self):
        """Clean up when closing"""
        self.face_analyzer.stop()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.window.destroy()


def main():
    root = tk.Tk()
    app = EmotionDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
