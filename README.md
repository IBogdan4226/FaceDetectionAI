# AI-Powered Emotion Detection Application

A real-time face detection and emotion recognition application that uses your laptop's camera to detect faces, identify emotions, and optionally replace faces with corresponding emojis.

## Features

- **Real-time Face Detection**: Detects faces in real-time using OpenCV's Haar Cascade classifier
- **Emotion Recognition**: Uses DeepFace AI to identify 7 different emotions:
  - Happy 😊
  - Sad 😢
  - Angry 😠
  - Surprise 😮
  - Fear 😨
  - Disgust 🤢
  - Neutral 😐
- **Bounding Boxes**: Draws green bounding boxes around detected faces
- **Emotion Probabilities**: Displays real-time probability percentages for each emotion
- **Emoji Mode**: Toggle button to replace detected faces with emojis matching the identified emotion
- **720p Resolution**: Uses standard 720p (1280x720) camera resolution with proper aspect ratio

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python main.py
```

### Controls

- **Enable/Disable Emoji Mode**: Click the toggle button to switch between normal mode (bounding boxes) and emoji mode (face replacement)
- **Close**: Close the window to exit the application

## How It Works

1. The application captures video from your laptop's camera at 720p resolution
2. Each frame is analyzed using Haar Cascade for fast face detection
3. Detected faces are sent to DeepFace for emotion analysis (running in a separate thread for better performance)
4. In normal mode, green bounding boxes are drawn around faces with emotion labels
5. In emoji mode, faces are replaced with emojis corresponding to the detected emotion
6. Emotion probabilities are displayed in real-time in the UI panel

## Requirements

- Python 3.8 or higher
- Webcam/Camera
- macOS, Windows, or Linux

## Dependencies

- opencv-python: Computer vision and face detection
- deepface: AI-powered emotion recognition
- Pillow: Image processing and emoji rendering
- numpy: Numerical operations
- tensorflow: Backend for DeepFace

## Performance Notes

- The application uses threading to perform emotion analysis without blocking the video stream
- Face detection runs at high frame rates using Haar Cascade
- Emotion analysis runs asynchronously to maintain smooth video playback
- First run may take longer as DeepFace downloads required models

## Troubleshooting

- **Camera not found**: Make sure your webcam is connected and not being used by another application
- **Emoji not displaying**: The application uses system fonts for emoji rendering (Apple Color Emoji on macOS)
- **Slow performance**: Close other applications using the camera or reduce the camera resolution

## License

This project is for educational purposes.

