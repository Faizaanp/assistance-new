# Complete Installation & Setup Guide

## 📋 Table of Contents
- [System Requirements](#system-requirements)
- [Installation Steps](#installation-steps)
- [Model Downloads](#model-downloads)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Git Setup](#git-setup)
- [Troubleshooting](#troubleshooting)

---

## 🖥️ System Requirements

### Minimum Requirements
- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.8+ (tested with 3.13.2)
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 2GB free space
- **Internet**: For initial setup

### Hardware
- **Microphone**: For voice commands
- **Webcam/Phone**: For object detection & OCR (optional)
- **Speakers**: For audio feedback

---

## 📦 Installation Steps

### 1. Clone Repository

```bash
git clone https://github.com/Faizaanp/assistance-new.git
cd assistance-new
```

### 2. Create Virtual Environment

**Windows**:
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Linux/macOS**:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Required Packages:

```
# AI/ML
torch>=2.0.0
ultralytics>=8.0.0
spacy>=3.7.0
vosk>=0.3.45

# Audio
pyaudio>=0.2.13
numpy>=1.24.0
scipy>=1.11.0

# Computer Vision
opencv-python>=4.8.0
pillow>=10.0.0

# Text-to-Speech
gtts>=2.5.0
pyttsx3>=2.90
pygame>=2.5.0

# Translation
deep-translator>=1.11.0
googletrans==4.0.0-rc1

# Utilities
requests>=2.31.0
pyyaml>=6.0.0
```

### 4. Download Language Models

#### A. spaCy Model
```bash
python -m spacy download en_core_web_sm
```

#### B. Vosk Model (300MB)
Download from: https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip

Extract to: `models/vosk-model-en-us-0.22/`

#### C. YOLO Model
```bash
# Auto-downloads on first run or:
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

### 5. Database Migration (If Updating)
```bash
python migrate_reminders_db.py
```

---

## 🗂️ Model Downloads

### Required Models

| Model | Size | Download | Location |
|-------|------|----------|----------|
| **Vosk EN-US** | 300MB | [Download](https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip) | `models/vosk-model-en-us-0.22/` |
| **YOLOv8n** | 6MB | Auto-downloads | `yolov8n.pt` |
| **spaCy EN** | 12MB | `python -m spacy download en_core_web_sm` | Auto-installs |

---

## ⚙️ Configuration

### 1. Create Config File
```bash
# Copy template
cp config/config.template.yaml config/config.yaml
```

### 2. Edit config.yaml

```yaml
stt:
  vosk_model: models/vosk-model-en-us-0.22
  ip_webcam:
    enabled: true
    audio_url: http://YOUR_PHONE_IP:8080/audio.wav

tts:
  mode: hybrid
  primary: gtts

object_detection:
  model: yolov8n.pt
  confidence: 0.45

camera:
  source: ip_webcam
  ip_webcam_url: http://YOUR_PHONE_IP:8080
```

### 3. IP Webcam Setup (Optional)

1. Install **IP Webcam** app (Android)
2. Start server in app
3. Note IP address (e.g., 192.168.0.102:8080)
4. Update config.yaml

---

## ▶️ Running the Application

```bash
# Activate virtual environment
.\venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac

# Run application
python gui_main.py
```

### Voice Commands

**Reminders**:
- `"remind me to take medicine in 5 minutes"`
- `"remind me to workout on seven am"` (daily)
- `"list reminders"`
- `"assistant stop"` (acknowledge)
- `"clear reminders"`

**Object Detection**:
- `"what do you see"`
- `"detect objects"`

**OCR**:
- `"read the text"`

**Memory**:
- `"remember my keys on the table"`
- `"where are my keys"`

**System**:
- `"exit"`

---

## 🔧 Git Setup

### Initialize Repository

```bash
cd "r:\programming\______project1\project remake for blind only"

# Initialize git (if not already)
git init

# Add remote
git remote add origin https://github.com/Faizaanp/assistance-new.git

# Check remote
git remote -v
```

### First Commit

```bash
# Add files
git add .

# Commit
git commit -m "Initial commit: Voice-Controlled Blind Assistant"

# Push to GitHub
git push -u origin master
```

### Subsequent Updates

```bash
# Check status
git status

# Add changes
git add .

# Commit with message
git commit -m "Your update message"

# Push
git push origin master
```

---

## 🛠️ Troubleshooting

### "Module not found"
```bash
pip install --upgrade -r requirements.txt
```

### Vosk Model Not Found
```bash
# Verify structure
ls models/vosk-model-en-us-0.22/

# Should contain: am/, graph/, ivector/, conf/
```

### Microphone Not Working

**Windows**:
- Settings → Privacy → Microphone → Allow apps

**Linux**:
```bash
sudo apt-get install portaudio19-dev
pip install --upgrade pyaudio
```

**Mac**:
```bash
brew install portaudio
pip install --upgrade pyaudio
```

### Database Error
```bash
# Run migration
python migrate_reminders_db.py
```

### IP Webcam Connection Failed
- Same WiFi network
- Firewall settings
- Verify IP: `http://YOUR_IP:8080` in browser

---

## 📁 Project Structure

```
assistance-new/
├── gui_main.py                 # Main application
├── requirements.txt            # Dependencies
├── migrate_reminders_db.py    # DB migration
├── README.md                  # Project overview
├── INSTALLATION.md            # This file
├── .gitignore                 # Git ignore rules
│
├── config/
│   └── config.yaml            # Configuration
│
├── src/
│   ├── stt/                   # Speech-to-Text
│   ├── tts/                   # Text-to-Speech
│   ├── nlp/                   # NLP Processing
│   ├── detection/             # Object Detection
│   ├── ocr/                   # Text Recognition
│   ├── reminders/             # Reminder System
│   ├── memory/                # Memory Management
│   ├── translation/           # Translation
│   └── webcam/                # IP Webcam Handler
│
├── models/                    # AI Models (download)
│   └── vosk-model-en-us-0.22/
│
├── data/                      # Databases (auto-created)
├── logs/                      # Logs (auto-created)
└── venv/                      # Virtual env (create)
```

---

## 🎯 Features

- ✅ Continuous voice recognition (offline)
- ✅ Object detection (YOLO)
- ✅ Text reading (OCR)
- ✅ Smart reminders (one-time & recurring)
- ✅ Memory system
- ✅ Multi-language translation
- ✅ IP Webcam support
- ✅ Hybrid online/offline TTS

---

## 📞 Support

GitHub Issues: https://github.com/Faizaanp/assistance-new/issues

---

**Last Updated**: November 9, 2025
