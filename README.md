# Blind Assistant - Online-First Remake

An intelligent **hybrid blind assistant** that prioritizes online APIs for better quality while maintaining offline fallback for reliability. Optimized for Raspberry Pi 4 (4GB RAM) with bilingual support (Hindi + English).

## 🎯 Key Features

### 🗣️ **Hybrid Speech Processing**
- **Speech-to-Text**: Google (primary) → Whisper → Vosk (offline)
- **Text-to-Speech**: gTTS (primary) → pyttsx3 (offline) with audio caching
- **Languages**: Hindi (hi-IN), English (en-IN) with auto-detection

### 👁️ **Hybrid Vision Processing**
- **Object Detection**: YOLO Nano 10fps (local) + Cloud API 1fps (detailed)
- **OCR**: Tesseract/PaddleOCR (continuous) + OCR.space API (on-demand)
- **Smart Detection**: Prioritizes important objects, alerts on dangers

### 🧠 **Intelligence Features**
- **Spatial Memory**: Hierarchical system (home → room → object)
- **Smart Reminders**: Natural language with escalation
- **NLP Processing**: spaCy (local) + HuggingFace (cloud boost)
- **Translation**: Google Translate + LibreTranslate + Argos (offline)

### 🎥 **Camera Features**
- **IP Webcam Integration**: Video + audio streaming
- **Dual Camera Support**: Stereo depth estimation for navigation
- **Navigation Assistance**: Obstacle detection and guidance (NEW!)

## 🚀 Quick Start

### Prerequisites
- Windows 10/11 (or Linux/macOS with minor script changes)
- Python 3.8+
- 4GB+ RAM
- Webcam or IP Webcam app on Android
- Internet connection (for online features)

### Setup (Windows)

```powershell
# 1. Navigate to project directory
cd "project remake for blind only"

# 2. Run setup script (creates venv, installs everything)
.\setup_venv.ps1

# 3. Activate virtual environment
.\venv\Scripts\activate

# 4. Copy and configure
copy config\config.template.yaml config\config.yaml
# Edit config.yaml with your settings

# 5. Download YOLO model (auto-downloads on first run, or manual)
# Place yolov8n.pt in models/ directory

# 6. (Optional) For cloud OCR, set API key
# Create .env file and add: OCR_SPACE_API_KEY=your_key_here
```

### Test Components

```powershell
# Test Speech-to-Text
python src/stt/hybrid_stt.py

# Test Text-to-Speech
python src/tts/hybrid_tts.py

# Test Object Detection (needs webcam)
python src/vision/hybrid_detector.py

# Test OCR (needs webcam)
python src/vision/hybrid_ocr.py
```

### Run Main Application (Coming Soon)

```powershell
python main.py
```

## 📦 What's Included

### ✅ Completed Components

#### Core Infrastructure
- ✅ **config.template.yaml** - Comprehensive configuration (300+ lines)
- ✅ **setup_venv.ps1** - One-command environment setup
- ✅ **requirements.txt** - All dependencies (77 packages)
- ✅ **.gitignore** - Proper exclusions

#### Speech Modules
- ✅ **src/stt/hybrid_stt.py** - Hybrid Speech-to-Text (350+ lines)
  - Google Speech Recognition (unlimited)
  - Vosk offline (lazy loading)
  - Whisper/HuggingFace (ready)
  - IP webcam audio support
  
- ✅ **src/tts/hybrid_tts.py** - Hybrid Text-to-Speech (370+ lines)
  - gTTS online (natural voice)
  - pyttsx3 offline (reliable)
  - Audio caching system
  - Thread-safe handling

#### Vision Modules
- ✅ **src/vision/hybrid_detector.py** - Hybrid Object Detection (450+ lines)
  - YOLO Nano local (10 FPS)
  - Cloud API (1 FPS detailed)
  - Smart detection merging
  - Important/danger object prioritization
  - Natural language summaries
  
- ✅ **src/vision/hybrid_ocr.py** - Hybrid OCR (500+ lines)
  - Tesseract local (continuous)
  - PaddleOCR alternative
  - OCR.space API (on-demand)
  - Multi-language support
  - Auto-OCR for text objects

### ⏳ Pending Components

- ⏳ **src/nlp/hybrid_processor.py** - NLP with spaCy + HuggingFace
- ⏳ **src/translation/hybrid_translator.py** - Multi-backend translation
- ⏳ **src/ipcam/stream_handler.py** - IP webcam integration
- ⏳ **src/navigation/depth_estimator.py** - Dual camera depth (NEW!)
- ⏳ **src/memory/memory_manager.py** - Spatial memory system
- ⏳ **src/reminders/reminder_manager.py** - Smart reminder system
- ⏳ **main.py** - Main application entry point

## 🔧 Configuration

The `config.yaml` file controls all behavior. Key sections:

### System Settings
```yaml
system:
  max_ram_mb: 3000  # RAM limit for Pi 4
  enable_gpu: false  # CPU-only for Pi
  log_level: INFO
  privacy_mode: true
```

### Speech-to-Text
```yaml
stt:
  mode: hybrid  # hybrid, online, offline
  primary: google  # google, whisper, vosk
  language: hi-IN  # hi-IN, en-IN, en-US
```

### Text-to-Speech
```yaml
tts:
  mode: hybrid
  primary: gtts  # gtts, coqui, pyttsx3
  cache_enabled: true  # Cache for performance
```

### Object Detection
```yaml
object_detection:
  mode: hybrid
  local:
    model: yolov8n.pt  # Nano model for Pi
    fps: 10  # Local detection rate
  cloud:
    fps: 1  # Cloud detection rate
```

### IP Webcam
```yaml
ipcam:
  enabled: true
  video_url: "http://192.168.1.100:8080/video"
  audio_url: "http://192.168.1.100:8080/audio.wav"
```

See `config.template.yaml` for all options.

## 📊 Technical Specifications

### RAM Allocation (4GB Total)
| Component | RAM Usage |
|-----------|-----------|
| System + OS | 800 MB |
| Python runtime | 200 MB |
| YOLO Nano | 40 MB |
| spaCy | 200 MB |
| Tesseract | 50 MB |
| Vosk (lazy) | 40 MB |
| Buffers | 150 MB |
| **Available** | **2.5 GB** |

### Performance Targets
- **Latency**: <2 seconds (voice → response)
- **Local Object Detection**: 10 FPS @ 320x320
- **Cloud Object Detection**: 1 FPS (detailed)
- **STT Latency**: <1 second
- **TTS Latency**: <0.5 seconds (cached)

### API Selection (All Free)
✅ **No API keys required** for core features:
- Google Speech Recognition (unlimited)
- gTTS (unlimited)
- Google Translate (via googletrans)
- Tesseract OCR (local)
- spaCy (local)
- YOLO (local)

⚠️ **Optional API keys** for enhanced features:
- OCR.space (25,000/month) - Better OCR accuracy
- Roboflow - Custom object detection
- HuggingFace - Advanced NLP

## 🎮 Voice Commands (Coming Soon)

### Object Detection
- "What's in front of me?"
- "What do you see?"
- "Are there any people nearby?"

### Memory System
- "Remember my keys on the kitchen table"
- "Where are my keys?"
- "What's in the kitchen?"

### Reminder System
- "Remind me to take medicine in 10 minutes"
- "What are my reminders?"
- "Acknowledge reminder"

### OCR
- "Read this" / "Read it"
- "What does this say?"

### Navigation
- "Guide me forward"
- "How far is the obstacle?"

### System
- "Switch to Hindi"
- "Switch to English"
- "Exit" / "Quit"

## 🔒 Privacy

### Design Principles
- ✅ **No persistent cloud storage** - Data processed then discarded
- ✅ **HTTPS encrypted** - All API calls encrypted
- ✅ **Local logs only** - No cloud logging
- ✅ **Anonymized errors** - No personal data in error reports
- ✅ **User control** - Disable online features anytime

### Privacy Mode
Set `privacy_mode: true` in config for:
- Minimal cloud API usage
- Local processing preferred
- No telemetry
- Cache auto-cleanup

## 🚀 Development Roadmap

### Phase 1: Core Interaction (Week 1) ✅
- [x] Configuration system
- [x] Hybrid STT
- [x] Hybrid TTS
- [x] Hybrid object detection
- [x] Hybrid OCR

### Phase 2: Intelligence (Week 2) ⏳
- [ ] NLP processor
- [ ] Memory manager
- [ ] Reminder manager
- [ ] Translation system
- [ ] Main application

### Phase 3: Vision & Navigation (Week 3) ⏳
- [ ] IP webcam handler
- [ ] Depth estimator
- [ ] Navigation features
- [ ] Pi 4 optimization

### Phase 4: Polish & Deploy (Week 4) ⏳
- [ ] Comprehensive testing
- [ ] Performance optimization
- [ ] Documentation
- [ ] Deployment scripts

## 📚 Documentation

- **BUILD_PROGRESS.md** - Detailed build progress and technical notes
- **config.template.yaml** - Fully commented configuration
- **setup_venv.ps1** - Environment setup script (Windows)

## 🤝 Contributing

This is a specialized accessibility project. Key areas for contribution:
- Cloud API integrations (Roboflow, HuggingFace)
- Navigation features (dual camera depth)
- Hindi language improvements
- Mobile client-server architecture
- Testing on Raspberry Pi 4

## 📄 License

[Your License Here]

## 🙏 Acknowledgments

### Original System
This project builds upon:
- `smart_assistant/` - Production offline-first system
- `project remake/` - Previous iteration

### Technologies Used
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - Object detection
- [Google Speech Recognition](https://github.com/Uberi/speech_recognition) - STT
- [gTTS](https://github.com/pndurette/gTTS) - TTS
- [Tesseract](https://github.com/tesseract-ocr/tesseract) - OCR
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - OCR
- [spaCy](https://spacy.io/) - NLP
- [Vosk](https://alphacephei.com/vosk/) - Offline STT

---

**Status**: Core modules complete. Main application in progress.

**Platform**: Windows (dev) → Raspberry Pi 4 (deploy)

**Languages**: Hindi + English

**Mode**: Online-first with offline fallback
