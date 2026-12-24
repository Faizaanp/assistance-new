# Blind Assistant

A voice-first assistant for blind and low-vision users. You talk to it in English or Hindi and it answers aloud while doing something useful: describing what is in front of the camera, reading text, remembering where you put things, setting reminders, and basic navigation cues.

Originally built as a college minor project (target device: Raspberry Pi 4, 4 GB). Demonstrated on a Windows laptop with a mic and webcam / Android IP Webcam.

Submitted for the Comsync Forward Deployed Engineering Intern task, **Option 1: Voice agent**. See [TASK_NOTE.md](TASK_NOTE.md) for the task note: what changed for this task, what broke, what the other person did, and what I would build next.

## What it does

| You say | What happens |
|---|---|
| "What's in front of me?", "what do you see?", "are there any people nearby?" | YOLOv8n looks at the current camera frame; important and dangerous objects are reported aloud |
| "Read this", "what does this say?" | OCR on the current frame (PaddleOCR / Tesseract) and speaks the text |
| "Remember my keys on the kitchen table", "where are my keys?", "what's in the kitchen?" | Spatial memory stored in SQLite; answers from last seen location |
| "Remind me to take medicine in 10 minutes", "list my reminders", "acknowledge reminder" | Reminders stored in SQLite, with repeat escalation while the app is running |
| "Switch to Hindi", "mute", "help", "exit" | System commands |
| Translation and navigation commands | Hindi–English translation; obstacle/depth cues if a stereo camera is configured (`navigation.enabled: false` by default) |

## How it works

```
mic / IP Webcam audio
      │
      ▼
 STT: Vosk (offline) ──fallback──▶ Google Speech / Whisper
      │
      ▼
 spaCy + pattern intent router  (src/nlp/hybrid_processor.py)
      │
      ├─▶ YOLOv8n object detection        (src/vision/hybrid_detector.py)
      ├─▶ PaddleOCR / Tesseract OCR       (src/vision/hybrid_ocr.py)
      ├─▶ SQLite spatial memory           (src/memory/memory_manager.py)
      ├─▶ SQLite reminders                (src/reminders/reminder_manager.py)
      ├─▶ translation                     (src/translation/hybrid_translator.py)
      └─▶ depth / navigation              (src/navigation/depth_estimator.py)
      │
      ▼
 TTS: gTTS ──fallback──▶ pyttsx3 + audio cache
      │
      ▼
 spoken answer
```

## Run it

Tested on Windows 11 with Python 3.13 (a venv is not committed).

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

copy config\config.template.yaml config\config.yaml
# edit config/config.yaml:
#   set ipcam.enabled: false to use the laptop mic + webcam
#   (or keep true and set video_url/audio_url to your Android IP Webcam address)
#   set stt.vosk.model_path to wherever your Vosk model lives

# get the Vosk speech model (not in git; ~50 MB small or 1.8 GB medium)
python download_vosk_medium.py

python gui_main.py     # Tkinter window: camera, transcript, status
# or
python main.py         # terminal voice loop
```

- YOLOv8n weights: place `yolov8n.pt` in the repo root (Ultralytics also downloads it on first run).
- Tesseract must be installed separately if you want the Tesseract OCR fallback (PaddleOCR is the default local engine and downloads its models on first use).
- Optional API keys (not required for the offline path) go in environment variables: `OCR_SPACE_API_KEY`, `ROBOFLOW_API_KEY`, `HUGGINGFACE_TOKEN`.

## Repo layout

```
main.py                    terminal voice loop
gui_main.py                Tkinter GUI (camera + conversation + status)
gui_demo.py                earlier GUI demo
src/stt/                   hybrid STT (Vosk, Google, Whisper) + streaming Vosk
src/tts/                   hybrid TTS (gTTS + pyttsx3, cached)
src/nlp/                   intent router (patterns + spaCy)
src/vision/                YOLO detector, OCR
src/memory/                SQLite spatial memory (home > room > object)
src/reminders/             SQLite reminders with recurring escalation
src/translation/           Hindi/English translation backends
src/navigation/            depth-estimation navigation cues
src/ipcam/                 Android IP Webcam stream handler
config/config.template.yaml configuration template (copy to config/config.yaml)
download_vosk_medium.py    downloads the Vosk en-us 0.22 model
upgrade_models.py          helper to switch model paths/sizes
requirements.txt           Python dependencies
INSTALLATION.md            older longer install notes
TASK_NOTE.md               Comsync task note
```

Not in this repo (gitignored): `config/config.yaml`, `models/`, `*.pt` weights, `data/*.db`, `logs/`, `cache/`.

## Known limitations

- This is a prototype, not a safety-critical device. It is a helper, not a replacement for canes, guide dogs or medical devices.
- Speech recognition is the weakest link. The shipped config uses the Vosk **English** model; Hindi works through command patterns and (when online) Google STT, not through a Hindi speech model.
- Intent parsing is rule/spaCy based, not an LLM. Unusual phrasing falls through to the "I didn't understand that command" reply.
- OCR is slow on CPU and sensitive to angle and lighting. Tesseract needs a separate install on Windows.
- Reminders only fire while the application is running.
- Depth/navigation needs a stereo camera and is disabled in the default config.
- Tested on a Windows laptop with a webcam and IP Webcam; Raspberry Pi 4 is the target device but not benchmarked here.
