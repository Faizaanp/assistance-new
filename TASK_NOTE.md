# Comsync FDE Intern — task note

**Option built:** Option 1 — Voice agent
**Repo:** https://github.com/Faizaanp/assistance-new
**Demo video:** TODO — paste the link to the under-5-minute video of the other person using it

---

> **Fill these before submitting (they are the part I can't write for you):**
> - the demo video link above
> - the exact list of what you changed/added for this task (section "What is new for this task")
> - what broke during the demo run and what you did (section "What broke")
> - what the other person said or did (section "What the other person did")
> - which AI tools you actually used (last section)
> Keep the wording yours. Short and specific is fine.

---

## Who it is for, and why this use case

Blind and low-vision people who need to ask quick questions about what is around them ("what is in front of me?", "read this label", "where did I put my keys?") without touching a screen. I first built this as a college minor project. The reason I picked it again for this task is that talking is how a person without sight naturally gets information, and the things I wanted it to do are concrete actions, not conversation for its own sake: describe the scene, read text, remember a location, set a reminder.

The device target was a Raspberry Pi 4 (4 GB) with a phone as an IP camera, so the assistant has to work with weak or missing internet: local Vosk for speech and local YOLO/OCR/PaddleOCR for vision, with online services only as fallbacks.

## What is new for this task

TODO: write what you actually did in these hours. Suggested truth, edit to match:
- rewrote the README so someone else can actually set up and run it (it said many modules were "pending" although they exist)
- refreshed `config/config.template.yaml` so its keys match the config the app actually reads; removed the personal/local config from git
- verified the repo has no API keys, local config, caches, model weights or databases
- added a short voice command `TODO`? (only if you add one — e.g. "where are my things" summary)
- got [name] to use it on [date], recorded the video and wrote down failures below

Also say here what came from the earlier minor project: the modules under `src/`, `main.py`, `gui_main.py`. Do not present old work as new.

## What broke, and what I did about it

TODO — write what actually happened while testing with the other person. Be specific:
- what command or situation failed,
- what the error/behaviour was,
- what you changed (commit/line if you have it) or what you left as a known limitation.

Things that were already fixed before this task (from git history) and can be mentioned if relevant:
- GUI stopped responding after some exchanges (`ae86ef6`).
- Reminder handling and audio streaming broke earlier (`fbf5f15`).
- Vosk path/model mismatch only gave errors at first speech attempt, not at startup.
- Some phrasings fail because the intent router is pattern + spaCy, not an LLM.

## What the other person said or did

TODO — one or two exact sentences. e.g.:
- what they said after it answered them,
- which command they tried without prompting,
- which command confused it,
- whether they trusted the answer.

If they only used it for one command, say that. Honest is better than impressive.

## What I would build next with one more week

- An LLM fallback for intent routing when the pattern/spaCy confidence is low (only on the miss path, so normal commands stay offline and fast).
- A proper Hindi Vosk model and real code-mixed Hindi–English testing.
- A small evaluation script: a fixed list of spoken test utterances with expected action, run after every change.
- Wake-word / barge-in and streaming speech recognition so the user doesn't wait for a full pause.
- Reminders that keep firing when the app is closed (background service / notification).

## Tools and AI systems used

Runtime (not an LLM): Python, spaCy, Vosk, Google Speech Recognition (fallback), Whisper (fallback), gTTS + pyttsx3, YOLOv8n (Ultralytics), PaddleOCR, Tesseract, SQLite, OpenCV, tkinter, deep-translator.

AI coding tools used during this task: TODO (say which of Claude Code, Cursor, Codex, ChatGPT/Copilot you actually used and for what — e.g. README composition, debugging import errors).

## What I chose not to build

- No cloud backend or user accounts: memory and reminders stay in local SQLite so it keeps working offline.
- No mobile app or headset hardware; it runs on a laptop with microphone and webcam.
- Did not implement stereo-depth navigation in the default configuration (`navigation.enabled: false`).
- No wake-word; push-to-talk / continuous microphone based.
