"""
GUI Main Application - Voice-Controlled Blind Assistant with Visual Interface
Combines voice control from main.py with GUI from gui_demo.py
"""

import logging
import tkinter as tk
from tkinter import scrolledtext
import threading
import time
import cv2
from PIL import Image, ImageTk
from pathlib import Path
import yaml
from typing import Optional

# Import all modules
from src.stt.hybrid_stt import HybridSTT
from src.tts.hybrid_tts import HybridTTS
from src.vision.hybrid_detector import HybridObjectDetection
from src.vision.hybrid_ocr import HybridOCR
from src.nlp.hybrid_processor import HybridNLP, Intent
from src.translation.hybrid_translator import HybridTranslator
from src.memory.memory_manager import MemoryManager
from src.reminders.reminder_manager import ReminderManager
from src.ipcam.stream_handler import IPWebcamHandler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/gui_main.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class VoiceGUI:
    def __init__(self):
        """Initialize Voice GUI"""
        logger.info("Initializing Voice-Controlled GUI...")
        
        # Load config
        with open('config/config.yaml', 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Create main window
        self.root = tk.Tk()
        self.root.title("🎤 Voice-Controlled Blind Assistant")
        self.root.geometry("1400x800")
        self.root.configure(bg='#1a1a1a')
        
        # State
        self.running = True  # Set to True so camera loop runs
        self.listening = False
        self.muted = False
        self.current_frame = None
        self.latest_detections = []  # Store latest detection results for display
        self.conversation = None  # Will be initialized in _setup_gui()
        
        # TTS cooldown tracking (prevent repeated announcements)
        self._last_tts_time = {}
        self._tts_cooldown = 5.0  # 5 seconds cooldown for same message
        
        # Initialize modules
        self._init_modules()
        
        # Setup GUI
        self._setup_gui()
        
        # Start camera
        self._start_camera()
        
        # Start voice listener
        self._start_voice_loop()
        
        logger.info("Voice GUI ready!")
    
    def _init_modules(self):
        """Initialize all AI modules"""
        self.stt = HybridSTT(self.config)
        self.tts = HybridTTS(self.config)
        self.nlp = HybridNLP(self.config)
        self.detector = HybridObjectDetection(self.config)
        self.ocr = HybridOCR(self.config)
        self.memory = MemoryManager(self.config)
        self.reminders = ReminderManager(self.config)
        self.translator = HybridTranslator(self.config)
        self.webcam = IPWebcamHandler(self.config)
        
        # Setup reminders
        self.reminders.set_notification_callback(self._handle_reminder_notification)
        check_interval = self.config.get('reminders', {}).get('check_interval', 10)
        self.reminders.start_background_checking(interval=check_interval)
        logger.info(f"Reminder background checking started with {check_interval}s interval")
        
        # Pending reminder fragment buffer for multi-turn commands
        self._pending_reminder: Optional[dict] = None
    
    def _setup_gui(self):
        """Setup GUI layout"""
        # Top status bar
        status_bar = tk.Frame(self.root, bg='#2d2d2d', height=50)
        status_bar.pack(fill=tk.X, side=tk.TOP)
        
        tk.Label(status_bar, text="🎤 VOICE CONTROL ACTIVE", 
                bg='#2d2d2d', fg='#4CAF50', font=('Arial', 14, 'bold')).pack(side=tk.LEFT, padx=20, pady=10)
        
        self.status_label = tk.Label(status_bar, text="● Ready", 
                                     bg='#2d2d2d', fg='#90EE90', font=('Arial', 12))
        self.status_label.pack(side=tk.LEFT, padx=20)
        
        self.reminder_status = tk.Label(status_bar, text="⏰ Reminders: 0", 
                                       bg='#2d2d2d', fg='#FFB74D', font=('Arial', 10))
        self.reminder_status.pack(side=tk.RIGHT, padx=20)
        
        # Main container
        main_container = tk.Frame(self.root, bg='#1a1a1a')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Camera + Controls
        left_panel = tk.Frame(main_container, bg='#1a1a1a', width=500)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        
        # Camera feed (larger display with 3GB RAM)
        tk.Label(left_panel, text="📹 Camera Feed", 
                bg='#1a1a1a', fg='white', font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        
        self.camera_canvas = tk.Canvas(left_panel, width=640, height=480, 
                                       bg='black', highlightthickness=2, 
                                       highlightbackground='#4a4a4a')
        self.camera_canvas.pack()
        
        self.camera_status = tk.Label(left_panel, text="● Camera: Initializing...", 
                                     bg='#1a1a1a', fg='yellow', font=('Arial', 10))
        self.camera_status.pack(pady=5)
        
        # Control buttons
        control_frame = tk.Frame(left_panel, bg='#1a1a1a')
        control_frame.pack(pady=10)
        
        self.listen_btn = tk.Button(control_frame, text="🎤 LISTENING...", 
                                    bg='#4CAF50', fg='white', font=('Arial', 11, 'bold'),
                                    padx=15, pady=8, state=tk.DISABLED)
        self.listen_btn.pack(pady=5)
        
        btn_row1 = tk.Frame(control_frame, bg='#1a1a1a')
        btn_row1.pack(pady=5)
        
        tk.Button(btn_row1, text="👁️ Detect", command=self._manual_detect,
                 bg='#2196F3', fg='white', font=('Arial', 10),
                 padx=10, pady=5).pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_row1, text="📖 Read", command=self._manual_ocr,
                 bg='#9C27B0', fg='white', font=('Arial', 10),
                 padx=10, pady=5).pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_row1, text="🔇 Mute", command=self._toggle_mute,
                 bg='#FF9800', fg='white', font=('Arial', 10),
                 padx=10, pady=5).pack(side=tk.LEFT, padx=5)
        
        # Voice commands help
        help_frame = tk.Frame(left_panel, bg='#2d2d2d', relief=tk.RAISED, bd=2)
        help_frame.pack(fill=tk.X, pady=10)
        
        tk.Label(help_frame, text="🎤 Voice Commands:", 
                bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold')).pack(anchor=tk.W, padx=10, pady=(5,2))
        
        commands = [
            "• What do you see?",
            "• Read this text",
            "• Remember my keys on the table",
            "• Where are my keys?",
            "• Remind me to take medicine",
            "• List reminders",
            "• Translate: hello",
            "• Exit"
        ]
        for cmd in commands:
            tk.Label(help_frame, text=cmd, bg='#2d2d2d', fg='#B0B0B0', 
                    font=('Consolas', 9)).pack(anchor=tk.W, padx=15)
        tk.Label(help_frame, text="", bg='#2d2d2d').pack(pady=2)
        
        # Right panel - Conversation log
        right_panel = tk.Frame(main_container, bg='#1a1a1a')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        tk.Label(right_panel, text="💬 Conversation Log", 
                bg='#1a1a1a', fg='white', font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        
        self.conversation = scrolledtext.ScrolledText(
            right_panel, wrap=tk.WORD, bg='#0d0d0d', fg='white',
            font=('Consolas', 10), relief=tk.FLAT, padx=15, pady=15
        )
        self.conversation.pack(fill=tk.BOTH, expand=True)
        
        # Configure text tags
        self.conversation.tag_config('user', foreground='#4FC3F7')
        self.conversation.tag_config('assistant', foreground='#81C784')
        self.conversation.tag_config('system', foreground='#FFB74D')
        self.conversation.tag_config('reminder', foreground='#FF6B6B')
        self.conversation.tag_config('listening', foreground='#FFEB3B')
        
        # Welcome messages
        self._add_message("🎤 Voice-Controlled Blind Assistant Started!", 'system')
        self._add_message("Speak your commands naturally...", 'system')
        self._add_message("", 'system')
        
        # Update status
        self._update_status()
    
    def _start_camera(self):
        """Start camera feed with automatic object detection"""
        ipcam_cfg = self.config.get('ipcam', {})
        use_ipcam = ipcam_cfg.get('enabled', False)
        
        if use_ipcam:
            # Use IP webcam handler for better reliability
            logger.info("Connecting to IP webcam...")
            if self.webcam.connect():
                self.camera = self.webcam.cap  # Use the webcam handler's capture object
                cam_type = "IP Webcam"
                self.camera_status.config(text=f"● Camera: {cam_type} Active", fg='#90EE90')
                logger.info("IP webcam connected successfully")
            else:
                self.camera_status.config(text="● Camera: Failed", fg='red')
                logger.error("Failed to connect to IP webcam")
                return
        else:
            logger.info("Using local webcam")
            self.camera = cv2.VideoCapture(0)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if self.camera.isOpened():
                self.camera_status.config(text="● Camera: Local Active", fg='#90EE90')
                logger.info("Local camera opened successfully")
            else:
                self.camera_status.config(text="● Camera: Failed", fg='red')
                return
        
        self.frame_count = 0
        self.detect_interval = 90  # Detect every 90 frames (~3 seconds at 30fps, was 5s)
        self.last_detection_text = ""
        self.frame_skip = 1  # Process every frame (no skipping for 3GB RAM)
        
        # Start camera update loop in main thread
        self._update_camera_frame()
    
    def _update_camera_frame(self):
        """Update camera frame - runs in main thread"""
        if not self.running:
            if hasattr(self, 'camera'):
                self.camera.release()
            return
        
        ret, frame = self.camera.read()
        if not ret or frame is None:
            logger.warning("Failed to read camera frame")
            # Try to reconnect
            self.root.after(1000, self._update_camera_frame)  # Retry after 1 second
            return
            
        if ret:
            self.current_frame = frame.copy()
            
            # Auto-detect objects every N frames (faster with 3GB RAM)
            self.frame_count += 1
            if self.frame_count >= self.detect_interval:
                self.frame_count = 0
                # Run detection in background thread
                threading.Thread(
                    target=self._auto_detect_objects,
                    args=(frame.copy(),),
                    daemon=True
                ).start()
            else:
                # Clear detections on non-detect frames to avoid sticking
                self.latest_detections = []
            
            # Draw detections on frame if available
            if hasattr(self, 'latest_detections') and self.latest_detections:
                frame = self.detector.draw_detections(frame, self.latest_detections)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Higher resolution display for better visual quality (640x480 instead of 480x360)
            frame_resized = cv2.resize(frame_rgb, (640, 480))
            img = Image.fromarray(frame_resized)
            imgtk = ImageTk.PhotoImage(image=img)
            self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
            self.camera_canvas.imgtk = imgtk
        
        # Schedule next frame update (25ms = ~40fps, was 33ms/30fps)
        self.root.after(25, self._update_camera_frame)
    
    def _auto_detect_objects(self, frame):
        """Auto-detect objects - runs in background thread"""
        try:
            results = self.detector.detect(frame)
            
            # Store detections for drawing on camera feed
            self.latest_detections = results
            
            # Filter by minimum confidence threshold (50% like smart_assistant)
            min_confidence = 0.5
            filtered_results = [r for r in results if r.confidence >= min_confidence]
            
            if filtered_results:
                # Get summary with positions for announcement
                summary = self.detector.get_summary(filtered_results[:3])  # Top 3 objects
                
                # Track top object for change detection
                top_object = filtered_results[0].label
                
                # Check cooldown to prevent repeated announcements
                now = time.time()
                last_time = self._last_tts_time.get('auto_detect', 0)
                
                # Only announce if top object changed AND cooldown passed
                if top_object != self.last_detection_text and (now - last_time) >= self._tts_cooldown:
                    self.last_detection_text = top_object
                    self._last_tts_time['auto_detect'] = now
                    logger.info(f"Auto-detection: {summary}")
                    # Announce via TTS (non-blocking)
                    if not self.muted:
                        self.tts.speak(summary, wait=False)
            else:
                # Don't announce "no objects" - it's annoying
                if self.last_detection_text != "":
                    self.last_detection_text = ""
                    logger.info("Auto-detection: No objects detected (below 50% confidence)")
        except Exception as e:
            logger.error(f"Auto-detection error: {e}")
    
    def _start_voice_loop(self):
        """Start voice listening loop with proper pauses"""
        def voice_loop():
            self._add_message("🎤 Voice recognition started. Say 'exit' to quit.", 'system')
            self._add_message("", 'system')
            
            while self.running:
                try:
                    # Update status
                    self.status_label.config(text="● Listening...", fg='#FFEB3B')
                    self.listen_btn.config(text="🎤 LISTENING...", bg='#FF9800')
                    self._add_message("🎤 Listening...", 'listening')
                    
                    # Listen with shorter timeout (3 seconds instead of 10)
                    text, backend = self.stt.listen_and_recognize(timeout=3)
                    
                    if text:
                        # Only process if we got actual text
                        self.status_label.config(text="● Processing...", fg='#4FC3F7')
                        self.listen_btn.config(text="⚙️ Processing...", bg='#2196F3')
                        
                        self._add_message(f"👤 YOU: {text}", 'user')
                        logger.info(f"Recognized ({backend}): {text}")
                        
                        # Process command
                        self._process_voice_command(text)
                        
                        self.status_label.config(text="● Ready", fg='#90EE90')
                        self.listen_btn.config(text="🎤 Ready", bg='#4CAF50')
                        
                        # Pause after processing to avoid immediate re-capture
                        time.sleep(1)
                    else:
                        # No speech detected - pause before retry
                        self.status_label.config(text="● Ready", fg='#90EE90')
                        self.listen_btn.config(text="🎤 Ready", bg='#4CAF50')
                        time.sleep(0.5)  # Short pause before next listen
                    
                except Exception as e:
                    logger.error(f"Voice loop error: {e}")
                    self._add_message(f"❌ Error: {str(e)}", 'system')
                    time.sleep(1)
        
        threading.Thread(target=voice_loop, daemon=True).start()
    
    def _process_voice_command(self, text):
        """Process voice command"""
        try:
            # Parse with NLP
            result = self.nlp.process(text)
            intent = result.get('intent', 'unknown')
            entities = result.get('entities', {})
            
            # Route by intent
            if intent == Intent.DETECT_OBJECTS.value:
                self._handle_detection()
            elif intent == Intent.READ_TEXT.value:
                self._handle_ocr()
            elif intent == Intent.STORE_MEMORY.value:
                self._handle_memory_store(entities)
            elif intent == Intent.QUERY_MEMORY.value:
                self._handle_memory_query(entities)
            elif intent == Intent.CREATE_REMINDER.value:
                self._handle_reminder_create(entities)
            elif intent == Intent.LIST_REMINDERS.value:
                self._handle_reminder_list()
            elif intent == Intent.TRANSLATE_TEXT.value:
                self._handle_translation(text)
            elif intent == Intent.EXIT_APP.value:
                self._handle_exit()
            else:
                response = "I understood, but I'm not sure what to do with that command."
                self._add_message(f"🤖 ASSISTANT: {response}", 'assistant')
                if not self.muted:
                    self.tts.speak(response, wait=False)
        
        except Exception as e:
            logger.error(f"Command processing error: {e}")
            self._add_message(f"❌ Error: {str(e)}", 'system')
    
    def _handle_detection(self):
        """Handle object detection"""
        if self.current_frame is None:
            msg = "No camera frame available"
            self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
            if not self.muted:
                self.tts.speak(msg, wait=False)
            return
        
        self._add_message("🔍 Detecting objects...", 'system')
        results = self.detector.detect(self.current_frame)
        
        if results:
            objects = [f"{r.label} ({r.confidence:.0%})" for r in results[:5]]
            msg = f"I can see: {', '.join(objects)}"
        else:
            msg = "I don't see any objects"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_ocr(self):
        """Handle OCR"""
        if self.current_frame is None:
            msg = "No camera frame available"
            self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
            if not self.muted:
                self.tts.speak(msg, wait=False)
            return
        
        self._add_message("📖 Reading text...", 'system')
        
        # Debug: Log frame info
        logger.info(f"OCR: Frame shape={self.current_frame.shape}, dtype={self.current_frame.dtype}")
        
        # Debug: Check OCR engine availability
        logger.info(f"OCR: PaddleOCR={self.ocr.paddleocr_available}, Tesseract={self.ocr.tesseract_available}")
        
        results = self.ocr.recognize(self.current_frame)
        
        logger.info(f"OCR: Got {len(results) if results else 0} results")
        if results:
            for r in results:
                logger.info(f"OCR Result: '{r.text}' (conf={r.confidence:.2f}, source={r.source})")
        
        if results:
            text = self.ocr.get_full_text(results)
            if text:
                msg = f"The text says: {text}"
            else:
                msg = "No text detected"
        else:
            msg = "No text found"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_memory_store(self, entities):
        """Handle memory storage"""
        obj = entities.get('object', '')
        loc = entities.get('location', '')
        
        if obj and loc:
            self.memory.store_memory(obj, f"in the {loc}")
            verb = "are" if self._check_plural(obj) else "is"
            msg = f"Okay, I'll remember that your {obj} {verb} in the {loc}"
        else:
            msg = "Please tell me both the object and location"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_memory_query(self, entities):
        """Handle memory query"""
        obj = entities.get('object', '')
        
        if obj:
            info = self.memory.query_memory(obj)
            if info:
                verb = "are" if self._check_plural(obj) else "is"
                pronoun = "them" if self._check_plural(obj) else "it"
                msg = f"Your {obj} {verb} {info['note']}. I saw {pronoun} {info['time_ago']}"
            else:
                msg = f"Sorry, I don't remember seeing your {obj}"
        else:
            msg = "What object are you looking for?"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_reminder_create(self, entities):
        """Handle reminder creation with fragment buffering support"""
        task = entities.get('task', '')
        time_str = entities.get('relative', '') or entities.get('time', '')
        
        # Fragment buffering: handle incomplete commands
        # Clean up expired pending (8 second window)
        if self._pending_reminder and (time.time() - self._pending_reminder.get('ts', 0)) > 8.0:
            self._pending_reminder = None
        
        # If we have a pending base and now received a time, combine them
        if self._pending_reminder and time_str and not task:
            task = self._pending_reminder.get('task', '')
            self._pending_reminder = None  # Clear buffer after use
        
        # If task but no time, buffer it
        if task and not time_str:
            self._pending_reminder = {
                'ts': time.time(),
                'task': task
            }
            logger.debug(f"Buffering incomplete reminder: {task}")
            self._add_message(f"📝 Buffering: '{task}' (waiting for time...)", 'system')
            # Don't respond - wait for time fragment
            return
        
        # Full command: create reminder
        if task and time_str:
            reminder = self.reminders.create_reminder(task, time_str)
            if reminder:
                msg = f"Okay, I'll remind you to {task} {time_str}"
                # Update reminder display immediately
                self._update_reminder_display()
                self._pending_reminder = None  # Clear any pending buffer
            else:
                msg = "Sorry, I couldn't create that reminder"
        else:
            # Only prompt if nothing is pending
            if not self._pending_reminder:
                msg = "Please tell me what to remind you about and when"
            else:
                return  # Silent while waiting
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_reminder_list(self):
        """Handle list reminders"""
        reminders = self.reminders.list_reminders()
        if reminders:
            msg = f"You have {len(reminders)} reminders: "
            for r in reminders[:3]:
                due_in = int((r.due_time - time.time()) / 60)
                if due_in < 0:
                    msg += f"{r.task} overdue by {abs(due_in)} minutes. "
                else:
                    msg += f"{r.task} in {due_in} minutes. "
        else:
            msg = "You have no active reminders"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_translation(self, text):
        """Handle translation"""
        import re
        text_to_translate = text.replace('translate', '').replace(':', '').strip()
        
        if text_to_translate:
            has_hindi = bool(re.search(r'[\u0900-\u097F]', text_to_translate))
            source_lang = 'hi' if has_hindi else 'en'
            target_lang = 'en' if has_hindi else 'hi'
            
            translated, backend = self.translator.translate(text_to_translate, source_lang, target_lang)
            
            if translated:
                if target_lang == 'hi':
                    translated = self._simplify_hindi(translated)
                
                self._add_message(f"   Translation ({source_lang}→{target_lang})", 'system')
                self._add_message(f"🤖 ASSISTANT: {translated}", 'assistant')
                if not self.muted:
                    self.tts.speak(translated, wait=False)
            else:
                msg = "Translation failed"
                self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
                if not self.muted:
                    self.tts.speak(msg, wait=False)
        else:
            msg = "Please tell me what to translate"
            self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
            if not self.muted:
                self.tts.speak(msg, wait=False)
    
    def _handle_exit(self):
        """Handle exit command"""
        msg = "Goodbye!"
        self._add_message(f"🤖 ASSISTANT: {msg}", 'system')
        if not self.muted:
            self.tts.speak(msg, wait=True)
        self.running = False
        self.root.quit()
    
    def _handle_reminder_notification(self, reminder):
        """Handle reminder notifications"""
        # Safety check: conversation widget might not be initialized yet
        if self.conversation is None:
            return
            
        msg = f"⏰ REMINDER: {reminder.task}"
        self._add_message(msg, 'reminder')
        if not self.muted:
            self.tts.speak(f"Reminder: {reminder.task}", wait=False)
        self.reminder_status.config(fg='#FF6B6B')
        self.root.after(2000, lambda: self.reminder_status.config(fg='#FFB74D'))
    
    def _manual_detect(self):
        """Manual detect button"""
        threading.Thread(target=self._handle_detection, daemon=True).start()
    
    def _manual_ocr(self):
        """Manual OCR button"""
        threading.Thread(target=self._handle_ocr, daemon=True).start()
    
    def _toggle_mute(self):
        """Toggle mute"""
        self.muted = not self.muted
        status = "muted" if self.muted else "unmuted"
        self._add_message(f"🔇 Audio {status}", 'system')
    
    def _add_message(self, text, tag='system'):
        """Add message to conversation"""
        # Safety check: conversation widget might not be initialized yet
        if self.conversation is None:
            return
        self.conversation.insert(tk.END, text + '\n', tag)
        self.conversation.see(tk.END)
    
    def _update_status(self):
        """Update status and reminder display"""
        self._update_reminder_display()
        self.root.after(5000, self._update_status)
    
    def _update_reminder_display(self):
        """Update reminder count in status bar"""
        reminders = self.reminders.list_reminders()
        count = len(reminders) if reminders else 0
        self.reminder_status.config(text=f"⏰ Reminders: {count}")
    
    def _simplify_hindi(self, text: str) -> str:
        """Simplify Hindi"""
        replacements = {
            'यथाशीघ्र': 'जल्दी',
            'क्रियान्वित': 'चलाना',
            'अनुस्मारक': 'रिमाइंडर',
            'परीक्षण': 'टेस्ट',
            'आपका': 'तुम्हारा',
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
    
    def _check_plural(self, word: str) -> bool:
        """Check if plural"""
        plurals = ['keys', 'glasses', 'shoes', 'socks', 'gloves', 'headphones']
        return word.lower() in plurals or (word.lower().endswith('s') and len(word) > 3)
    
    def run(self):
        """Run the GUI"""
        logger.info("Starting Voice GUI...")
        self.root.mainloop()
    
    def cleanup(self):
        """Cleanup"""
        logger.info("Cleaning up...")
        self.running = False
        self.reminders.cleanup()
        self.memory.cleanup()
        self.detector.cleanup()
        self.ocr.cleanup()
        self.stt.cleanup()
        self.tts.cleanup()
        self.nlp.cleanup()
        self.translator.cleanup()


if __name__ == "__main__":
    try:
        app = VoiceGUI()
        app.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if 'app' in locals():
            app.cleanup()
