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
from src.stt.unified_stt import UnifiedSTT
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
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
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
        
        # DON'T start voice loop here - it will be started after GUI is shown
        # Voice loop will be started in run() method after mainloop
        
        logger.info("Voice GUI ready!")
    
    def _init_modules(self):
        """Initialize all AI modules"""
        self.stt = UnifiedSTT(self.config)
        self.stt.initialize()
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
        
        # Current time display
        self.time_display = tk.Label(status_bar, text="🕐 00:00:00", 
                                     bg='#2d2d2d', fg='#81C784', font=('Arial', 11, 'bold'))
        self.time_display.pack(side=tk.RIGHT, padx=10)
        
        # Next reminder display
        self.next_reminder_label = tk.Label(status_bar, text="", 
                                           bg='#2d2d2d', fg='#FFB74D', font=('Arial', 10))
        self.next_reminder_label.pack(side=tk.RIGHT, padx=10)
        
        self.reminder_status = tk.Label(status_bar, text="⏰ Reminders: 0", 
                                       bg='#2d2d2d', fg='#FFB74D', font=('Arial', 10))
        self.reminder_status.pack(side=tk.RIGHT, padx=10)
        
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
            # DON'T clear detections - keep them visible between detection runs
            
            # Draw detections on frame if available (persists between detections)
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
        """Auto-detect objects with smart proximity warnings - runs in background thread"""
        try:
            results = self.detector.detect(frame)
            
            # Store detections for drawing on camera feed
            self.latest_detections = results
            
            # Filter by minimum confidence threshold (50% like smart_assistant)
            min_confidence = 0.5
            filtered_results = [r for r in results if r.confidence >= min_confidence]
            
            if filtered_results:
                now = time.time()
                
                # Get distance thresholds from config
                warning_distance = self.config.get('detection', {}).get('warning_distance', 1.5)
                announce_distance = self.config.get('detection', {}).get('announce_distance', 2.0)
                
                # Check for proximity warnings (objects < warning_distance)
                close_objects = [r for r in filtered_results if r.distance_estimate < warning_distance]
                
                if close_objects:
                    # Handle proximity warnings with smart duplicate prevention
                    closest = min(close_objects, key=lambda r: r.distance_estimate)
                    distance = closest.distance_estimate
                    
                    # Check if we should announce this warning
                    should_warn = False
                    last_warning = getattr(self, '_last_proximity_warning', None)
                    
                    if last_warning is None:
                        # First warning - always announce
                        should_warn = True
                    else:
                        last_label, last_distance, last_time = last_warning
                        time_since = now - last_time
                        
                        # Only warn if:
                        # 1. Different object, OR
                        # 2. Object got significantly closer (>0.2m difference), OR
                        # 3. Enough time passed (10 seconds)
                        if (closest.label != last_label or 
                            distance < (last_distance - 0.2) or 
                            time_since > 10.0):
                            should_warn = True
                    
                    if should_warn and not self.muted:
                        warning_msg = f"Warning: {closest.label} too close, {distance} meters"
                        logger.warning(warning_msg)
                        # Announce object name without distance
                        self.tts.speak(f"{closest.label} close", wait=False)
                        self._last_proximity_warning = (closest.label, distance, now)
                        return  # Don't do normal announcement if we warned
                
                # Normal object detection announcement (only if > announce_distance)
                far_objects = [r for r in filtered_results if r.distance_estimate >= announce_distance]
                
                if far_objects:
                    # Get summary with positions for announcement
                    summary = self.detector.get_summary(far_objects[:3])  # Top 3 far objects
                    
                    # Track top object for change detection
                    top_object = far_objects[0].label
                    
                    # Check cooldown to prevent repeated announcements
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
                    # All objects are between 1.5m and 2m - don't announce
                    if self.last_detection_text != "":
                        self.last_detection_text = ""
            else:
                # Don't announce "no objects" - it's annoying
                if self.last_detection_text != "":
                    self.last_detection_text = ""
                    logger.info("Auto-detection: No objects detected (below 50% confidence)")
        except Exception as e:
            logger.error(f"Auto-detection error: {e}")
    
    def _start_voice_loop(self):
        """Start continuous voice recognition (no blocking)"""
        self._add_message("🎤 Voice recognition started (continuous streaming). Say 'exit' to quit.", 'system')
        self._add_message("", 'system')
        
        # Callback for speech results
        def on_speech_result(result):
            """Handle speech recognition results from continuous stream (runs in background thread)"""
            if not self.running:
                return
            
            try:
                # IMPORTANT: Schedule GUI updates in main thread using root.after()
                # Tkinter widgets can only be safely updated from the main thread
                
                if result.is_final:
                    # Final result - process command
                    text = result.text.strip()
                    
                    if text:
                        # Schedule GUI updates in main thread
                        def update_gui_start():
                            self.status_label.config(text="● Processing...", fg='#4FC3F7')
                            self.listen_btn.config(text="⚙️ Processing...", bg='#2196F3')
                            self._add_message(f"👤 YOU: {text}", 'user')
                            logger.info(f"Recognized (vosk-stream): {text}")
                        
                        def process_in_background():
                            # Process command in background thread (non-blocking)
                            try:
                                self._process_voice_command(text)
                            finally:
                                # Restore listening status
                                def update_gui_done():
                                    self.status_label.config(text="● Listening...", fg='#90EE90')
                                    self.listen_btn.config(text="🎤 LISTENING", bg='#4CAF50')
                                self.root.after(0, update_gui_done)
                        
                        # Update GUI in main thread, then process in background
                        self.root.after(0, update_gui_start)
                        threading.Thread(target=process_in_background, daemon=True).start()
                else:
                    # Partial result - show in status
                    partial_text = result.text.strip()
                    if partial_text:
                        # Schedule GUI update in main thread
                        def update_partial():
                            self.status_label.config(text=f"● Hearing: {partial_text[:30]}...", fg='#FFEB3B')
                            self.listen_btn.config(text="🎤 LISTENING...", bg='#FF9800')
                        
                        self.root.after(0, update_partial)
            
            except Exception as e:
                logger.error(f"Speech result callback error: {e}")
                # Schedule error message in main thread
                self.root.after(0, lambda: self._add_message(f"❌ Error: {str(e)}", 'system'))
        
        # Start continuous listening with callback
        self.stt.start_continuous_listening(on_speech_result)
        
        # Update initial status
        self.status_label.config(text="● Listening...", fg='#90EE90')
        self.listen_btn.config(text="🎤 LISTENING", bg='#4CAF50')
    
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
            elif intent == Intent.ACKNOWLEDGE_REMINDER.value:
                self._handle_reminder_acknowledge()
            elif intent == Intent.DELETE_REMINDER.value:
                self._handle_reminder_delete(entities)
            elif intent == Intent.TRANSLATE_TEXT.value:
                self._handle_translation(text)
            elif intent == Intent.EXIT_APP.value:
                self._handle_exit()
            elif intent == Intent.MUTE.value:
                self._toggle_mute()
            elif intent == Intent.HELP.value:
                self._handle_help()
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
        """Handle reminder creation with fragment buffering support and recurring reminders"""
        task = entities.get('task', '')
        time_str = entities.get('relative', '') or entities.get('time', '')
        recurring = entities.get('recurring', False)
        recurring_time = entities.get('recurring_time', None)
        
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
            # Pass recurring info to reminder manager
            reminder = self.reminders.create_reminder(
                task, 
                time_str, 
                recurring=recurring, 
                recurring_time=recurring_time
            )
            
            if reminder:
                if recurring:
                    msg = f"Okay, I'll remind you to {task} daily at {recurring_time}"
                else:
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
    
    def _handle_reminder_acknowledge(self):
        """Handle reminder acknowledgment (stop/dismiss current reminder)"""
        # Get the most recent overdue reminder (the one currently ringing)
        reminders = self.reminders.list_reminders()
        overdue = [r for r in reminders if r.due_time <= time.time()]
        
        if overdue:
            # Acknowledge the most overdue one (will reschedule if recurring, delete if one-time)
            most_overdue = min(overdue, key=lambda r: r.due_time)
            
            # Check if it's recurring before acknowledging
            is_recurring = most_overdue.recurring
            task_name = most_overdue.task
            
            success = self.reminders.acknowledge_reminder(most_overdue.id)
            
            if success:
                if is_recurring:
                    msg = f"Okay, I've rescheduled the daily reminder: {task_name}"
                else:
                    msg = f"Okay, I've dismissed the reminder: {task_name}"
                self._update_reminder_display()
            else:
                msg = "Failed to dismiss reminder"
        else:
            msg = "There are no active reminders to dismiss"
        
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
    def _handle_reminder_delete(self, entities):
        """Handle reminder deletion - delete all or specific reminder"""
        task_keyword = entities.get('task', '').lower()
        
        # Check for "all" or "clear" keywords
        if any(word in task_keyword for word in ['all', 'everything', 'clear']):
            # Delete all reminders
            reminders = self.reminders.list_reminders()
            count = len(reminders)
            
            if count > 0:
                for r in reminders:
                    self.reminders.delete_reminder(r.id)
                msg = f"Okay, I've deleted all {count} reminders"
                self._update_reminder_display()
            else:
                msg = "You have no reminders to delete"
        elif task_keyword:
            # Delete reminder matching task keyword
            reminders = self.reminders.list_reminders()
            matching = [r for r in reminders if task_keyword in r.task.lower()]
            
            if matching:
                # Delete the first matching reminder
                success = self.reminders.delete_reminder(matching[0].id)
                if success:
                    msg = f"Okay, I've deleted the reminder: {matching[0].task}"
                    self._update_reminder_display()
                else:
                    msg = "Failed to delete reminder"
            else:
                msg = f"I couldn't find a reminder matching '{task_keyword}'"
        else:
            msg = "Please specify which reminder to delete, or say 'delete all reminders'"
        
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
    
    def _handle_help(self):
        """Handle help command - list available commands"""
        msg = ("Available commands: What's in front of me? Read it. "
               "Remember my keys on the table. Where are my keys? "
               "Remind me to take medicine in 5 minutes. List reminders. "
               "Delete reminder. Stop. Translate. Exit.")
        self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
        if not self.muted:
            self.tts.speak(msg, wait=False)
    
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
        """Add message to conversation (thread-safe)"""
        def update_gui():
            # Safety check: conversation widget might not be initialized yet
            if self.conversation is None:
                return
            self.conversation.insert(tk.END, text + '\n', tag)
            self.conversation.see(tk.END)
        
        # Check if we're in the main thread
        if threading.current_thread() is threading.main_thread():
            update_gui()
        else:
            # Schedule in main thread
            self.root.after(0, update_gui)
    
    def _update_status(self):
        """Update status, time, and reminder display"""
        import datetime
        
        # Update current time
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        self.time_display.config(text=f"🕐 {current_time}")
        
        # Update reminder display
        self._update_reminder_display()
        
        # Schedule next update (1 second for clock)
        self.root.after(1000, self._update_status)
    
    def _update_reminder_display(self):
        """Update reminder count and next reminder in status bar"""
        reminders = self.reminders.list_reminders()
        count = len(reminders) if reminders else 0
        self.reminder_status.config(text=f"⏰ Reminders: {count}")
        
        # Show next upcoming reminder
        if reminders:
            # Sort by due time to get next one
            next_reminder = min(reminders, key=lambda r: r.due_time)
            seconds_left = next_reminder.due_time - time.time()
            minutes_left = int(seconds_left / 60)
            
            if seconds_left < 0:
                # Show how overdue
                minutes_overdue = abs(minutes_left)
                next_text = f"📍 Next: {next_reminder.task[:20]}... (Overdue {minutes_overdue}m)"
                self.next_reminder_label.config(fg='#FF6B6B')  # Red for overdue
            elif minutes_left < 1:
                # Less than 1 minute - show seconds
                secs = max(0, int(seconds_left))
                next_text = f"📍 Next: {next_reminder.task[:20]}... ({secs}s)"
                self.next_reminder_label.config(fg='#FF9800')  # Orange for imminent
            elif minutes_left < 60:
                # Less than 1 hour - show minutes
                next_text = f"📍 Next: {next_reminder.task[:20]}... ({minutes_left}m)"
                self.next_reminder_label.config(fg='#FFB74D')  # Yellow for upcoming
            else:
                # 1+ hours - show hours and minutes
                hours = minutes_left // 60
                mins = minutes_left % 60
                next_text = f"📍 Next: {next_reminder.task[:20]}... ({hours}h {mins}m)"
                self.next_reminder_label.config(fg='#FFB74D')  # Yellow for upcoming
            
            self.next_reminder_label.config(text=next_text)
        else:
            self.next_reminder_label.config(text="")
    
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
        
        # Start voice listening after GUI is shown (500ms delay)
        self.root.after(500, self._start_voice_loop)
        
        # Start the GUI event loop
        self.root.mainloop()
    
    def _on_closing(self):
        """Handle window close event"""
        logger.info("Window closing, cleaning up...")
        self.cleanup()
        self.root.destroy()
    
    def cleanup(self):
        """Cleanup"""
        logger.info("Cleaning up...")
        self.running = False
        
        # Stop voice listening
        try:
            self.stt.stop_listening()
        except:
            pass
        
        # Cleanup modules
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
