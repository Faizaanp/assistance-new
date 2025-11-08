"""
Blind Assistant - Main Application
Online-first hybrid blind assistant with complete feature set
"""

import logging
import time
import yaml
import cv2
from pathlib import Path
import signal
import sys
from typing import Optional

# Import all modules
from src.stt.hybrid_stt import HybridSTT
from src.tts.hybrid_tts import HybridTTS
from src.vision.hybrid_detector import HybridObjectDetection
from src.vision.hybrid_ocr import HybridOCR
from src.nlp.hybrid_processor import HybridNLP, CommandCategory, Intent
from src.translation.hybrid_translator import HybridTranslator
from src.memory.memory_manager import MemoryManager
from src.reminders.reminder_manager import ReminderManager
from src.ipcam.stream_handler import IPWebcamHandler
from src.navigation.depth_estimator import DepthEstimator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/blind_assistant.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class BlindAssistant:
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Initialize Blind Assistant
        
        Args:
            config_path: Path to configuration file
        """
        logger.info("=" * 60)
        logger.info("Blind Assistant - Online-First Hybrid System")
        logger.info("=" * 60)
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize modules
        logger.info("Initializing modules...")
        
        # Core modules
        self.stt = HybridSTT(self.config)
        self.tts = HybridTTS(self.config)
        self.nlp = HybridNLP(self.config)
        
        # Vision modules
        self.detector = HybridObjectDetection(self.config)
        self.ocr = HybridOCR(self.config)
        
        # Intelligence modules
        self.memory = MemoryManager(self.config)
        self.reminders = ReminderManager(self.config)
        self.translator = HybridTranslator(self.config)
        
        # Camera and navigation
        self.webcam = IPWebcamHandler(self.config)
        self.depth = DepthEstimator(self.config)
        
        # State
        self.running = False
        self.current_language = self.config.get('language', {}).get('primary', 'en')
        self.muted = False
        self.last_frame = None
        
        # Setup reminder notifications
        self.reminders.set_notification_callback(self._handle_reminder_notification)
        
        # Pending reminder fragment buffer for multi-turn commands
        self._pending_reminder: Optional[dict] = None
        
        logger.info("All modules initialized successfully")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            logger.info("Using default configuration")
            return {}
    
    def _handle_reminder_notification(self, reminder):
        """Handle reminder notifications"""
        logger.info(f"REMINDER: {reminder.task}")
        
        if not self.muted:
            # Speak reminder
            message = f"Reminder: {reminder.task}"
            if reminder.repeat_count > 1:
                message += f". This is repeat number {reminder.repeat_count}"
            
            self.tts.speak(message, wait=False)
    
    def start(self):
        """Start the blind assistant"""
        logger.info("Starting Blind Assistant...")
        
        # Create necessary directories
        Path('logs').mkdir(exist_ok=True)
        Path('data').mkdir(exist_ok=True)
        Path('cache').mkdir(exist_ok=True)
        
        # Start background services
        self.reminders.start_background_checking()
        
        # Try to connect to webcam
        use_webcam = self.config.get('ipcam', {}).get('enabled', False)
        if use_webcam:
            if self.webcam.connect():
                logger.info("Connected to IP webcam")
            else:
                logger.warning("Failed to connect to IP webcam, using local camera")
                use_webcam = False
        
        # Welcome message
        welcome = "Blind Assistant is ready. I'm listening for your commands."
        logger.info(welcome)
        self.tts.speak(welcome, wait=True)
        
        self.running = True
        
        # Main loop
        try:
            self._main_loop()
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
        finally:
            self.stop()
    
    def _main_loop(self):
        """Main processing loop"""
        logger.info("Entering main loop...")
        
        while self.running:
            try:
                # Listen for command
                logger.info("Listening...")
                if not self.muted:
                    self.tts.speak("Listening", wait=False)
                
                text, backend = self.stt.listen_and_recognize(timeout=10)
                
                if not text:
                    continue
                
                logger.info(f"Recognized ({backend}): {text}")
                
                # Process command
                self._process_command(text)
                
            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                if not self.muted:
                    self.tts.speak("Sorry, I encountered an error", wait=False)
                time.sleep(1)
    
    def _process_command(self, text: str):
        """Process natural language command"""
        # Parse command with NLP
        result = self.nlp.process(text)
        
        category = result['category']
        intent = result['intent']
        entities = result['entities']
        
        logger.info(f"Intent: {intent}, Category: {category}")
        
        # Route to appropriate handler
        if category == CommandCategory.DETECTION.value:
            self._handle_detection(intent, entities)
        
        elif category == CommandCategory.MEMORY.value:
            self._handle_memory(intent, entities)
        
        elif category == CommandCategory.REMINDER.value:
            self._handle_reminder(intent, entities)
        
        elif category == CommandCategory.OCR.value:
            self._handle_ocr(intent, entities)
        
        elif category == CommandCategory.NAVIGATION.value:
            self._handle_navigation(intent, entities)
        
        elif category == CommandCategory.TRANSLATION.value:
            self._handle_translation(intent, entities, text)
        
        elif category == CommandCategory.SYSTEM.value:
            self._handle_system(intent, entities)
        
        else:
            response = "I didn't understand that command. Try asking 'what's in front of me' or 'remind me to take medicine'"
            self.tts.speak(response, wait=False)
    
    def _handle_detection(self, intent: str, entities: dict):
        """Handle object detection commands"""
        # Get current frame
        frame = self._get_frame()
        if frame is None:
            self.tts.speak("No camera feed available", wait=False)
            return
        
        # Detect objects
        detections = self.detector.detect(frame)
        
        if not detections:
            self.tts.speak("I don't see any objects", wait=False)
            return
        
        # Generate summary based on intent
        if intent == Intent.DETECT_DANGER.value:
            dangers = self.detector.get_danger_objects(detections)
            if dangers:
                msg = f"Warning! I see {len(dangers)} danger objects: "
                msg += ", ".join([d.label for d in dangers])
                self.tts.speak(msg, wait=False)
            else:
                self.tts.speak("No immediate dangers detected", wait=False)
        
        elif intent == Intent.DETECT_PEOPLE.value:
            people = [d for d in detections if d.label == 'person']
            if people:
                self.tts.speak(f"I see {len(people)} people", wait=False)
            else:
                self.tts.speak("I don't see any people", wait=False)
        
        else:
            # General detection summary
            summary = self.detector.get_summary(detections)
            self.tts.speak(f"I see: {summary}", wait=False)
    
    def _handle_memory(self, intent: str, entities: dict):
        """Handle memory commands"""
        if intent == Intent.STORE_MEMORY.value:
            obj = entities.get('object', '')
            loc = entities.get('location', '')
            
            if obj and loc:
                success = self.memory.store_memory(obj, f"in the {loc}")
                if success:
                    # Use correct grammar (is/are)
                    verb = "are" if self._check_plural(obj) else "is"
                    self.tts.speak(f"Okay, I'll remember that your {obj} {verb} in the {loc}", wait=False)
                else:
                    self.tts.speak("Sorry, I couldn't save that memory", wait=False)
            else:
                self.tts.speak("Please tell me both the object and location", wait=False)
        
        elif intent == Intent.QUERY_MEMORY.value:
            obj = entities.get('object', '')
            
            if obj:
                info = self.memory.query_memory(obj)
                if info:
                    # Use correct grammar (is/are, it/them)
                    verb = "are" if self._check_plural(obj) else "is"
                    pronoun = "them" if self._check_plural(obj) else "it"
                    msg = f"Your {obj} {verb} {info['note']}. I saw {pronoun} {info['time_ago']}"
                    self.tts.speak(msg, wait=False)
                else:
                    self.tts.speak(f"Sorry, I don't remember seeing your {obj}", wait=False)
            else:
                self.tts.speak("What object are you looking for?", wait=False)
        
        elif intent == Intent.LIST_ROOM.value:
            room = entities.get('room', '')
            
            if room:
                objects = self.memory.list_objects_in_room(room)
                if objects:
                    msg = f"In the {room}, I remember: {', '.join(objects)}"
                    self.tts.speak(msg, wait=False)
                else:
                    self.tts.speak(f"I don't have any memories about the {room}", wait=False)
            else:
                self.tts.speak("Which room do you want to know about?", wait=False)
    
    def _handle_reminder(self, intent: str, entities: dict):
        """Handle reminder commands with fragment buffering support"""
        if intent == Intent.CREATE_REMINDER.value:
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
                # Don't respond - wait for time fragment
                return
            
            # Full command: create reminder
            if task and time_str:
                reminder = self.reminders.create_reminder(task, time_str)
                if reminder:
                    self.tts.speak(f"Okay, I'll remind you to {task} {time_str}", wait=False)
                    self._pending_reminder = None  # Clear any pending buffer
                else:
                    self.tts.speak("Sorry, I couldn't create that reminder", wait=False)
            else:
                # Only prompt if nothing is pending
                if not self._pending_reminder:
                    self.tts.speak("Please tell me what to remind you about and when", wait=False)
        
        elif intent == Intent.LIST_REMINDERS.value:
            reminders = self.reminders.list_reminders()
            if reminders:
                msg = f"You have {len(reminders)} reminders: "
                for i, r in enumerate(reminders[:3], 1):
                    due_in = int((r.due_time - time.time()) / 60)
                    # Handle overdue reminders
                    if due_in < 0:
                        msg += f"{r.task} overdue by {abs(due_in)} minutes. "
                    else:
                        msg += f"{r.task} in {due_in} minutes. "
                self.tts.speak(msg, wait=False)
            else:
                self.tts.speak("You have no active reminders", wait=False)
        
        elif intent == Intent.ACKNOWLEDGE_REMINDER.value:
            if self.reminders.acknowledge_reminder():
                self.tts.speak("Reminder acknowledged", wait=False)
            else:
                self.tts.speak("No reminder to acknowledge", wait=False)
    
    def _handle_ocr(self, intent: str, entities: dict):
        """Handle OCR commands"""
        # Get current frame
        frame = self._get_frame()
        if frame is None:
            self.tts.speak("No camera feed available", wait=False)
            return
        
        self.tts.speak("Reading text, please hold still", wait=False)
        
        # Perform OCR (use cloud for better accuracy)
        results = self.ocr.recognize(frame, force_cloud=True)
        
        if results:
            text = self.ocr.get_full_text(results)
            if text:
                self.tts.speak(f"The text says: {text}", wait=False)
            else:
                self.tts.speak("I couldn't read any text", wait=False)
        else:
            self.tts.speak("No text detected", wait=False)
    
    def _handle_navigation(self, intent: str, entities: dict):
        """Handle navigation commands"""
        if not self.depth.enabled:
            self.tts.speak("Navigation features are not enabled", wait=False)
            return
        
        # Get stereo frames
        left, right = self.webcam.get_stereo_frames()
        
        if left is None or right is None:
            self.tts.speak("Stereo camera required for navigation", wait=False)
            return
        
        # Estimate depth
        depth_map = self.depth.estimate_depth_stereo(left, right)
        
        if depth_map is None:
            self.tts.speak("Could not estimate depth", wait=False)
            return
        
        if intent == Intent.CHECK_OBSTACLES.value:
            obstacles = self.depth.detect_obstacles(depth_map)
            if obstacles:
                closest = obstacles[0]
                self.tts.speak(f"Yes, obstacle at {closest[2]:.1f} meters", wait=False)
            else:
                self.tts.speak("No obstacles detected", wait=False)
        
        elif intent == Intent.GET_DISTANCE.value:
            closest = self.depth.get_closest_obstacle(depth_map)
            if closest:
                self.tts.speak(f"Closest obstacle is {closest[2]:.1f} meters away", wait=False)
            else:
                self.tts.speak("No obstacles within range", wait=False)
        
        elif intent == Intent.GUIDE_FORWARD.value:
            guidance = self.depth.generate_guidance(depth_map)
            self.tts.speak(guidance, wait=False)
    
    def _handle_translation(self, intent: str, entities: dict, original_text: str):
        """Handle translation commands"""
        # Extract text to translate (remove "translate" keyword)
        text_to_translate = original_text.replace('translate', '').replace(':', '').strip()
        
        if text_to_translate:
            # Simple language detection: check for Hindi characters
            import re
            has_hindi = bool(re.search(r'[\u0900-\u097F]', text_to_translate))
            source_lang = 'hi' if has_hindi else 'en'
            target_lang = 'en' if has_hindi else 'hi'
            
            # Translate
            translated, backend = self.translator.translate(text_to_translate, source_lang, target_lang)
            
            if translated:
                # Modernize Hindi if translating to Hindi
                if target_lang == 'hi':
                    translated = self._simplify_hindi(translated)
                
                # Speak only the translation (no language arrows)
                self.tts.speak(translated, wait=False)
                logger.info(f"Translation ({source_lang}→{target_lang}): {translated}")
            else:
                self.tts.speak("Translation failed", wait=False)
        else:
            self.tts.speak("Please tell me what to translate", wait=False)
    
    def _handle_system(self, intent: str, entities: dict):
        """Handle system commands"""
        if intent == Intent.SWITCH_LANGUAGE.value:
            new_lang = entities.get('language', '')
            
            if new_lang:
                self.current_language = new_lang
                self.stt.set_language(f"{new_lang}-IN")
                self.tts.set_language(new_lang)
                
                msg = "Language switched" if new_lang == 'en' else "भाषा बदली गई"
                self.tts.speak(msg, wait=False)
            else:
                self.tts.speak("Which language?", wait=False)
        
        elif intent == Intent.EXIT_APP.value:
            self.tts.speak("Goodbye", wait=True)
            self.running = False
        
        elif intent == Intent.MUTE.value:
            self.muted = not self.muted
            if not self.muted:
                self.tts.speak("Unmuted", wait=False)
        
        elif intent == Intent.HELP.value:
            help_msg = "You can ask me to detect objects, remember locations, set reminders, read text, or navigate"
            self.tts.speak(help_msg, wait=False)
    
    def _get_frame(self):
        """Get current video frame"""
        if self.webcam.is_connected():
            return self.webcam.get_frame()
        else:
            # Use local webcam as fallback
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                return frame if ret else None
        return None
    
    def _simplify_hindi(self, text: str) -> str:
        """Replace formal/old Hindi words with modern, commonly used words"""
        replacements = {
            'यथाशीघ्र': 'जल्दी',  # formal "as soon as possible" → casual "quickly"
            'क्रियान्वित': 'चलाना',  # formal "execute" → casual "run"
            'अनुस्मारक': 'रिमाइंडर',  # formal "reminder" → modern loanword
            'परीक्षण': 'टेस्ट',  # formal "test" → modern loanword
            'आपका': 'तुम्हारा',  # formal "your" → casual "your"
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
    
    def _check_plural(self, word: str) -> bool:
        """Check if a word is plural"""
        plurals = ['keys', 'glasses', 'shoes', 'socks', 'gloves', 'headphones', 
                   'scissors', 'pants', 'clothes', 'books', 'pens', 'papers']
        return word.lower() in plurals or (word.lower().endswith('s') and len(word) > 3)
    
    def stop(self):
        """Stop the blind assistant"""
        logger.info("Stopping Blind Assistant...")
        
        self.running = False
        
        # Cleanup modules
        self.reminders.cleanup()
        self.memory.cleanup()
        self.webcam.cleanup()
        self.depth.cleanup()
        self.detector.cleanup()
        self.ocr.cleanup()
        self.stt.cleanup()
        self.tts.cleanup()
        self.nlp.cleanup()
        self.translator.cleanup()
        
        logger.info("Blind Assistant stopped")


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print("\n\nShutting down gracefully...")
    sys.exit(0)


if __name__ == "__main__":
    # Setup signal handler
    signal.signal(signal.SIGINT, signal_handler)
    
    # Create and start assistant
    assistant = BlindAssistant()
    assistant.start()
