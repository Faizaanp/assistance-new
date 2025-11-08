"""
GUI Demo Mode - Blind Assistant with Visual Interface
Shows conversation, camera feed, and status in a window
"""

import logging
import tkinter as tk
from tkinter import scrolledtext, ttk
import threading
import time
import cv2
from PIL import Image, ImageTk
from pathlib import Path

# Import all modules
from src.stt.hybrid_stt import HybridSTT
from src.tts.hybrid_tts import HybridTTS
from src.vision.hybrid_detector import HybridObjectDetection
from src.vision.hybrid_ocr import HybridOCR
from src.nlp.hybrid_processor import HybridNLP
from src.translation.hybrid_translator import HybridTranslator
from src.memory.memory_manager import MemoryManager
from src.reminders.reminder_manager import ReminderManager

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/gui_demo.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class GUIDemo:
    def __init__(self):
        """Initialize GUI Demo"""
        logger.info("Initializing GUI Demo...")
        
        # Create main window
        self.root = tk.Tk()
        self.root.title("Blind Assistant - GUI Demo")
        self.root.geometry("1200x700")
        self.root.configure(bg='#2b2b2b')
        
        # Initialize modules
        self._init_modules()
        
        # Setup GUI components
        self._setup_gui()
        
        # Camera state
        self.camera = None
        self.camera_running = False
        self.current_frame = None
        
        # Start camera feed
        self._start_camera()
        
        logger.info("GUI Demo ready!")
    
    def _init_modules(self):
        """Initialize all AI modules"""
        # Load config from file
        import yaml
        try:
            with open('config/config.yaml', 'r') as f:
                config = yaml.safe_load(f)
        except:
            config = {}
        
        self.config = config
        self.nlp = HybridNLP(config)
        self.tts = HybridTTS(config)
        self.memory = MemoryManager(config)
        self.reminders = ReminderManager(config)
        self.translator = HybridTranslator(config)
        self.detector = HybridObjectDetection(config)
        self.ocr = HybridOCR(config)
    
    def _setup_gui(self):
        """Setup GUI layout"""
        # Left panel - Camera feed
        left_frame = tk.Frame(self.root, bg='#2b2b2b')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=10, pady=10)
        
        # Camera label
        camera_label = tk.Label(left_frame, text="Camera Feed", 
                               bg='#2b2b2b', fg='white', font=('Arial', 12, 'bold'))
        camera_label.pack(pady=(0, 5))
        
        # Camera display
        self.camera_canvas = tk.Canvas(left_frame, width=480, height=360, 
                                       bg='black', highlightthickness=2, 
                                       highlightbackground='#4a4a4a')
        self.camera_canvas.pack()
        
        # Camera status
        self.camera_status = tk.Label(left_frame, text="● Camera: Initializing...", 
                                     bg='#2b2b2b', fg='yellow', font=('Arial', 10))
        self.camera_status.pack(pady=(5, 0))
        
        # Action buttons
        btn_frame = tk.Frame(left_frame, bg='#2b2b2b')
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="Detect Objects", command=self._detect_objects,
                 bg='#4CAF50', fg='white', font=('Arial', 10, 'bold'),
                 padx=10, pady=5).pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="Read Text (OCR)", command=self._read_text,
                 bg='#2196F3', fg='white', font=('Arial', 10, 'bold'),
                 padx=10, pady=5).pack(side=tk.LEFT, padx=5)
        
        # Right panel - Conversation
        right_frame = tk.Frame(self.root, bg='#2b2b2b')
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title = tk.Label(right_frame, text="🤖 Blind Assistant", 
                        bg='#2b2b2b', fg='white', font=('Arial', 16, 'bold'))
        title.pack(pady=(0, 10))
        
        # Status bar
        status_frame = tk.Frame(right_frame, bg='#3a3a3a', relief=tk.RAISED, bd=2)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.reminder_status = tk.Label(status_frame, text="⏰ Reminders: 0 active", 
                                       bg='#3a3a3a', fg='#90EE90', font=('Arial', 9))
        self.reminder_status.pack(side=tk.LEFT, padx=10, pady=5)
        
        self.memory_status = tk.Label(status_frame, text="🧠 Memory: 0 objects", 
                                     bg='#3a3a3a', fg='#87CEEB', font=('Arial', 9))
        self.memory_status.pack(side=tk.LEFT, padx=10, pady=5)
        
        # Conversation display
        conv_label = tk.Label(right_frame, text="Conversation", 
                            bg='#2b2b2b', fg='white', font=('Arial', 11, 'bold'))
        conv_label.pack(anchor=tk.W)
        
        self.conversation = scrolledtext.ScrolledText(
            right_frame, wrap=tk.WORD, bg='#1e1e1e', fg='white',
            font=('Consolas', 10), relief=tk.FLAT, padx=10, pady=10
        )
        self.conversation.pack(fill=tk.BOTH, expand=True, pady=(5, 10))
        
        # Configure text tags for colors
        self.conversation.tag_config('user', foreground='#4FC3F7')
        self.conversation.tag_config('assistant', foreground='#81C784')
        self.conversation.tag_config('system', foreground='#FFB74D')
        self.conversation.tag_config('reminder', foreground='#FF6B6B')
        self.conversation.tag_config('intent', foreground='#BA68C8')
        
        # Input area
        input_frame = tk.Frame(right_frame, bg='#2b2b2b')
        input_frame.pack(fill=tk.X)
        
        tk.Label(input_frame, text="Command:", bg='#2b2b2b', fg='white',
                font=('Arial', 10)).pack(side=tk.LEFT, padx=(0, 5))
        
        self.input_field = tk.Entry(input_frame, bg='#3a3a3a', fg='white',
                                    font=('Arial', 11), relief=tk.FLAT,
                                    insertbackground='white')
        self.input_field.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)
        self.input_field.bind('<Return>', lambda e: self._process_input())
        
        tk.Button(input_frame, text="Send", command=self._process_input,
                 bg='#4CAF50', fg='white', font=('Arial', 10, 'bold'),
                 padx=20, pady=5).pack(side=tk.LEFT, padx=(10, 0))
        
        # Welcome message
        self._add_message("Welcome to Blind Assistant GUI Demo! 👋", 'system')
        self._add_message("Try commands like:", 'system')
        self._add_message("  • remember my keys on the table", 'system')
        self._add_message("  • where are my keys?", 'system')
        self._add_message("  • remind me to take medicine in 2 minutes", 'system')
        self._add_message("  • list reminders", 'system')
        self._add_message("  • translate: hello how are you", 'system')
        self._add_message("", 'system')
        
        # Setup reminder notifications (after GUI is ready)
        self.reminders.set_notification_callback(self._handle_reminder_notification)
        self.reminders.start_background_checking()
        
        # Update status
        self._update_status()
    
    def _start_camera(self):
        """Start camera feed in background thread"""
        def camera_loop():
            # Check if IP webcam is enabled
            ipcam_cfg = self.config.get('ipcam', {})
            use_ipcam = ipcam_cfg.get('enabled', False)
            
            if use_ipcam:
                # Try IP webcam
                video_url = ipcam_cfg.get('video_url', '')
                logger.info(f"Connecting to IP webcam: {video_url}")
                self.camera = cv2.VideoCapture(video_url)
            else:
                # Use local webcam
                logger.info("Using local webcam (index 0)")
                self.camera = cv2.VideoCapture(0)
            
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if self.camera.isOpened():
                self.camera_running = True
                cam_type = "IP Webcam" if use_ipcam else "Local Camera"
                self.camera_status.config(text=f"● Camera: {cam_type} Active", fg='#90EE90')
                logger.info(f"Camera opened successfully: {cam_type}")
            else:
                self.camera_status.config(text="● Camera: Failed to connect", fg='red')
                logger.error("Failed to open camera")
                return
            
            while self.camera_running:
                ret, frame = self.camera.read()
                if ret:
                    self.current_frame = frame.copy()
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Resize to fit canvas
                    frame_resized = cv2.resize(frame_rgb, (480, 360))
                    # Convert to PhotoImage
                    img = Image.fromarray(frame_resized)
                    imgtk = ImageTk.PhotoImage(image=img)
                    # Update canvas
                    self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
                    self.camera_canvas.imgtk = imgtk  # Keep reference
                else:
                    logger.warning("Failed to read frame from camera")
                    time.sleep(0.5)  # Wait before retry
                
                time.sleep(0.03)  # ~30 FPS
        
        threading.Thread(target=camera_loop, daemon=True).start()
    
    def _add_message(self, text, tag='system'):
        """Add message to conversation display"""
        self.conversation.insert(tk.END, text + '\n', tag)
        self.conversation.see(tk.END)
    
    def _update_status(self):
        """Update status indicators"""
        # Count reminders
        reminders = self.reminders.list_reminders()
        reminder_count = len(reminders) if reminders else 0
        self.reminder_status.config(text=f"⏰ Reminders: {reminder_count} active")
        
        # Count memory objects
        # We'll approximate by counting unique objects stored
        self.memory_status.config(text=f"🧠 Memory: Active")
        
        # Schedule next update
        self.root.after(5000, self._update_status)
    
    def _process_input(self):
        """Process user input"""
        command = self.input_field.get().strip()
        if not command:
            return
        
        # Clear input
        self.input_field.delete(0, tk.END)
        
        # Display user message
        self._add_message(f"👤 YOU: {command}", 'user')
        
        # Process in background thread to avoid blocking GUI
        threading.Thread(target=self._process_command, args=(command,), daemon=True).start()
    
    def _process_command(self, command: str):
        """Process command and generate response"""
        try:
            # Analyze with NLP
            result = self.nlp.process(command)
            intent = result.get('intent', 'unknown')
            entities = result.get('entities', {})
            confidence = result.get('confidence', 0.0)
            
            # Show intent
            self._add_message(f"🧠 Intent: {intent} (confidence: {confidence:.2f})", 'intent')
            
            # Route by intent
            response = None
            
            if intent == "store_memory":
                response = self._handle_store_memory(entities)
            elif intent == "query_memory":
                response = self._handle_query_memory(entities)
            elif intent == "create_reminder":
                response = self._handle_create_reminder(entities)
            elif intent == "list_reminders":
                response = self._handle_list_reminders()
            elif intent == "translate_text":
                response = self._handle_translation(command)
            else:
                response = "I understood, but that feature is not yet implemented in this demo."
            
            # Display response
            if response:
                self._add_message(f"🤖 ASSISTANT: {response}", 'assistant')
                # Speak response
                self.tts.speak(response, wait=False)
            
            # Update status
            self._update_status()
            
        except Exception as e:
            logger.error(f"Error processing command: {e}")
            self._add_message(f"❌ Error: {str(e)}", 'system')
    
    def _handle_store_memory(self, entities):
        """Handle memory storage"""
        obj = entities.get('object', '')
        loc = entities.get('location', '')
        
        if obj and loc:
            self.memory.store_memory(obj, f"in the {loc}")
            verb = "are" if self._check_plural(obj) else "is"
            return f"Okay, I'll remember that your {obj} {verb} in the {loc}"
        else:
            return "Please tell me both the object and location"
    
    def _handle_query_memory(self, entities):
        """Handle memory query"""
        obj = entities.get('object', '')
        
        if obj:
            info = self.memory.query_memory(obj)
            if info:
                verb = "are" if self._check_plural(obj) else "is"
                pronoun = "them" if self._check_plural(obj) else "it"
                return f"Your {obj} {verb} {info['note']}. I saw {pronoun} {info['time_ago']}"
            else:
                return f"Sorry, I don't remember seeing your {obj}"
        else:
            return "What object are you looking for?"
    
    def _handle_create_reminder(self, entities):
        """Handle reminder creation"""
        task = entities.get('task', '')
        time_str = entities.get('relative', '') or entities.get('time', '')
        
        if task and time_str:
            reminder = self.reminders.create_reminder(task, time_str)
            if reminder:
                return f"Okay, I'll remind you to {task} {time_str}"
            else:
                return "Sorry, I couldn't create that reminder"
        else:
            return "Please tell me what to remind you about and when"
    
    def _handle_list_reminders(self):
        """Handle list reminders"""
        reminders = self.reminders.list_reminders()
        if reminders:
            response = f"You have {len(reminders)} reminders: "
            for i, r in enumerate(reminders[:5], 1):
                due_in = int((r.due_time - time.time()) / 60)
                if due_in < 0:
                    response += f"{r.task} overdue by {abs(due_in)} minutes. "
                else:
                    response += f"{r.task} in {due_in} minutes. "
            return response
        else:
            return "You have no active reminders"
    
    def _handle_translation(self, command):
        """Handle translation"""
        text_to_translate = command.replace('translate', '').replace(':', '').strip()
        
        if text_to_translate:
            import re
            has_hindi = bool(re.search(r'[\u0900-\u097F]', text_to_translate))
            source_lang = 'hi' if has_hindi else 'en'
            target_lang = 'en' if has_hindi else 'hi'
            
            translated, backend = self.translator.translate(text_to_translate, source_lang, target_lang)
            
            if translated:
                if target_lang == 'hi':
                    translated = self._simplify_hindi(translated)
                
                # Show language info
                self._add_message(f"   Translation ({source_lang}→{target_lang})", 'system')
                return translated
            else:
                return "Translation failed"
        else:
            return "Please tell me what to translate"
    
    def _handle_reminder_notification(self, reminder):
        """Handle reminder notifications"""
        message = f"⏰ REMINDER: {reminder.task}"
        self._add_message(message, 'reminder')
        self.tts.speak(f"Reminder: {reminder.task}", wait=False)
        
        # Flash reminder status
        self.reminder_status.config(fg='#FF6B6B')
        self.root.after(2000, lambda: self.reminder_status.config(fg='#90EE90'))
    
    def _detect_objects(self):
        """Detect objects in current frame"""
        if self.current_frame is None:
            self._add_message("❌ No camera frame available", 'system')
            return
        
        self._add_message("🔍 Detecting objects...", 'system')
        
        def detect():
            results = self.detector.detect(self.current_frame)
            if results:
                # Results are DetectedObject objects, access as attributes
                objects = [f"{r.label} ({r.confidence:.0%})" for r in results[:5]]
                msg = f"I can see: {', '.join(objects)}"
                self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
                self.tts.speak(msg, wait=False)
            else:
                self._add_message("🤖 ASSISTANT: I don't see any objects", 'assistant')
        
        threading.Thread(target=detect, daemon=True).start()
    
    def _read_text(self):
        """Read text from current frame"""
        if self.current_frame is None:
            self._add_message("❌ No camera frame available", 'system')
            return
        
        self._add_message("📖 Reading text...", 'system')
        
        def read():
            results = self.ocr.recognize(self.current_frame)
            if results:
                text = self.ocr.get_full_text(results)
                if text:
                    msg = f"The text says: {text}"
                    self._add_message(f"🤖 ASSISTANT: {msg}", 'assistant')
                    self.tts.speak(msg, wait=False)
                else:
                    self._add_message("🤖 ASSISTANT: No text detected", 'assistant')
            else:
                self._add_message("🤖 ASSISTANT: No text found", 'assistant')
        
        threading.Thread(target=read, daemon=True).start()
    
    def _simplify_hindi(self, text: str) -> str:
        """Replace formal/old Hindi words with modern words"""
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
        """Check if a word is plural"""
        plurals = ['keys', 'glasses', 'shoes', 'socks', 'gloves', 'headphones', 
                   'scissors', 'pants', 'clothes', 'books', 'pens', 'papers']
        return word.lower() in plurals or (word.lower().endswith('s') and len(word) > 3)
    
    def run(self):
        """Run the GUI"""
        logger.info("Starting GUI...")
        self.root.mainloop()
    
    def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up...")
        self.camera_running = False
        if self.camera:
            self.camera.release()
        
        self.reminders.cleanup()
        self.memory.cleanup()
        self.detector.cleanup()
        self.ocr.cleanup()
        self.tts.cleanup()
        self.nlp.cleanup()
        self.translator.cleanup()


def main():
    """Main entry point"""
    try:
        demo = GUIDemo()
        demo.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}")
    finally:
        if 'demo' in locals():
            demo.cleanup()


if __name__ == "__main__":
    main()
