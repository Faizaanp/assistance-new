"""
Hybrid NLP Processor
Processes natural language commands using spaCy (local) with HuggingFace boost (cloud)
Routes commands to appropriate handlers
"""

import spacy
import logging
from typing import Dict, List, Tuple, Optional
import re
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)


class CommandCategory(Enum):
    """Command categories for routing"""
    DETECTION = "detection"
    MEMORY = "memory"
    REMINDER = "reminder"
    OCR = "ocr"
    NAVIGATION = "navigation"
    TRANSLATION = "translation"
    SYSTEM = "system"
    UNKNOWN = "unknown"


class Intent(Enum):
    """Specific intents within categories"""
    # Detection
    DETECT_OBJECTS = "detect_objects"
    DETECT_PEOPLE = "detect_people"
    DETECT_DANGER = "detect_danger"
    
    # Memory
    STORE_MEMORY = "store_memory"
    QUERY_MEMORY = "query_memory"
    LIST_ROOM = "list_room"
    
    # Reminder
    CREATE_REMINDER = "create_reminder"
    LIST_REMINDERS = "list_reminders"
    ACKNOWLEDGE_REMINDER = "acknowledge_reminder"
    DELETE_REMINDER = "delete_reminder"
    
    # OCR
    READ_TEXT = "read_text"
    
    # Navigation
    GUIDE_FORWARD = "guide_forward"
    CHECK_OBSTACLES = "check_obstacles"
    GET_DISTANCE = "get_distance"
    
    # Translation
    TRANSLATE_TEXT = "translate_text"
    
    # System
    SWITCH_LANGUAGE = "switch_language"
    EXIT_APP = "exit_app"
    MUTE = "mute"
    HELP = "help"
    
    UNKNOWN = "unknown"


class HybridNLP:
    def __init__(self, config: dict):
        """
        Initialize hybrid NLP processor
        
        Args:
            config: Configuration dict
        """
        self.config = config
        nlp_cfg = config.get('nlp', {})
        
        # Configuration
        self.mode = nlp_cfg.get('mode', 'hybrid')
        self.intent_confidence = nlp_cfg.get('local', {}).get('intent_confidence', 0.6)
        
        # spaCy model
        self.nlp = None
        self.cloud_available = False
        
        # Command patterns (Hindi + English)
        self._init_patterns()
        
        # Initialize backends
        self._init_backends()
        
        logger.info(f"HybridNLP initialized: mode={self.mode}")
    
    def _init_backends(self):
        """Initialize NLP backends"""
        # Load spaCy model
        try:
            model_name = self.config.get('nlp', {}).get('local', {}).get('model', 'en_core_web_sm')
            self.nlp = spacy.load(model_name)
            logger.info(f"spaCy model loaded: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load spaCy: {e}")
        
        # Check cloud availability
        cloud_cfg = self.config.get('nlp', {}).get('cloud', {})
        if cloud_cfg.get('enabled', False):
            self.cloud_available = self._check_cloud()
    
    def _check_cloud(self) -> bool:
        """Check if cloud NLP is available"""
        try:
            import httpx
            response = httpx.get('https://api-inference.huggingface.co', timeout=2.0)
            return response.status_code < 500
        except Exception:
            return False
    
    def _init_patterns(self):
        """Initialize command patterns for quick matching"""
        self.patterns = {
            # Detection patterns
            CommandCategory.DETECTION: [
                (r'what.*(?:see|front|ahead|around|there)', Intent.DETECT_OBJECTS),
                (r'(?:any|see).*people', Intent.DETECT_PEOPLE),
                (r'(?:danger|safe|obstacle|hazard)', Intent.DETECT_DANGER),
                (r'क्या.*(?:सामने|आगे|दिख)', Intent.DETECT_OBJECTS),  # Hindi
            ],
            
            # Memory patterns
            CommandCategory.MEMORY: [
                (r'remember.*(?:my|the)', Intent.STORE_MEMORY),
                (r'where.*(?:my|the|is|are)', Intent.QUERY_MEMORY),
                (r'what.*in.*(?:kitchen|bedroom|living room)', Intent.LIST_ROOM),
                (r'याद.*रख', Intent.STORE_MEMORY),  # Hindi: remember
                (r'कहां.*(?:है|हैं)', Intent.QUERY_MEMORY),  # Hindi: where is
            ],
            
            # Reminder patterns (order matters - more specific patterns first)
            CommandCategory.REMINDER: [
                (r'(?:delete|cancel|remove|clear).*reminder', Intent.DELETE_REMINDER),
                (r'(?:list|show|what).*reminder', Intent.LIST_REMINDERS),
                (r'(?:assistance|assistant).*stop', Intent.ACKNOWLEDGE_REMINDER),  # Wake word for acknowledgment
                (r'(?:acknowledge|stop|dismiss|okay|ok|got it).*(?:reminder)?', Intent.ACKNOWLEDGE_REMINDER),
                (r'remind.*me', Intent.CREATE_REMINDER),
                (r'याद.*दिला', Intent.CREATE_REMINDER),  # Hindi: remind
            ],
            
            # OCR patterns
            CommandCategory.OCR: [
                (r'read.*(?:it|this|that|text)', Intent.READ_TEXT),
                (r'what.*(?:say|written|text)', Intent.READ_TEXT),
                (r'पढ़', Intent.READ_TEXT),  # Hindi: read
            ],
            
            # Navigation patterns
            CommandCategory.NAVIGATION: [
                (r'guide.*(?:me|forward)', Intent.GUIDE_FORWARD),
                (r'(?:any|check).*obstacle', Intent.CHECK_OBSTACLES),
                (r'how.*(?:far|distance)', Intent.GET_DISTANCE),
                (r'मार्ग.*दिखा', Intent.GUIDE_FORWARD),  # Hindi: show path
            ],
            
            # Translation patterns
            CommandCategory.TRANSLATION: [
                (r'translate', Intent.TRANSLATE_TEXT),
                (r'(?:say|speak).*(?:hindi|english)', Intent.TRANSLATE_TEXT),
                (r'अनुवाद', Intent.TRANSLATE_TEXT),  # Hindi: translate
            ],
            
            # System patterns
            CommandCategory.SYSTEM: [
                (r'switch.*(?:hindi|english|language)', Intent.SWITCH_LANGUAGE),
                (r'(?:exit|quit|close)\s*(?:app|application|program)?', Intent.EXIT_APP),
                (r'(?:mute|quiet|silent|unmute)', Intent.MUTE),
                (r'(?:help|commands)', Intent.HELP),
                (r'(?:भाषा|बदल)', Intent.SWITCH_LANGUAGE),  # Hindi: language/change
                (r'बंद', Intent.EXIT_APP),  # Hindi: close
            ],
        }
    
    def process(self, text: str) -> Dict:
        """
        Process natural language command
        
        Args:
            text: User input text
            
        Returns:
            Dict with category, intent, entities, confidence
        """
        if not text or not text.strip():
            return self._create_result(CommandCategory.UNKNOWN, Intent.UNKNOWN)
        
        text = text.strip().lower()
        
        # Normalize common STT mishearings BEFORE processing
        text = self._normalize_stt_errors(text)
        
        # Quick pattern matching first (faster)
        category, intent = self._pattern_match(text)
        
        if intent != Intent.UNKNOWN:
            # Extract entities
            entities = self._extract_entities(text, category, intent)
            return self._create_result(category, intent, entities, confidence=0.9)
        
        # Fall back to spaCy NLP
        if self.nlp:
            return self._process_spacy(text)
        
        return self._create_result(CommandCategory.UNKNOWN, Intent.UNKNOWN)
    
    def _normalize_stt_errors(self, text: str) -> str:
        """Fix common STT mishearings"""
        # Reminder-related mishearings
        replacements = {
            r'\bher mind\b': 'remind',
            r'\bwould you mind\b': 'remind',
            r'\bthe mind\b': 'remind',
            r'\bmine me\b': 'remind me',
            r'\bhammering me\b': 'remind me',
            r'\bremind me for\b': 'remind me to',
            r'\breminder for\b': 'remind me to',
            r'\bthe me to\b': 'remind me to',
            r'\bthey\'ve made me do\b': 'remind me to',
            r'\bthey\'ve made me to\b': 'remind me to',
            # List-related
            r'\blist drama\b': 'list reminders',
            r'\blist real\b': 'list reminders',
            r'\blists reminders\b': 'list reminders',
            # Pills/bills confusion
            r'\btake bills\b': 'take pills',
            r'\btake tills\b': 'take pills',
        }
        
        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _pattern_match(self, text: str) -> Tuple[CommandCategory, Intent]:
        """Quick pattern matching using regex"""
        for category, patterns in self.patterns.items():
            for pattern, intent in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return category, intent
        
        return CommandCategory.UNKNOWN, Intent.UNKNOWN
    
    def _process_spacy(self, text: str) -> Dict:
        """Process using spaCy NLP"""
        try:
            doc = self.nlp(text)
            
            # Analyze text with spaCy
            category, intent = self._classify_intent_spacy(doc, text)
            entities = self._extract_entities_spacy(doc, category, intent)
            
            return self._create_result(category, intent, entities, confidence=0.8)
            
        except Exception as e:
            logger.error(f"spaCy processing error: {e}")
            return self._create_result(CommandCategory.UNKNOWN, Intent.UNKNOWN)
    
    def _classify_intent_spacy(self, doc, text: str = "") -> Tuple[CommandCategory, Intent]:
        """Classify intent using spaCy linguistic features"""
        # Check verbs and root
        verbs = [token.lemma_ for token in doc if token.pos_ == 'VERB']
        root = [token.lemma_ for token in doc if token.dep_ == 'ROOT']
        
        # Detection keywords
        if any(v in ['see', 'detect', 'find', 'look', 'show'] for v in verbs):
            return CommandCategory.DETECTION, Intent.DETECT_OBJECTS
        
        # Memory keywords
        if any(v in ['remember', 'store', 'save'] for v in verbs):
            return CommandCategory.MEMORY, Intent.STORE_MEMORY
        if 'where' in [token.text.lower() for token in doc]:
            return CommandCategory.MEMORY, Intent.QUERY_MEMORY
        
        # Reminder keywords
        if any(v in ['remind', 'alert', 'notify'] for v in verbs):
            return CommandCategory.REMINDER, Intent.CREATE_REMINDER
        
        # OCR keywords
        if any(v in ['read', 'scan'] for v in verbs):
            return CommandCategory.OCR, Intent.READ_TEXT
        
        # Navigation keywords
        if any(v in ['guide', 'navigate', 'walk'] for v in verbs):
            return CommandCategory.NAVIGATION, Intent.GUIDE_FORWARD
        
        # System keywords
        if any(v in ['exit', 'quit', 'close', 'stop'] for v in verbs):
            return CommandCategory.SYSTEM, Intent.EXIT_APP
        if any(v in ['switch', 'change'] for v in verbs) and 'language' in text.lower():
            return CommandCategory.SYSTEM, Intent.SWITCH_LANGUAGE
        
        return CommandCategory.UNKNOWN, Intent.UNKNOWN
    
    def _extract_entities(self, text: str, category: CommandCategory, intent: Intent) -> Dict:
        """Extract entities based on category and intent"""
        entities = {}
        
        if category == CommandCategory.MEMORY:
            if intent == Intent.STORE_MEMORY:
                # Extract object and location
                # Pattern: "remember my X on the Y"
                match = re.search(r'(?:my|the)\s+(\w+).*?(?:on|in|at|near)\s+(?:the\s+)?(.+)', text)
                if match:
                    entities['object'] = match.group(1)
                    entities['location'] = match.group(2).strip()
            
            elif intent == Intent.QUERY_MEMORY:
                # Extract object being queried
                match = re.search(r'where.*?(?:my|the)\s+(\w+)', text)
                if match:
                    entities['object'] = match.group(1)
            
            elif intent == Intent.LIST_ROOM:
                # Extract room name
                rooms = ['kitchen', 'bedroom', 'living room', 'bathroom', 'hall']
                for room in rooms:
                    if room in text:
                        entities['room'] = room
                        break
        
        elif category == CommandCategory.REMINDER:
            if intent == Intent.CREATE_REMINDER:
                # Extract task and time
                entities.update(self._extract_reminder_details(text))
            elif intent == Intent.DELETE_REMINDER:
                # Extract what to delete (all, specific task keyword, etc.)
                # Extract everything after "delete/remove/clear/cancel reminder(s)"
                match = re.search(r'(?:delete|remove|clear|cancel)\s+(?:all\s+)?reminders?\s*(.*)', text, re.IGNORECASE)
                if match:
                    task_part = match.group(1).strip()
                    if task_part:
                        entities['task'] = task_part
                    elif 'all' in text.lower() or 'every' in text.lower() or 'clear' in text.lower():
                        entities['task'] = 'all'
                else:
                    # Just "delete all" or "clear reminders"
                    if 'all' in text.lower():
                        entities['task'] = 'all'
        
        elif category == CommandCategory.SYSTEM:
            if intent == Intent.SWITCH_LANGUAGE:
                # Extract target language
                if 'hindi' in text or 'हिंदी' in text:
                    entities['language'] = 'hi'
                elif 'english' in text or 'अंग्रेजी' in text:
                    entities['language'] = 'en'
        
        return entities
    
    def _extract_entities_spacy(self, doc, category: CommandCategory, intent: Intent) -> Dict:
        """Extract entities using spaCy NER"""
        entities = {}
        
        # Use spaCy's NER
        for ent in doc.ents:
            if ent.label_ == 'TIME':
                entities['time'] = ent.text
            elif ent.label_ == 'DATE':
                entities['date'] = ent.text
            elif ent.label_ == 'PERSON':
                entities['person'] = ent.text
            elif ent.label_ == 'GPE' or ent.label_ == 'LOC':
                entities['location'] = ent.text
            elif ent.label_ == 'PRODUCT':
                entities['object'] = ent.text
        
        # Also extract using pattern matching
        pattern_entities = self._extract_entities(doc.text, category, intent)
        entities.update(pattern_entities)
        
        return entities
    
    def _extract_reminder_details(self, text: str) -> Dict:
        """Extract reminder task and time"""
        details = {}
        
        # Extract task (after "remind me to")
        task_match = re.search(r'remind.*?me.*?to\s+(.+?)(?:\s+in|\s+at|\s+on|$)', text)
        if task_match:
            details['task'] = task_match.group(1).strip()
        
        # Extract time - relative (in X seconds/minutes/hours/days)
        # Support both digits and words (one, two, three, etc.)
        time_match = re.search(r'in\s+(one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|\d+)\s+(second|minute|hour|day|week)s?', text)
        if time_match:
            amount_str = time_match.group(1)
            unit = time_match.group(2)
            
            # Convert word numbers to digits
            word_to_num = {
                'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
                'fifteen': 15, 'twenty': 20, 'thirty': 30
            }
            amount = word_to_num.get(amount_str, int(amount_str) if amount_str.isdigit() else 1)
            
            now = datetime.now()
            if unit == 'second':
                target_time = now + timedelta(seconds=amount)
            elif unit == 'minute':
                target_time = now + timedelta(minutes=amount)
            elif unit == 'hour':
                target_time = now + timedelta(hours=amount)
            elif unit == 'day':
                target_time = now + timedelta(days=amount)
            elif unit == 'week':
                target_time = now + timedelta(weeks=amount)
            
            details['time'] = target_time.strftime('%Y-%m-%d %H:%M:%S')
            details['relative'] = f"in {amount} {unit}{'s' if amount != 1 else ''}"
        
        # Extract time - absolute/recurring (at 3pm, at 15:00, on 10am)
        # Support voice input: "one two am" → "12 am", "ten thirty pm" → "10:30 pm"  
        # Check for "on" keyword which indicates recurring
        
        # Pattern 1: Spoken time with optional minutes (e.g., "one two am", "ten thirty pm", "eight fifty six pm")
        # Special handling: "one two" = 12:00, "one one" = 11:00, "one zero" = 10:00
        # Also handles minutes: "one fifteen am" = 1:15, "ten thirty pm" = 10:30, "eight fifty six pm" = 8:56
        # Support 3-word minutes: "fifty six" = 56, "forty five" = 45
        spoken_time_match = re.search(
            r'(?:on|at)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+'
            r'(?:(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|'
            r'sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)\s+)?'
            r'(?:(one|two|three|four|five|six|seven|eight|nine)\s+)?(am|pm)',
            text, re.IGNORECASE
        )
        
        # Pattern 2: Single number + am/pm (e.g., "ten am", "five pm")
        single_spoken_match = re.search(
            r'(?:on|at)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(am|pm)',
            text, re.IGNORECASE
        )
        
        # Pattern 3: Digit time (e.g., "10am", "2:30pm", "12:45 am")
        digit_time_match = re.search(r'(?:on|at)\s+(\d{1,2}):?(\d{2})?\s*(am|pm)', text, re.IGNORECASE)
        
        recurring_match = re.search(r'on\s+', text, re.IGNORECASE)  # Check if "on" keyword present
        
        if spoken_time_match or single_spoken_match or digit_time_match:
            hour = 0
            minute = 0
            meridiem = 'am'
            
            if spoken_time_match:
                # Handle 1-3 word time formats
                word_to_num = {
                    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
                    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
                    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
                    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50
                }
                
                first_word = spoken_time_match.group(1).lower()     # Hour (always present)
                second_word = (spoken_time_match.group(2) or '').lower().strip()  # Minute tens
                third_word = (spoken_time_match.group(3) or '').lower().strip()   # Minute ones
                meridiem = spoken_time_match.group(4).lower()
                
                first_num = word_to_num.get(first_word, 0)
                
                # Case 1: Only hour (e.g., "eight pm")
                if not second_word and not third_word:
                    hour = first_num
                    minute = 0
                
                # Case 2: Hour + one word (could be combined hour or minutes)
                elif second_word and not third_word:
                    second_num = word_to_num.get(second_word, 0)
                    
                    if second_num in [15, 30, 45]:
                        # Definitely minutes: "one fifteen" = 1:15, "ten thirty" = 10:30
                        hour = first_num
                        minute = second_num
                    elif first_num <= 2 and second_num <= 9:
                        # Combined hour: "one two" = 12, "one zero" = 10
                        hour = first_num * 10 + second_num
                        minute = 0
                    elif second_num in [20, 40, 50]:
                        # Minute values: "one twenty" = 1:20, "eight fifty" = 8:50
                        hour = first_num
                        minute = second_num
                    else:
                        # Default: treat as minutes
                        hour = first_num
                        minute = second_num
                
                # Case 3: Hour + two words for minutes (e.g., "eight fifty six" = 8:56)
                else:
                    second_num = word_to_num.get(second_word, 0)
                    third_num = word_to_num.get(third_word, 0)
                    
                    # Combine second and third for minutes
                    hour = first_num
                    minute = second_num + third_num  # "fifty six" = 50 + 6 = 56
                    
            elif single_spoken_match:
                # Single word + am/pm (e.g., "ten am")
                word_to_num = {
                    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
                    'eleven': 11, 'twelve': 12
                }
                
                hour_word = single_spoken_match.group(1).lower()
                meridiem = single_spoken_match.group(2).lower()
                
                hour = word_to_num.get(hour_word, 0)
                minute = 0
                
            else:
                # Digit format
                hour = int(digit_time_match.group(1))
                minute = int(digit_time_match.group(2)) if digit_time_match.group(2) else 0
                meridiem = digit_time_match.group(3).lower()
            
            # Convert 12-hour to 24-hour
            if meridiem == 'pm' and hour < 12:
                hour += 12
            elif meridiem == 'am' and hour == 12:
                hour = 0
            
            now = datetime.now()
            target_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            
            # If time is in the past, assume next day (for first occurrence)
            if target_time < now:
                target_time += timedelta(days=1)
            
            details['time'] = target_time.strftime('%Y-%m-%d %H:%M:%S')
            
            # Mark as recurring if "on" keyword was used
            if recurring_match:
                details['recurring'] = True
                details['recurring_time'] = f"{hour:02d}:{minute:02d}"
        
        return details
    
    def _create_result(self, category: CommandCategory, intent: Intent, 
                      entities: Optional[Dict] = None, confidence: float = 1.0) -> Dict:
        """Create standardized result dict"""
        return {
            'category': category.value,
            'intent': intent.value,
            'entities': entities or {},
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_intent_description(self, intent: Intent) -> str:
        """Get human-readable description of intent"""
        descriptions = {
            Intent.DETECT_OBJECTS: "Detect objects in view",
            Intent.DETECT_PEOPLE: "Detect people nearby",
            Intent.DETECT_DANGER: "Check for dangers",
            Intent.STORE_MEMORY: "Store memory",
            Intent.QUERY_MEMORY: "Query memory",
            Intent.LIST_ROOM: "List room contents",
            Intent.CREATE_REMINDER: "Create reminder",
            Intent.LIST_REMINDERS: "List reminders",
            Intent.ACKNOWLEDGE_REMINDER: "Acknowledge reminder",
            Intent.DELETE_REMINDER: "Delete reminder",
            Intent.READ_TEXT: "Read text via OCR",
            Intent.GUIDE_FORWARD: "Navigate forward",
            Intent.CHECK_OBSTACLES: "Check obstacles",
            Intent.GET_DISTANCE: "Get distance to obstacle",
            Intent.TRANSLATE_TEXT: "Translate text",
            Intent.SWITCH_LANGUAGE: "Switch language",
            Intent.EXIT_APP: "Exit application",
            Intent.MUTE: "Mute audio",
            Intent.HELP: "Show help",
            Intent.UNKNOWN: "Unknown intent"
        }
        return descriptions.get(intent, "Unknown")
    
    def cleanup(self):
        """Clean up resources"""
        if self.nlp:
            self.nlp = None
        logger.info("HybridNLP cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create NLP processor
    nlp = HybridNLP(config)
    
    print("\n=== Hybrid NLP Test ===\n")
    
    # Test commands
    test_commands = [
        "What's in front of me?",
        "Remember my keys on the kitchen table",
        "Where are my keys?",
        "Remind me to take medicine in 10 minutes",
        "What are my reminders?",
        "Read this",
        "Guide me forward",
        "Switch to Hindi",
        "Exit",
        "क्या सामने है?",
        "मेरी चाबियाँ कहां हैं?",
    ]
    
    for cmd in test_commands:
        result = nlp.process(cmd)
        print(f"Command: '{cmd}'")
        print(f"  Category: {result['category']}")
        print(f"  Intent: {result['intent']}")
        print(f"  Entities: {result['entities']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print()
    
    nlp.cleanup()
