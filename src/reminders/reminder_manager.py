"""
Reminder Manager - Smart Natural Language Reminder System
Adapted from smart_assistant with SQLite persistence and escalation
"""

import sqlite3
import logging
import time
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path
import threading
import re

logger = logging.getLogger(__name__)


class Reminder:
    """Represents a single reminder"""
    def __init__(self, id: int, task: str, due_time: float, 
                 repeat_count: int = 0, acknowledged: bool = False):
        self.id = id
        self.task = task
        self.due_time = due_time
        self.repeat_count = repeat_count
        self.acknowledged = acknowledged
        self.created_time = time.time()
    
    def __repr__(self):
        due_str = datetime.fromtimestamp(self.due_time).strftime('%Y-%m-%d %H:%M:%S')
        return f"Reminder(id={self.id}, task='{self.task}', due={due_str})"


class ReminderManager:
    def __init__(self, config: dict):
        """
        Initialize reminder manager
        
        Args:
            config: Configuration dict
        """
        self.config = config
        rem_cfg = config.get('reminders', {})
        
        # Configuration
        self.enabled = rem_cfg.get('enabled', True)
        self.persistence = rem_cfg.get('persistence', True)
        self.db_path = rem_cfg.get('db_path', 'data/reminders.db')
        self.escalation_enabled = rem_cfg.get('escalation_enabled', True)
        self.max_repeats = rem_cfg.get('max_repeats', 3)
        self.repeat_interval = rem_cfg.get('repeat_interval_sec', 300)  # 5 minutes
        
        # Active reminders
        self.reminders: Dict[int, Reminder] = {}
        self.next_id = 1
        
        # Database connection
        self.conn = None
        self.cursor = None
        
        # Background checking thread
        self.check_thread = None
        self.running = False
        
        # Callback for notifications
        self.notification_callback = None
        
        # Initialize database
        if self.enabled and self.persistence:
            self._init_database()
        
        logger.info(f"ReminderManager initialized: enabled={self.enabled}")
    
    def _init_database(self):
        """Initialize SQLite database"""
        try:
            # Create directory if needed
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Connect to database
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.cursor = self.conn.cursor()
            
            # Create table
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    due_time REAL NOT NULL,
                    repeat_count INTEGER DEFAULT 0,
                    acknowledged INTEGER DEFAULT 0,
                    created_time REAL NOT NULL
                )
            ''')
            
            self.cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_due_time 
                ON reminders(due_time)
            ''')
            
            self.conn.commit()
            
            # Load active reminders
            self._load_reminders()
            
            logger.info("Reminder database initialized")
            
        except Exception as e:
            logger.error(f"Database init error: {e}")
            self.persistence = False
    
    def _load_reminders(self):
        """Load active reminders from database"""
        try:
            cutoff = time.time()
            
            self.cursor.execute('''
                SELECT id, task, due_time, repeat_count, acknowledged, created_time
                FROM reminders
                WHERE acknowledged = 0 AND due_time > ?
                ORDER BY due_time
            ''', (cutoff - 86400,))  # Load from last 24 hours
            
            for row in self.cursor.fetchall():
                id, task, due_time, repeat_count, ack, created_time = row
                reminder = Reminder(id, task, due_time, repeat_count, bool(ack))
                reminder.created_time = created_time
                self.reminders[id] = reminder
                
                if id >= self.next_id:
                    self.next_id = id + 1
            
            logger.info(f"Loaded {len(self.reminders)} active reminders")
            
        except Exception as e:
            logger.error(f"Load reminders error: {e}")
    
    def _parse_time(self, time_text: str) -> Optional[float]:
        """
        Parse time from natural language
        
        Args:
            time_text: Time description (e.g., "in 10 minutes", "10 minutes", "at 3pm")
            
        Returns:
            Unix timestamp or None
        """
        now = datetime.now()
        
        # Relative time: "in X seconds/minutes/hours/days" or just "X seconds/minutes/hours/days"
        rel_match = re.search(r'(?:in\s+)?(\d+)\s+(second|minute|hour|day|week)s?', time_text, re.IGNORECASE)
        if rel_match:
            amount = int(rel_match.group(1))
            unit = rel_match.group(2).lower()
            
            if unit == 'second':
                target = now + timedelta(seconds=amount)
            elif unit == 'minute':
                target = now + timedelta(minutes=amount)
            elif unit == 'hour':
                target = now + timedelta(hours=amount)
            elif unit == 'day':
                target = now + timedelta(days=amount)
            elif unit == 'week':
                target = now + timedelta(weeks=amount)
            else:
                return None
            
            return target.timestamp()
        
        # Absolute time: "at 3pm", "at 15:00"
        abs_match = re.search(r'at\s+(\d{1,2}):?(\d{2})?\s*(am|pm)?', time_text, re.IGNORECASE)
        if abs_match:
            hour = int(abs_match.group(1))
            minute = int(abs_match.group(2)) if abs_match.group(2) else 0
            meridiem = abs_match.group(3).lower() if abs_match.group(3) else None
            
            if meridiem == 'pm' and hour < 12:
                hour += 12
            elif meridiem == 'am' and hour == 12:
                hour = 0
            
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            
            # If time is in the past, assume tomorrow
            if target < now:
                target += timedelta(days=1)
            
            return target.timestamp()
        
        return None
    
    def create_reminder(self, task: str, time_text: str) -> Optional[Reminder]:
        """
        Create a new reminder
        
        Args:
            task: Task description
            time_text: When to remind (e.g., "in 10 minutes")
            
        Returns:
            Reminder object or None if failed
        """
        try:
            # Parse time
            due_time = self._parse_time(time_text)
            if not due_time:
                logger.error(f"Could not parse time: {time_text}")
                return None
            
            # Create reminder
            reminder = Reminder(self.next_id, task, due_time)
            self.next_id += 1
            
            # Store in database
            if self.persistence and self.conn:
                self.cursor.execute('''
                    INSERT INTO reminders (id, task, due_time, repeat_count, acknowledged, created_time)
                    VALUES (?, ?, ?, 0, 0, ?)
                ''', (reminder.id, task, due_time, reminder.created_time))
                self.conn.commit()
            
            # Add to active reminders
            self.reminders[reminder.id] = reminder
            
            logger.info(f"Created reminder: {reminder}")
            return reminder
            
        except Exception as e:
            logger.error(f"Create reminder error: {e}")
            return None
    
    def list_reminders(self) -> List[Reminder]:
        """Get list of active reminders sorted by due time"""
        active = [r for r in self.reminders.values() if not r.acknowledged]
        return sorted(active, key=lambda r: r.due_time)
    
    def acknowledge_reminder(self, reminder_id: Optional[int] = None) -> bool:
        """
        Acknowledge a reminder
        
        Args:
            reminder_id: ID of reminder to acknowledge (None for most recent)
            
        Returns:
            True if acknowledged
        """
        try:
            if reminder_id is None:
                # Find most recently triggered reminder
                now = time.time()
                past_due = [r for r in self.reminders.values() 
                           if r.due_time <= now and not r.acknowledged]
                if not past_due:
                    return False
                reminder = min(past_due, key=lambda r: abs(now - r.due_time))
                reminder_id = reminder.id
            
            if reminder_id not in self.reminders:
                return False
            
            reminder = self.reminders[reminder_id]
            reminder.acknowledged = True
            
            # Update database
            if self.persistence and self.conn:
                self.cursor.execute('''
                    UPDATE reminders
                    SET acknowledged = 1
                    WHERE id = ?
                ''', (reminder_id,))
                self.conn.commit()
            
            # Remove from active reminders
            del self.reminders[reminder_id]
            
            logger.info(f"Acknowledged reminder {reminder_id}")
            return True
            
        except Exception as e:
            logger.error(f"Acknowledge error: {e}")
            return False
    
    def delete_reminder(self, reminder_id: int) -> bool:
        """Delete a reminder"""
        try:
            if reminder_id not in self.reminders:
                return False
            
            # Delete from database
            if self.persistence and self.conn:
                self.cursor.execute('''
                    DELETE FROM reminders
                    WHERE id = ?
                ''', (reminder_id,))
                self.conn.commit()
            
            # Remove from active
            del self.reminders[reminder_id]
            
            logger.info(f"Deleted reminder {reminder_id}")
            return True
            
        except Exception as e:
            logger.error(f"Delete reminder error: {e}")
            return False
    
    def check_reminders(self) -> List[Reminder]:
        """
        Check for due reminders
        
        Returns:
            List of reminders that are due now
        """
        now = time.time()
        due_reminders = []
        
        for reminder in list(self.reminders.values()):
            if reminder.acknowledged:
                continue
            
            if reminder.due_time <= now:
                # Check if we should escalate
                if self.escalation_enabled:
                    # Check if enough time passed since last repeat
                    time_since_due = now - reminder.due_time
                    repeats_possible = int(time_since_due / self.repeat_interval)
                    
                    # Trigger if: first time (repeat_count=0) OR time for next repeat
                    if repeats_possible >= reminder.repeat_count and reminder.repeat_count < self.max_repeats:
                        reminder.repeat_count = repeats_possible + 1  # Increment for next check
                        
                        # Update database
                        if self.persistence and self.conn:
                            try:
                                self.cursor.execute('''
                                    UPDATE reminders
                                    SET repeat_count = ?
                                    WHERE id = ?
                                ''', (reminder.repeat_count, reminder.id))
                                self.conn.commit()
                            except Exception:
                                pass
                        
                        due_reminders.append(reminder)
                else:
                    # No escalation, just trigger once
                    if reminder.repeat_count == 0:
                        reminder.repeat_count = 1
                        due_reminders.append(reminder)
        
        return due_reminders
    
    def set_notification_callback(self, callback):
        """Set callback function for notifications"""
        self.notification_callback = callback
    
    def start_background_checking(self, interval: float = 10.0):
        """Start background thread to check reminders"""
        if self.running:
            return
        
        self.running = True
        
        def check_loop():
            while self.running:
                try:
                    due_reminders = self.check_reminders()
                    
                    for reminder in due_reminders:
                        if self.notification_callback:
                            self.notification_callback(reminder)
                        else:
                            logger.info(f"REMINDER: {reminder.task}")
                    
                except Exception as e:
                    logger.error(f"Check loop error: {e}")
                
                time.sleep(interval)
        
        self.check_thread = threading.Thread(target=check_loop, daemon=True)
        self.check_thread.start()
        
        logger.info("Started background reminder checking")
    
    def stop_background_checking(self):
        """Stop background checking thread"""
        self.running = False
        if self.check_thread:
            self.check_thread.join(timeout=2.0)
        logger.info("Stopped background reminder checking")
    
    def cleanup(self):
        """Clean up resources"""
        self.stop_background_checking()
        
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
        
        logger.info("ReminderManager cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create reminder manager
    reminders = ReminderManager(config)
    
    print("\n=== Reminder Manager Test ===\n")
    
    # Create reminders
    r1 = reminders.create_reminder("Take medicine", "in 1 minute")
    if r1:
        print(f"Created: {r1}")
    
    r2 = reminders.create_reminder("Call doctor", "in 2 minutes")
    if r2:
        print(f"Created: {r2}")
    
    # List reminders
    print("\nActive reminders:")
    for r in reminders.list_reminders():
        due_in = r.due_time - time.time()
        print(f"  {r.id}: {r.task} (in {int(due_in)} seconds)")
    
    # Set notification callback
    def notify(reminder):
        print(f"\n🔔 REMINDER: {reminder.task}")
    
    reminders.set_notification_callback(notify)
    
    # Start background checking
    reminders.start_background_checking(interval=5.0)
    
    print("\nBackground checking started. Waiting for reminders...")
    print("(Will run for 2 minutes, then stop)")
    
    time.sleep(120)
    
    reminders.cleanup()
