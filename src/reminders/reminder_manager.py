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
                 repeat_count: int = 0, acknowledged: bool = False,
                 recurring: bool = False, recurring_time: Optional[str] = None):
        self.id = id
        self.task = task
        self.due_time = due_time
        self.repeat_count = repeat_count
        self.acknowledged = acknowledged
        self.created_time = time.time()
        self.recurring = recurring  # Daily recurring reminder
        self.recurring_time = recurring_time  # Time in HH:MM format
    
    def __repr__(self):
        due_str = datetime.fromtimestamp(self.due_time).strftime('%Y-%m-%d %H:%M:%S')
        recurring_str = f", recurring={self.recurring_time}" if self.recurring else ""
        return f"Reminder(id={self.id}, task='{self.task}', due={due_str}{recurring_str})"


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
                    created_time REAL NOT NULL,
                    recurring INTEGER DEFAULT 0,
                    recurring_time TEXT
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
    
    def create_reminder(self, task: str, time_text: str, recurring: bool = False, 
                       recurring_time: Optional[str] = None) -> Optional[Reminder]:
        """
        Create a new reminder
        
        Args:
            task: Task description
            time_text: When to remind (e.g., "in 10 minutes", "10:00am")
            recurring: If True, reminder repeats daily at specified time
            recurring_time: Time in HH:MM format for recurring reminders (24-hour)
            
        Returns:
            Reminder object or None if failed
        """
        try:
            # For recurring reminders, use recurring_time to calculate due_time
            if recurring and recurring_time:
                # Parse recurring_time (HH:MM format)
                hour, minute = map(int, recurring_time.split(':'))
                
                now = datetime.now()
                target_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
                
                # If time is in the past today, schedule for tomorrow
                if target_time < now:
                    target_time += timedelta(days=1)
                
                due_time = target_time.timestamp()
            else:
                # Parse time from natural language
                due_time = self._parse_time(time_text)
                if not due_time:
                    logger.error(f"Could not parse time: {time_text}")
                    return None
            
            # Create reminder
            reminder = Reminder(self.next_id, task, due_time, 
                              recurring=recurring, recurring_time=recurring_time)
            self.next_id += 1
            
            # Store in database
            if self.persistence and self.conn:
                self.cursor.execute('''
                    INSERT INTO reminders (id, task, due_time, repeat_count, acknowledged, created_time, recurring, recurring_time)
                    VALUES (?, ?, ?, 0, 0, ?, ?, ?)
                ''', (reminder.id, task, due_time, reminder.created_time, 
                     1 if recurring else 0, recurring_time))
                self.conn.commit()
            
            # Add to active reminders
            self.reminders[reminder.id] = reminder
            
            recur_str = f" (recurring daily at {recurring_time})" if recurring else ""
            logger.info(f"Created reminder: {reminder}{recur_str}")
            return reminder
            
        except Exception as e:
            logger.error(f"Create reminder error: {e}")
            return None
    
    def create_from_entities(self, entities: dict) -> Optional[Reminder]:
        """
        Create reminder from NLP entities
        
        Args:
            entities: Dict with 'task', 'time', 'relative', 'recurring', 'recurring_time'
            
        Returns:
            Reminder object or None
        """
        task = entities.get('task', '')
        time_str = entities.get('time', '')  # Absolute timestamp
        relative = entities.get('relative', '')  # "in 5 minutes"
        recurring = entities.get('recurring', False)
        recurring_time = entities.get('recurring_time')
        
        if not task:
            return None
        
        # Use relative description if available, otherwise time
        time_text = relative if relative else time_str
        
        if not time_text:
            return None
        
        return self.create_reminder(task, time_text, recurring, recurring_time)
    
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
            
            # Handle recurring vs one-time reminders
            if reminder.recurring and reminder.recurring_time:
                # Reschedule for next day
                logger.info(f"Rescheduling recurring reminder: {reminder.task} for tomorrow at {reminder.recurring_time}")
                
                # Calculate next occurrence
                now = datetime.now()
                hour, minute = map(int, reminder.recurring_time.split(':'))
                next_time = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
                
                # Update reminder
                reminder.due_time = next_time.timestamp()
                reminder.acknowledged = False
                reminder.repeat_count = 0
                
                # Update database
                if self.persistence and self.conn:
                    self.cursor.execute('''
                        UPDATE reminders
                        SET due_time = ?, acknowledged = 0, repeat_count = 0
                        WHERE id = ?
                    ''', (reminder.due_time, reminder_id))
                    self.conn.commit()
                
                logger.info(f"Recurring reminder rescheduled to {next_time.strftime('%Y-%m-%d %H:%M')}")
            else:
                # One-time reminder - mark acknowledged
                # Update database
                if self.persistence and self.conn:
                    self.cursor.execute('''
                        UPDATE reminders
                        SET acknowledged = 1
                        WHERE id = ?
                    ''', (reminder_id,))
                    self.conn.commit()
                
                # Note: Will be deleted in next check_reminders() call
                logger.info(f"Acknowledged one-time reminder {reminder_id}")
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
        
        Handles:
        - One-time reminders: deleted after acknowledgment
        - Recurring reminders: rescheduled for next day
        
        Returns:
            List of reminders that are due now
        """
        now = time.time()
        due_reminders = []
        to_delete = []  # IDs of reminders to delete
        
        for reminder in list(self.reminders.values()):
            if reminder.acknowledged:
                # Delete non-recurring acknowledged reminders
                if not reminder.recurring:
                    to_delete.append(reminder.id)
                    logger.info(f"Deleting acknowledged one-time reminder: {reminder.task}")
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
        
        # Delete acknowledged non-recurring reminders
        for reminder_id in to_delete:
            self._delete_reminder(reminder_id)
        
        return due_reminders
    
    def _delete_reminder(self, reminder_id: int):
        """Delete a reminder from memory and database"""
        try:
            # Remove from memory
            if reminder_id in self.reminders:
                del self.reminders[reminder_id]
            
            # Remove from database
            if self.persistence and self.conn:
                self.cursor.execute('DELETE FROM reminders WHERE id = ?', (reminder_id,))
                self.conn.commit()
                
            logger.info(f"Deleted reminder ID {reminder_id}")
        except Exception as e:
            logger.error(f"Delete reminder error: {e}")
    
    def clear_all_reminders(self) -> bool:
        """
        Delete ALL reminders (useful for cleanup)
        
        Returns:
            True if cleared successfully
        """
        try:
            # Delete from database
            if self.persistence and self.conn:
                self.cursor.execute('DELETE FROM reminders')
                self.conn.commit()
            
            # Clear memory
            self.reminders.clear()
            
            logger.info("Cleared all reminders")
            return True
            
        except Exception as e:
            logger.error(f"Clear all reminders error: {e}")
            return False
    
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
