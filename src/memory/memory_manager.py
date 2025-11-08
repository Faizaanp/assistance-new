"""
Memory Manager - Hierarchical Spatial Memory System
Adapted from smart_assistant memory module with SQLite persistence
"""

import sqlite3
import logging
import time
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class MemoryManager:
    def __init__(self, config: dict):
        """
        Initialize memory manager
        
        Args:
            config: Configuration dict
        """
        self.config = config
        mem_cfg = config.get('memory', {})
        
        # Configuration
        self.enabled = mem_cfg.get('enabled', True)
        self.persistence = mem_cfg.get('persistence', True)
        self.db_path = mem_cfg.get('db_path', 'data/memory.db')
        self.timeline_seconds = mem_cfg.get('timeline_seconds', 3600)
        self.max_entries = mem_cfg.get('max_entries', 10000)
        
        # In-memory cache
        self.last_seen: Dict[str, Dict[str, Any]] = {}
        self.room_objects: Dict[str, Dict[str, List[str]]] = {}  # room -> location -> [objects]
        
        # Database connection
        self.conn = None
        self.cursor = None
        
        # Name normalization
        self._init_aliases()
        
        # Initialize database
        if self.enabled and self.persistence:
            self._init_database()
        
        logger.info(f"MemoryManager initialized: persistence={self.persistence}")
    
    def _init_aliases(self):
        """Initialize name and place aliases for normalization"""
        self.name_aliases = {
            'cellphone': 'cell phone',
            'mobile': 'cell phone',
            'phones': 'cell phone',
            'laptops': 'laptop',
            'spectacles': 'glasses',
            'specs': 'glasses',
            'meds': 'medicine',
            'medicines': 'medicine',
            'wallets': 'wallet',
        }
        
        self.place_aliases = {
            'bed room': 'bedroom',
            'bed-room': 'bedroom',
            'wash room': 'bathroom',
            'washroom': 'bathroom',
            'restroom': 'bathroom',
            'toilet': 'bathroom',
            'hall': 'living room',
            'lounge': 'living room',
            'drawing room': 'living room',
            'sitting room': 'living room',
        }
    
    def _init_database(self):
        """Initialize SQLite database"""
        try:
            # Create directory if needed
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Connect to database
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.cursor = self.conn.cursor()
            
            # Create tables
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_name TEXT NOT NULL,
                    room TEXT,
                    location TEXT,
                    timestamp REAL NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    note TEXT
                )
            ''')
            
            self.cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_object 
                ON memory(object_name)
            ''')
            
            self.cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_room 
                ON memory(room)
            ''')
            
            self.cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON memory(timestamp)
            ''')
            
            self.conn.commit()
            
            # Load recent memory into cache
            self._load_cache()
            
            logger.info("Memory database initialized")
            
        except Exception as e:
            logger.error(f"Database init error: {e}")
            self.persistence = False
    
    def _load_cache(self):
        """Load recent memory from database into cache"""
        try:
            cutoff = time.time() - self.timeline_seconds
            
            self.cursor.execute('''
                SELECT object_name, room, location, timestamp, note
                FROM memory
                WHERE timestamp > ?
                ORDER BY timestamp DESC
            ''', (cutoff,))
            
            for obj, room, loc, ts, note in self.cursor.fetchall():
                obj_norm = self._normalize_name(obj)
                
                # Update last_seen
                if obj_norm not in self.last_seen or self.last_seen[obj_norm]['timestamp'] < ts:
                    self.last_seen[obj_norm] = {
                        'room': room,
                        'location': loc,
                        'timestamp': ts,
                        'note': note
                    }
                
                # Update room_objects
                if room and loc:
                    room_norm = self._normalize_place(room)
                    if room_norm not in self.room_objects:
                        self.room_objects[room_norm] = {}
                    if loc not in self.room_objects[room_norm]:
                        self.room_objects[room_norm][loc] = []
                    if obj_norm not in self.room_objects[room_norm][loc]:
                        self.room_objects[room_norm][loc].append(obj_norm)
            
            logger.info(f"Loaded {len(self.last_seen)} objects into memory cache")
            
        except Exception as e:
            logger.error(f"Cache load error: {e}")
    
    def _normalize_name(self, name: str) -> str:
        """Normalize object name"""
        name = name.lower().strip()
        return self.name_aliases.get(name, name)
    
    def _normalize_place(self, place: str) -> str:
        """Normalize place name"""
        place = place.lower().strip()
        return self.place_aliases.get(place, place)
    
    def _parse_location(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Parse location from text
        
        Args:
            text: Location description (e.g., "on the kitchen table")
            
        Returns:
            Tuple of (room, location)
        """
        text = text.lower()
        
        # Common rooms
        rooms = ['kitchen', 'bedroom', 'bathroom', 'living room', 'hall', 'office']
        
        room = None
        for r in rooms:
            if r in text:
                room = r
                break
        
        # Extract location (after prepositions)
        location = None
        import re
        loc_match = re.search(r'(?:on|in|at|near|under|over|beside)\s+(?:the\s+)?(.+)', text)
        if loc_match:
            location = loc_match.group(1).strip()
        
        return room, location
    
    def store_memory(self, object_name: str, location_text: str, 
                    confidence: float = 1.0) -> bool:
        """
        Store object location in memory
        
        Args:
            object_name: Name of object
            location_text: Location description (e.g., "on the kitchen table")
            confidence: Confidence score (0.0 to 1.0)
            
        Returns:
            True if stored successfully
        """
        try:
            obj_norm = self._normalize_name(object_name)
            room, location = self._parse_location(location_text)
            timestamp = time.time()
            
            # Update cache
            self.last_seen[obj_norm] = {
                'room': room,
                'location': location,
                'timestamp': timestamp,
                'note': location_text
            }
            
            # Update room_objects
            if room and location:
                room_norm = self._normalize_place(room)
                if room_norm not in self.room_objects:
                    self.room_objects[room_norm] = {}
                if location not in self.room_objects[room_norm]:
                    self.room_objects[room_norm][location] = []
                if obj_norm not in self.room_objects[room_norm][location]:
                    self.room_objects[room_norm][location].append(obj_norm)
            
            # Store in database
            if self.persistence and self.conn:
                self.cursor.execute('''
                    INSERT INTO memory (object_name, room, location, timestamp, confidence, note)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (obj_norm, room, location, timestamp, confidence, location_text))
                self.conn.commit()
            
            logger.info(f"Stored memory: {obj_norm} at {location_text}")
            return True
            
        except Exception as e:
            logger.error(f"Store memory error: {e}")
            return False
    
    def query_memory(self, object_name: str) -> Optional[Dict[str, Any]]:
        """
        Query where an object was last seen
        
        Args:
            object_name: Name of object to find
            
        Returns:
            Dict with location info or None
        """
        obj_norm = self._normalize_name(object_name)
        
        # Check cache first
        if obj_norm in self.last_seen:
            info = self.last_seen[obj_norm].copy()
            
            # Calculate time ago
            elapsed = time.time() - info['timestamp']
            if elapsed < 60:
                info['time_ago'] = f"{int(elapsed)} seconds ago"
            elif elapsed < 3600:
                info['time_ago'] = f"{int(elapsed / 60)} minutes ago"
            else:
                info['time_ago'] = f"{int(elapsed / 3600)} hours ago"
            
            return info
        
        # Check database if not in cache
        if self.persistence and self.conn:
            try:
                self.cursor.execute('''
                    SELECT room, location, timestamp, note
                    FROM memory
                    WHERE object_name = ?
                    ORDER BY timestamp DESC
                    LIMIT 1
                ''', (obj_norm,))
                
                result = self.cursor.fetchone()
                if result:
                    room, location, timestamp, note = result
                    elapsed = time.time() - timestamp
                    
                    if elapsed < 60:
                        time_ago = f"{int(elapsed)} seconds ago"
                    elif elapsed < 3600:
                        time_ago = f"{int(elapsed / 60)} minutes ago"
                    else:
                        time_ago = f"{int(elapsed / 3600)} hours ago"
                    
                    return {
                        'room': room,
                        'location': location,
                        'timestamp': timestamp,
                        'note': note,
                        'time_ago': time_ago
                    }
            except Exception as e:
                logger.error(f"Query memory error: {e}")
        
        return None
    
    def list_objects_in_room(self, room_name: str) -> List[str]:
        """
        List all objects in a room
        
        Args:
            room_name: Name of room
            
        Returns:
            List of object names
        """
        room_norm = self._normalize_place(room_name)
        
        objects = set()
        
        # From cache
        if room_norm in self.room_objects:
            for location, objs in self.room_objects[room_norm].items():
                objects.update(objs)
        
        # From database
        if self.persistence and self.conn:
            try:
                self.cursor.execute('''
                    SELECT DISTINCT object_name
                    FROM memory
                    WHERE room = ?
                ''', (room_norm,))
                
                for (obj,) in self.cursor.fetchall():
                    objects.add(obj)
            except Exception as e:
                logger.error(f"List room objects error: {e}")
        
        return sorted(list(objects))
    
    def get_all_rooms(self) -> List[str]:
        """Get list of all known rooms"""
        rooms = set()
        
        # From cache
        rooms.update(self.room_objects.keys())
        
        # From database
        if self.persistence and self.conn:
            try:
                self.cursor.execute('''
                    SELECT DISTINCT room
                    FROM memory
                    WHERE room IS NOT NULL
                ''')
                
                for (room,) in self.cursor.fetchall():
                    rooms.add(room)
            except Exception as e:
                logger.error(f"Get rooms error: {e}")
        
        return sorted(list(rooms))
    
    def cleanup_old_entries(self, max_age_seconds: Optional[float] = None):
        """Remove old entries from database"""
        if not (self.persistence and self.conn):
            return
        
        try:
            max_age = max_age_seconds or self.timeline_seconds
            cutoff = time.time() - max_age
            
            self.cursor.execute('''
                DELETE FROM memory
                WHERE timestamp < ?
            ''', (cutoff,))
            
            deleted = self.cursor.rowcount
            self.conn.commit()
            
            if deleted > 0:
                logger.info(f"Cleaned up {deleted} old memory entries")
            
            # Reload cache
            self._load_cache()
            
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics"""
        stats = {
            'cached_objects': len(self.last_seen),
            'known_rooms': len(self.room_objects),
            'total_entries': 0
        }
        
        if self.persistence and self.conn:
            try:
                self.cursor.execute('SELECT COUNT(*) FROM memory')
                stats['total_entries'] = self.cursor.fetchone()[0]
            except Exception:
                pass
        
        return stats
    
    def cleanup(self):
        """Clean up resources"""
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
        logger.info("MemoryManager cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create memory manager
    memory = MemoryManager(config)
    
    print("\n=== Memory Manager Test ===\n")
    
    # Store some memories
    memory.store_memory("keys", "on the kitchen table")
    memory.store_memory("phone", "in the bedroom")
    memory.store_memory("wallet", "on the living room couch")
    
    # Query memories
    print("Where are my keys?")
    result = memory.query_memory("keys")
    if result:
        print(f"  Found: {result['note']} ({result['time_ago']})")
    else:
        print("  Not found")
    
    print("\nWhere is my phone?")
    result = memory.query_memory("phone")
    if result:
        print(f"  Found: {result['note']} ({result['time_ago']})")
    
    # List room contents
    print("\nWhat's in the kitchen?")
    objects = memory.list_objects_in_room("kitchen")
    print(f"  Objects: {', '.join(objects)}")
    
    # Statistics
    stats = memory.get_statistics()
    print(f"\nStatistics: {stats}")
    
    memory.cleanup()
