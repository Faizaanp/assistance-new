"""
Hybrid Text-to-Speech Module
Intelligently uses online (gTTS, Coqui) or offline (pyttsx3) TTS based on availability
Includes audio caching for performance
"""

import logging
from typing import Optional
import os
import hashlib
from pathlib import Path
import threading

logger = logging.getLogger(__name__)


class HybridTTS:
    def __init__(self, config: dict):
        """
        Initialize hybrid TTS with online and offline backends
        
        Args:
            config: Configuration dict with tts settings
        """
        self.config = config
        tts_cfg = config.get('tts', {})
        
        # Configuration
        self.mode = tts_cfg.get('mode', 'hybrid')
        self.primary = tts_cfg.get('primary', 'gtts')
        self.fallback = tts_cfg.get('fallback', 'pyttsx3')
        self.language = tts_cfg.get('language', 'en')
        self.rate = tts_cfg.get('rate', 170)
        self.volume = tts_cfg.get('volume', 1.0)
        
        # Cache settings
        self.cache_enabled = tts_cfg.get('cache_enabled', True)
        self.cache_max_size_mb = tts_cfg.get('cache_max_size_mb', 100)
        self.cache_dir = Path('cache/tts')
        if self.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Backend availability
        self.gtts_available = False
        self.coqui_available = False
        self.pyttsx3_engine = None
        
        # Thread lock for pyttsx3
        self._pyttsx3_lock = threading.Lock()
        
        # Initialize backends
        self._init_backends()
        
        logger.info(f"HybridTTS initialized: mode={self.mode}, primary={self.primary}")
    
    def _init_backends(self):
        """Initialize and check availability of TTS backends"""
        # gTTS (online)
        gtts_cfg = self.config.get('tts', {}).get('gtts', {})
        if gtts_cfg.get('enabled', True):
            try:
                from gtts import gTTS
                # Mark as available if library is installed
                # Actual connectivity will be checked when used
                self.gtts_available = True
                logger.info("gTTS online backend available")
            except ImportError:
                logger.warning("gTTS not installed")
        
        # Coqui TTS (optional)
        coqui_cfg = self.config.get('tts', {}).get('coqui', {})
        if coqui_cfg.get('enabled', False):
            try:
                from TTS.api import TTS
                self.coqui_available = True
                logger.info("Coqui TTS backend available")
            except ImportError:
                logger.warning("Coqui TTS not installed")
        
        # pyttsx3 (offline)
        self._load_pyttsx3()
    
    def _check_internet(self) -> bool:
        """Check internet connectivity for online TTS"""
        try:
            import httpx
            response = httpx.get('https://www.google.com', timeout=2.0)
            return response.status_code == 200
        except Exception:
            return False
    
    def _load_pyttsx3(self):
        """Load pyttsx3 for offline TTS"""
        if self.pyttsx3_engine:
            return  # Already loaded
        
        try:
            import pyttsx3
            self.pyttsx3_engine = pyttsx3.init()
            
            # Configure pyttsx3
            self.pyttsx3_engine.setProperty('rate', self.rate)
            self.pyttsx3_engine.setProperty('volume', self.volume)
            
            # Set voice if specified
            voice_cfg = self.config.get('tts', {}).get('pyttsx3', {})
            voice_index = voice_cfg.get('voice_index', 0)
            voices = self.pyttsx3_engine.getProperty('voices')
            if voices and voice_index < len(voices):
                self.pyttsx3_engine.setProperty('voice', voices[voice_index].id)
            
            logger.info("pyttsx3 offline TTS loaded")
        except Exception as e:
            logger.error(f"Failed to load pyttsx3: {e}")
    
    def _get_cache_path(self, text: str, backend: str) -> Path:
        """Get cache file path for given text and backend"""
        # Create hash of text + backend + language
        cache_key = f"{text}_{backend}_{self.language}"
        hash_obj = hashlib.md5(cache_key.encode())
        filename = f"{hash_obj.hexdigest()}.mp3"
        return self.cache_dir / filename
    
    def _is_cached(self, text: str, backend: str) -> bool:
        """Check if audio for text is already cached"""
        if not self.cache_enabled:
            return False
        cache_path = self._get_cache_path(text, backend)
        return cache_path.exists()
    
    def _manage_cache_size(self):
        """Remove old cache files if cache exceeds max size"""
        if not self.cache_enabled:
            return
        
        try:
            # Calculate total cache size
            total_size = sum(f.stat().st_size for f in self.cache_dir.glob('*.mp3'))
            max_bytes = self.cache_max_size_mb * 1024 * 1024
            
            if total_size > max_bytes:
                # Remove oldest files
                files = sorted(self.cache_dir.glob('*.mp3'), 
                             key=lambda f: f.stat().st_mtime)
                
                while total_size > max_bytes and files:
                    old_file = files.pop(0)
                    file_size = old_file.stat().st_size
                    old_file.unlink()
                    total_size -= file_size
                    logger.debug(f"Removed cached file: {old_file.name}")
        except Exception as e:
            logger.error(f"Cache management error: {e}")
    
    def speak(self, text: str, wait: bool = True) -> bool:
        """
        Convert text to speech and play it
        
        Args:
            text: Text to speak
            wait: Wait for speech to finish before returning
            
        Returns:
            True if successful, False otherwise
        """
        if not text or not text.strip():
            return False
        
        if self.mode == 'offline':
            return self._speak_pyttsx3(text, wait)
        
        if self.mode == 'online':
            return self._speak_online(text, wait)
        
        # Hybrid mode: try online first, fall back to offline
        success = self._speak_online(text, wait)
        if not success:
            logger.warning("Online TTS failed, falling back to offline")
            return self._speak_pyttsx3(text, wait)
        
        return success
    
    def _speak_online(self, text: str, wait: bool) -> bool:
        """Try online TTS (gTTS or Coqui)"""
        if self.primary == 'gtts' and self.gtts_available:
            return self._speak_gtts(text, wait)
        elif self.primary == 'coqui' and self.coqui_available:
            return self._speak_coqui(text, wait)
        elif self.gtts_available:  # Fallback to gTTS
            return self._speak_gtts(text, wait)
        
        return False
    
    def _speak_gtts(self, text: str, wait: bool) -> bool:
        """Speak using gTTS"""
        try:
            from gtts import gTTS
            from pygame import mixer
            import time
            
            # Check cache first
            cache_path = self._get_cache_path(text, 'gtts')
            
            if not cache_path.exists():
                logger.debug(f"Generating gTTS audio: '{text[:50]}...'")
                
                gtts_cfg = self.config.get('tts', {}).get('gtts', {})
                
                # Try to generate with timeout/retry
                max_retries = 2
                for attempt in range(max_retries):
                    try:
                        tts = gTTS(text=text, 
                                  lang=self.language,
                                  slow=gtts_cfg.get('slow', False),
                                  tld=gtts_cfg.get('tld', 'com'))
                        
                        # Save to cache
                        tts.save(str(cache_path))
                        self._manage_cache_size()
                        break
                    except Exception as save_error:
                        if attempt < max_retries - 1:
                            logger.warning(f"gTTS attempt {attempt + 1} failed, retrying...")
                            time.sleep(0.5)
                        else:
                            raise save_error
            else:
                logger.debug(f"Using cached gTTS audio: '{text[:50]}...'")
            
            # Play audio
            if not mixer.get_init():
                mixer.init()
            
            mixer.music.load(str(cache_path))
            mixer.music.set_volume(self.volume)
            mixer.music.play()
            
            if wait:
                while mixer.music.get_busy():
                    time.sleep(0.1)
            
            logger.info(f"gTTS spoke: '{text}'")
            return True
            
        except Exception as e:
            logger.error(f"gTTS error: {e}")
            # Don't permanently disable - just fail this time
            return False
    
    def _speak_coqui(self, text: str, wait: bool) -> bool:
        """Speak using Coqui TTS"""
        try:
            # TODO: Implement Coqui TTS
            logger.warning("Coqui TTS not yet implemented")
            return False
        except Exception as e:
            logger.error(f"Coqui TTS error: {e}")
            return False
    
    def _speak_pyttsx3(self, text: str, wait: bool) -> bool:
        """Speak using pyttsx3 offline"""
        if not self.pyttsx3_engine:
            self._load_pyttsx3()
            if not self.pyttsx3_engine:
                logger.error("pyttsx3 not available")
                return False
        
        try:
            with self._pyttsx3_lock:
                logger.debug(f"Speaking with pyttsx3: '{text[:50]}...'")
                
                if wait:
                    self.pyttsx3_engine.say(text)
                    self.pyttsx3_engine.runAndWait()
                else:
                    # Non-blocking mode
                    self.pyttsx3_engine.say(text)
                    threading.Thread(target=self.pyttsx3_engine.runAndWait).start()
                
                logger.info(f"pyttsx3 spoke: '{text}'")
                return True
                
        except Exception as e:
            logger.error(f"pyttsx3 error: {e}")
            return False
    
    def set_language(self, language: str):
        """Change TTS language (e.g., 'en', 'hi')"""
        self.language = language
        logger.info(f"TTS language changed to {language}")
    
    def set_rate(self, rate: int):
        """Change speech rate (words per minute)"""
        self.rate = rate
        if self.pyttsx3_engine:
            with self._pyttsx3_lock:
                self.pyttsx3_engine.setProperty('rate', rate)
        logger.info(f"TTS rate changed to {rate}")
    
    def set_volume(self, volume: float):
        """Change volume (0.0 to 1.0)"""
        self.volume = max(0.0, min(1.0, volume))
        if self.pyttsx3_engine:
            with self._pyttsx3_lock:
                self.pyttsx3_engine.setProperty('volume', self.volume)
        logger.info(f"TTS volume changed to {self.volume}")
    
    def stop(self):
        """Stop current speech"""
        try:
            from pygame import mixer
            if mixer.get_init():
                mixer.music.stop()
        except:
            pass
        
        if self.pyttsx3_engine:
            with self._pyttsx3_lock:
                self.pyttsx3_engine.stop()
    
    def clear_cache(self):
        """Clear all cached TTS audio"""
        if not self.cache_enabled:
            return
        
        try:
            for cache_file in self.cache_dir.glob('*.mp3'):
                cache_file.unlink()
            logger.info("TTS cache cleared")
        except Exception as e:
            logger.error(f"Cache clear error: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        self.stop()
        if self.pyttsx3_engine:
            try:
                with self._pyttsx3_lock:
                    try:
                        self.pyttsx3_engine.stop()
                    except:
                        pass
                    # Properly delete the engine to avoid cleanup warnings
                    try:
                        del self.pyttsx3_engine
                    except:
                        pass
                self.pyttsx3_engine = None
            except:
                pass
        logger.info("HybridTTS cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create TTS instance
    tts = HybridTTS(config)
    
    print("\n=== Hybrid TTS Test ===")
    
    # Test online TTS
    print("\nTest 1: Online TTS")
    tts.speak("Hello, this is a test of the hybrid text to speech system.")
    
    # Test cached speech
    print("\nTest 2: Cached speech (should be faster)")
    tts.speak("Hello, this is a test of the hybrid text to speech system.")
    
    # Test offline fallback
    print("\nTest 3: Offline TTS")
    tts.gtts_available = False  # Force offline
    tts.speak("This is using offline text to speech.")
    
    tts.cleanup()
