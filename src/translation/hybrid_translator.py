"""
Hybrid Translation Module
Supports Google Translate (primary), LibreTranslate (fallback), Argos (offline)
"""

import logging
from typing import Optional, Tuple
import time

logger = logging.getLogger(__name__)


class HybridTranslator:
    def __init__(self, config: dict):
        """
        Initialize hybrid translator
        
        Args:
            config: Configuration dict
        """
        self.config = config
        trans_cfg = config.get('translation', {})
        
        # Configuration
        self.mode = trans_cfg.get('mode', 'hybrid')
        self.source_lang = trans_cfg.get('source_lang', 'hi')
        self.target_lang = trans_cfg.get('target_lang', 'en')
        
        # Backend availability
        self.google_available = False
        self.libretranslate_available = False
        self.argos_available = False
        
        # Initialize backends
        self._init_backends()
        
        logger.info(f"HybridTranslator initialized: mode={self.mode}")
    
    def _init_backends(self):
        """Initialize translation backends"""
        # Google Translate (via deep_translator)
        online_cfg = self.config.get('translation', {}).get('online', {})
        if online_cfg.get('google', {}).get('enabled', True):
            try:
                from deep_translator import GoogleTranslator
                self.google_translator = GoogleTranslator
                self.google_available = True
                logger.info("Google Translate available (deep_translator)")
            except ImportError:
                logger.warning("deep_translator not installed")
            except Exception as e:
                logger.warning(f"Google Translate init failed: {e}")
        
        # LibreTranslate
        if online_cfg.get('libretranslate', {}).get('enabled', False):
            try:
                import httpx
                url = online_cfg.get('libretranslate', {}).get('url', 'https://libretranslate.com')
                # Test connectivity
                response = httpx.get(f"{url}/languages", timeout=5.0)
                if response.status_code == 200:
                    self.libretranslate_url = url
                    self.libretranslate_available = True
                    logger.info("LibreTranslate available")
            except Exception as e:
                logger.warning(f"LibreTranslate not available: {e}")
        
        # Argos Translate (offline)
        offline_cfg = self.config.get('translation', {}).get('offline', {})
        if offline_cfg.get('enabled', False):
            try:
                import argostranslate.package
                import argostranslate.translate
                self.argos_translate = argostranslate.translate
                self.argos_available = True
                logger.info("Argos Translate available (offline)")
            except ImportError:
                logger.warning("argostranslate not installed")
    
    def translate(self, text: str, source: Optional[str] = None, 
                 target: Optional[str] = None) -> Tuple[Optional[str], str]:
        """
        Translate text using hybrid approach
        
        Args:
            text: Text to translate
            source: Source language code (default from config)
            target: Target language code (default from config)
            
        Returns:
            Tuple of (translated_text, backend_used)
        """
        if not text or not text.strip():
            return None, 'none'
        
        source = source or self.source_lang
        target = target or self.target_lang
        
        # If same language, no translation needed
        if source == target:
            return text, 'none'
        
        if self.mode == 'offline':
            return self._translate_argos(text, source, target)
        
        if self.mode == 'online':
            return self._translate_online(text, source, target)
        
        # Hybrid mode: try online first, fall back to offline
        translated, backend = self._translate_online(text, source, target)
        if translated:
            return translated, backend
        
        logger.warning("Online translation failed, falling back to offline")
        return self._translate_argos(text, source, target)
    
    def _translate_online(self, text: str, source: str, 
                         target: str) -> Tuple[Optional[str], str]:
        """Try online translation"""
        # Try Google Translate first
        if self.google_available:
            result = self._translate_google(text, source, target)
            if result[0]:
                return result
        
        # Fall back to LibreTranslate
        if self.libretranslate_available:
            result = self._translate_libretranslate(text, source, target)
            if result[0]:
                return result
        
        return None, 'none'
    
    def _translate_google(self, text: str, source: str, 
                         target: str) -> Tuple[Optional[str], str]:
        """Translate using Google Translate (via deep_translator)"""
        try:
            translator = self.google_translator(source=source, target=target)
            translated = translator.translate(text)
            logger.info(f"Google Translate: '{text[:50]}...' -> '{translated[:50]}...'")
            return translated, 'google'
        except Exception as e:
            logger.error(f"Google Translate error: {e}")
            self.google_available = False
            return None, 'google'
    
    def _translate_libretranslate(self, text: str, source: str, 
                                  target: str) -> Tuple[Optional[str], str]:
        """Translate using LibreTranslate"""
        try:
            import httpx
            
            payload = {
                'q': text,
                'source': source,
                'target': target,
                'format': 'text'
            }
            
            response = httpx.post(
                f"{self.libretranslate_url}/translate",
                json=payload,
                timeout=10.0
            )
            response.raise_for_status()
            
            data = response.json()
            translated = data.get('translatedText', '')
            
            if translated:
                logger.info(f"LibreTranslate: '{text[:50]}...' -> '{translated[:50]}...'")
                return translated, 'libretranslate'
            
            return None, 'libretranslate'
            
        except Exception as e:
            logger.error(f"LibreTranslate error: {e}")
            return None, 'libretranslate'
    
    def _translate_argos(self, text: str, source: str, 
                        target: str) -> Tuple[Optional[str], str]:
        """Translate using Argos (offline)"""
        if not self.argos_available:
            logger.error("Argos Translate not available")
            return None, 'argos'
        
        try:
            translated = self.argos_translate.translate(text, source, target)
            if translated:
                logger.info(f"Argos Translate: '{text[:50]}...' -> '{translated[:50]}...'")
                return translated, 'argos'
            return None, 'argos'
        except Exception as e:
            logger.error(f"Argos Translate error: {e}")
            return None, 'argos'
    
    def detect_language(self, text: str) -> Optional[str]:
        """
        Detect language of text
        
        Args:
            text: Text to analyze
            
        Returns:
            Language code or None
        """
        if not text or not text.strip():
            return None
        
        try:
            if self.google_available:
                from deep_translator import single_detection
                lang = single_detection(text, api_key=None)
                return lang
        except Exception as e:
            logger.error(f"Language detection error: {e}")
        
        return None
    
    def set_languages(self, source: str, target: str):
        """Set source and target languages"""
        self.source_lang = source
        self.target_lang = target
        logger.info(f"Languages set: {source} -> {target}")
    
    def swap_languages(self):
        """Swap source and target languages"""
        self.source_lang, self.target_lang = self.target_lang, self.source_lang
        logger.info(f"Languages swapped: {self.source_lang} -> {self.target_lang}")
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'google_translator'):
            self.google_translator = None
        logger.info("HybridTranslator cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create translator
    translator = HybridTranslator(config)
    
    print("\n=== Hybrid Translation Test ===\n")
    
    # Test translations
    tests = [
        ("Hello, how are you?", "en", "hi"),
        ("मैं ठीक हूं, धन्यवाद", "hi", "en"),
        ("What's in front of me?", "en", "hi"),
        ("मेरी चाबियाँ कहां हैं?", "hi", "en"),
    ]
    
    for text, src, tgt in tests:
        translated, backend = translator.translate(text, src, tgt)
        if translated:
            print(f"{src} -> {tgt} ({backend}):")
            print(f"  Original: {text}")
            print(f"  Translated: {translated}")
        else:
            print(f"Translation failed: {text}")
        print()
    
    # Test language detection
    test_text = "नमस्ते"
    detected = translator.detect_language(test_text)
    print(f"Detected language of '{test_text}': {detected}")
    
    translator.cleanup()
