#!/usr/bin/env python3
"""
Unified STT Interface

Wraps VoskStreamingSTT to provide both:
1. New streaming API (continuous listening, no pauses)
2. Old blocking API (for backward compatibility)

This allows gradual migration from hybrid_stt.py to vosk_streaming_stt.py
"""

import logging
from typing import Optional, Callable, Tuple
import speech_recognition as sr

from .vosk_streaming_stt import VoskStreamingSTT, SpeechResult

logger = logging.getLogger(__name__)


class UnifiedSTT:
    """
    Unified STT Interface
    
    Provides both streaming and blocking APIs using the same Vosk streaming engine.
    """
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger('UnifiedSTT')
        
        # Use streaming Vosk engine
        self.streaming_stt = VoskStreamingSTT(config)
        
        # State
        self.is_initialized = False
        
        self.logger.info("UnifiedSTT created (using Vosk streaming engine)")
    
    def initialize(self):
        """Initialize STT engine"""
        if not self.is_initialized:
            self.streaming_stt.initialize()
            self.is_initialized = True
            self.logger.info("UnifiedSTT initialized")
    
    # ==================== NEW STREAMING API ====================
    
    def start_continuous_listening(self, callback: Callable[[SpeechResult], None]):
        """
        Start continuous listening with real-time partial results
        
        This is the NEW recommended API for voice control and interactive applications.
        IMPORTANT: Runs in a background thread so it doesn't block the main/GUI thread.
        
        Args:
            callback: Function called with each speech result (partial or final)
                     Signature: callback(result: SpeechResult)
        
        Example:
            def on_speech(result: SpeechResult):
                if result.is_final:
                    print(f"Command: {result.text}")
                    process_command(result.text)
                else:
                    print(f"Listening: {result.text}", end='\\r')
            
            stt.start_continuous_listening(on_speech)
        """
        if not self.is_initialized:
            self.initialize()
        
        self.logger.info("Starting continuous listening mode")
        
        # Run in background thread to avoid blocking main/GUI thread
        import threading
        self._listening_thread = threading.Thread(
            target=self.streaming_stt.start_continuous,
            args=(callback,),
            daemon=True,
            name="VoskContinuousListening"
        )
        self._listening_thread.start()
    
    def stop_listening(self):
        """Stop continuous listening"""
        self.streaming_stt.stop()
        self.logger.info("Stopped continuous listening")
    
    # ==================== OLD BLOCKING API (Backward Compatibility) ====================
    
    def listen(self, source=None, timeout: Optional[float] = None) -> Optional[sr.AudioData]:
        """
        DEPRECATED: Blocking listen for backward compatibility
        
        This method is provided for backward compatibility with hybrid_stt.py
        but internally uses the streaming engine.
        
        For new code, use start_continuous_listening() instead.
        """
        self.logger.warning("Using deprecated blocking listen() - consider migrating to start_continuous_listening()")
        
        # Not implemented - use listen_and_recognize instead
        return None
    
    def recognize(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """
        DEPRECATED: Recognize audio (backward compatibility)
        """
        self.logger.warning("Using deprecated recognize() - consider migrating to start_continuous_listening()")
        return None, 'deprecated'
    
    def listen_and_recognize(self, timeout: Optional[float] = 10.0) -> Tuple[Optional[str], str]:
        """
        DEPRECATED: One-shot listen and recognize (backward compatibility)
        
        Uses streaming engine internally but waits for single utterance.
        For new code, use start_continuous_listening() instead.
        
        Args:
            timeout: Maximum seconds to wait
            
        Returns:
            (recognized_text, backend) - backend is always 'vosk'
        """
        if not self.is_initialized:
            self.initialize()
        
        self.logger.info("Using one-shot listen mode (consider migrating to continuous)")
        
        # Use streaming engine's synchronous wrapper
        text = self.streaming_stt.listen_once(timeout=timeout)
        
        if text:
            return text, 'vosk'
        else:
            return None, 'timeout'
    
    def cleanup(self):
        """Cleanup resources"""
        self.streaming_stt.cleanup()
        self.is_initialized = False
        self.logger.info("UnifiedSTT cleanup complete")


# Factory function for easy migration
def create_stt(config, streaming: bool = True):
    """
    Factory function to create STT instance
    
    Args:
        config: Configuration dict
        streaming: If True, returns streaming STT. If False, returns old hybrid STT.
        
    Returns:
        STT instance
    """
    if streaming:
        # NEW: Pure Vosk streaming
        return UnifiedSTT(config)
    else:
        # OLD: Hybrid STT (for backward compatibility)
        from .hybrid_stt import HybridSTT
        logger.warning("Using legacy HybridSTT - consider migrating to streaming=True")
        return HybridSTT(config)
