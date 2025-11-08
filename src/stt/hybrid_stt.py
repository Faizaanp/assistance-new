"""
Hybrid Speech-to-Text Module
Intelligently uses online (Google/Whisper) or offline (Vosk) STT based on availability
"""

import speech_recognition as sr
import logging
from typing import Optional, Tuple
import time
import os
import io
import wave
import requests
import threading
import json

logger = logging.getLogger(__name__)


class IPWebcamMicrophone:
    """
    Wrapper for IP Webcam audio that works with speech_recognition
    
    Note: This downloads audio chunks from IP webcam for recognition.
    The continuous streaming approach doesn't work well with speech_recognition's
    expectation of discrete audio capture sessions.
    """
    def __init__(self, audio_url: str):
        self.audio_url = audio_url
        logger.info(f"IPWebcamMicrophone initialized: {audio_url}")
    
    def __enter__(self):
        """Context manager entry - nothing to initialize"""
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        """Context manager exit - nothing to cleanup"""
        pass


class HybridSTT:
    def __init__(self, config: dict):
        """
        Initialize hybrid STT with online and offline backends
        
        Args:
            config: Configuration dict with stt settings
        """
        self.config = config
        self.recognizer = sr.Recognizer()
        self.microphone = None
        
        # Configuration
        stt_cfg = config.get('stt', {})
        self.mode = stt_cfg.get('mode', 'hybrid')
        self.primary = stt_cfg.get('primary', 'google')
        self.fallback = stt_cfg.get('fallback', 'vosk')
        self.language = stt_cfg.get('language', 'en-IN')
        
        # Recognizer settings (CRITICAL: Lower threshold for better capture)
        self.recognizer.energy_threshold = stt_cfg.get('energy_threshold', 400)  # Lower = more sensitive
        self.recognizer.dynamic_energy_threshold = stt_cfg.get('dynamic_energy_threshold', True)
        self.recognizer.pause_threshold = stt_cfg.get('pause_threshold', 1.5)  # Longer pause to get full sentence
        self.recognizer.phrase_time_limit = stt_cfg.get('phrase_time_limit', 10.0)  # Allow longer phrases
        
        # Backend availability
        self.google_available = False
        self.whisper_available = False
        self.vosk_available = False
        self.vosk_recognizer = None
        
        # Initialize backends
        self._init_backends()
        
        logger.info(f"HybridSTT initialized: mode={self.mode}, primary={self.primary}")
    
    def _init_backends(self):
        """Initialize and check availability of STT backends"""
        # Google is always available if internet works
        self.google_available = self._check_internet()
        
        # Whisper via Hugging Face (optional)
        whisper_cfg = self.config.get('stt', {}).get('whisper', {})
        if whisper_cfg.get('enabled', False):
            try:
                # Check if transformers is available
                import transformers
                self.whisper_available = True
                logger.info("Whisper backend available")
            except ImportError:
                logger.warning("Whisper backend not available (transformers not installed)")
        
        # Vosk (lazy loading)
        vosk_cfg = self.config.get('stt', {}).get('vosk', {})
        if not vosk_cfg.get('lazy_load', True) or self.mode == 'offline':
            self._load_vosk()
    
    def _check_internet(self) -> bool:
        """Check internet connectivity for online STT"""
        try:
            import httpx
            response = httpx.get('https://www.google.com', timeout=2.0)
            return response.status_code == 200
        except Exception:
            return False
    
    def _load_vosk(self):
        """Load Vosk model for offline recognition"""
        if self.vosk_available:
            return  # Already loaded
        
        try:
            import vosk
            # Suppress Vosk verbose logging
            vosk.SetLogLevel(-1)  # -1 = no logs, 0 = errors only
            
            vosk_cfg = self.config.get('stt', {}).get('vosk', {})
            model_path = vosk_cfg.get('model_path', 'models/vosk-model-small-en-us-0.15')
            
            if not os.path.exists(model_path):
                logger.error(f"Vosk model not found at {model_path}")
                return
            
            logger.info(f"Loading Vosk model from {model_path}...")
            vosk_model = vosk.Model(model_path)
            self.vosk_recognizer = vosk.KaldiRecognizer(vosk_model, 16000)
            
            # Enable word timestamps for better quality
            try:
                self.vosk_recognizer.SetWords(True)
            except:
                pass
            
            # Store model reference for creating fresh recognizers
            self.vosk_recognizer.model = vosk_model
            
            self.vosk_available = True
            logger.info(f"Vosk offline STT loaded successfully (model: {os.path.basename(model_path)})")
        except Exception as e:
            logger.error(f"Failed to load Vosk: {e}")
            import traceback
            traceback.print_exc()
    
    def listen(self, source=None, timeout: Optional[float] = None) -> Optional[sr.AudioData]:
        """
        Listen for audio from microphone or IP webcam
        
        Args:
            source: Audio source (Microphone or IPWebcamAudioSource)
            timeout: Timeout in seconds
            
        Returns:
            AudioData or None if timeout/error
        """
        if source is None:
            if self.microphone is None:
                # Check if using IP webcam audio
                ipcam_cfg = self.config.get('ipcam', {})
                if ipcam_cfg.get('enabled', False) and ipcam_cfg.get('use_audio', False):
                    audio_url = ipcam_cfg.get('audio_url')
                    if audio_url:
                        logger.info(f"Using IP webcam audio: {audio_url}")
                        try:
                            self.microphone = IPWebcamMicrophone(audio_url)
                        except Exception as e:
                            logger.warning(f"Failed to use IP webcam audio, falling back to PC microphone: {e}")
                            self.microphone = sr.Microphone()
                    else:
                        logger.warning("IP webcam enabled but no audio_url configured, using PC microphone")
                        self.microphone = sr.Microphone()
                else:
                    # Use PC microphone
                    self.microphone = sr.Microphone()
                    logger.info("Using PC microphone for voice input")
            
            source = self.microphone
        
        # Special handling for IP webcam audio
        if isinstance(source, IPWebcamMicrophone):
            return self._listen_ipcam(source, timeout)
        
        # Standard microphone handling
        try:
            with source as mic:
                logger.debug("Adjusting for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(mic, duration=0.5)
                logger.info("Listening...")
                audio = self.recognizer.listen(mic, timeout=timeout, 
                                               phrase_time_limit=self.recognizer.phrase_time_limit)
                return audio
        except sr.WaitTimeoutError:
            logger.warning("Listen timeout")
            return None
        except Exception as e:
            logger.error(f"Error listening: {e}")
            return None
    
    def _listen_ipcam(self, source: 'IPWebcamMicrophone', timeout: Optional[float]) -> Optional[sr.AudioData]:
        """
        Listen to IP webcam audio using continuous streaming (matching project remake implementation)
        
        Args:
            source: IPWebcamMicrophone instance
            timeout: Maximum time to wait for audio
            
        Returns:
            AudioData or None if failed
        """
        try:
            logger.info("Capturing audio from IP webcam (streaming)...")
            
            # Open streaming connection
            response = requests.get(source.audio_url, stream=True, timeout=10)
            
            if response.status_code != 200:
                logger.error(f"Failed to get IP webcam audio: HTTP {response.status_code}")
                return None
            
            # Read WAV header (44 bytes)
            header = response.raw.read(44)
            if len(header) < 44:
                logger.error("Failed to read WAV header from IP webcam")
                return None
            
            # Parse WAV header to get sample rate and format
            import struct
            try:
                channels = struct.unpack('<H', header[22:24])[0]
                sample_rate = struct.unpack('<I', header[24:28])[0]
                bits_per_sample = struct.unpack('<H', header[34:36])[0]
                sample_width = bits_per_sample // 8
                
                logger.info(f"IP webcam audio: {sample_rate}Hz, {channels}ch, {bits_per_sample}bit")
            except:
                # Defaults
                channels, sample_rate, sample_width = 1, 44100, 2
            
            # Read audio chunks (5 seconds worth)
            duration = min(timeout if timeout else 5, 10)
            bytes_per_frame = sample_width * channels
            target_frames = int(sample_rate * duration)
            target_bytes = target_frames * bytes_per_frame
            
            audio_data = b''
            chunk_size = 4096
            
            while len(audio_data) < target_bytes:
                chunk = response.raw.read(chunk_size)
                if not chunk:
                    break
                audio_data += chunk
            
            response.close()
            
            # Trim to exact duration
            audio_data = audio_data[:target_bytes]
            
            if len(audio_data) == 0:
                logger.warning("No audio data captured from IP webcam")
                return None
            
            # Create AudioData object
            audio = sr.AudioData(audio_data, sample_rate, sample_width)
            logger.info(f"Captured {len(audio_data)} bytes of IP webcam audio")
            return audio
                
        except requests.Timeout:
            logger.warning("IP webcam audio timeout")
            return None
        except Exception as e:
            logger.error(f"Error capturing IP webcam audio: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def recognize(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """
        Recognize speech from audio using hybrid approach
        
        Args:
            audio: AudioData to recognize
            
        Returns:
            Tuple of (recognized_text, backend_used)
        """
        # Vosk-only mode (most reliable, no Google fallback)
        if self.mode == 'vosk_only' or not self.config.get('stt', {}).get('use_google', True):
            return self._recognize_vosk(audio)
        
        if self.mode == 'offline':
            return self._recognize_vosk(audio)
        
        if self.mode == 'online':
            return self._recognize_online(audio)
        
        # Hybrid mode: try online first, fall back to offline
        text, backend = self._recognize_online(audio)
        if text:
            return text, backend
        
        logger.warning("Online recognition failed, falling back to offline")
        return self._recognize_vosk(audio)
    
    def _recognize_online(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """Try online recognition (Google or Whisper)"""
        if self.primary == 'google' and self.google_available:
            return self._recognize_google(audio)
        elif self.primary == 'whisper' and self.whisper_available:
            return self._recognize_whisper(audio)
        elif self.google_available:  # Fallback to google
            return self._recognize_google(audio)
        
        return None, 'none'
    
    def _recognize_google(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """Recognize using Google Speech Recognition API"""
        try:
            logger.debug("Recognizing with Google STT...")
            
            # Add retry logic for better reliability
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    text = self.recognizer.recognize_google(audio, language=self.language)
                    break
                except sr.RequestError as e:
                    if attempt < max_retries - 1:
                        logger.debug(f"Google API error (attempt {attempt + 1}), retrying...")
                        time.sleep(0.3)
                    else:
                        raise
            
            # Filter out noise and very short results (but be less strict)
            if text:
                text = text.strip()
                # Only ignore extremely short results (1-2 chars)
                if len(text) < 2:
                    logger.debug(f"Google result too short: '{text}'")
                    return None, 'google'
                # Ignore only obvious noise words
                noise_words = {'uh', 'um', 'ah', 'mm', 'huh'}
                if text.lower() in noise_words:
                    logger.debug(f"Google recognized noise word: '{text}'")
                    return None, 'google'
            
            if text:
                logger.info(f"Google STT: '{text}'")
            else:
                logger.debug("Google returned empty result")
            return text, 'google'
        except sr.UnknownValueError:
            logger.debug("Google could not understand audio")
            return None, 'google'
        except sr.RequestError as e:
            logger.warning(f"Google API error: {e}")
            self.google_available = False  # Mark as unavailable
            return None, 'google'
        except Exception as e:
            logger.error(f"Google recognition error: {e}")
            return None, 'google'
    
    def _recognize_whisper(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """Recognize using Whisper via Hugging Face"""
        try:
            logger.debug("Recognizing with Whisper STT...")
            # TODO: Implement Whisper recognition using transformers pipeline
            # For now, placeholder
            logger.warning("Whisper STT not yet implemented")
            return None, 'whisper'
        except Exception as e:
            logger.error(f"Whisper recognition error: {e}")
            return None, 'whisper'
    
    def _recognize_vosk(self, audio: sr.AudioData) -> Tuple[Optional[str], str]:
        """Recognize using Vosk offline with improved processing"""
        if not self.vosk_available:
            # Try to load Vosk if not loaded
            self._load_vosk()
            if not self.vosk_available:
                logger.error("Vosk not available for offline recognition")
                return None, 'vosk'
        
        try:
            logger.debug("Recognizing with Vosk STT...")
            # Convert audio to 16kHz mono PCM
            audio_data = audio.get_wav_data(convert_rate=16000)
            
            # Skip WAV header (44 bytes)
            import wave
            import io
            with wave.open(io.BytesIO(audio_data), 'rb') as wf:
                pcm_data = wf.readframes(wf.getnframes())
            
            # Create a fresh recognizer for each recognition (better accuracy)
            import vosk
            rec = vosk.KaldiRecognizer(self.vosk_recognizer.model, 16000)
            
            # Try to enable word-level timestamps for better quality
            try:
                rec.SetWords(True)
            except:
                pass
            
            # Process audio data
            if rec.AcceptWaveform(pcm_data):
                result = rec.Result()
            else:
                # Get partial result as final if no full result
                result = rec.FinalResult()
            
            import json
            result_dict = json.loads(result)
            text = result_dict.get('text', '')
            
            if text:
                # Filter out single letters, short noise words, or empty results
                text = text.strip()
                
                # Ignore very short results (likely noise)
                if len(text) < 3:
                    logger.debug(f"Vosk result too short (likely noise): '{text}'")
                    return None, 'vosk'
                
                # Ignore common noise words and filler words that Vosk picks up from silence
                noise_words = {
                    'huh', 'uh', 'um', 'ah', 'hmm', 'mm', 'oh', 'eh', 'a', 'i',
                    'the', 'and', 'to', 'of', 'in', 'it', 'is', 'be', 'on',  # Background noise often triggers these
                    'yeah', 'yes', 'no', 'okay', 'ok', 'hi', 'hello', 'hey'  # Only when isolated
                }
                
                # Valid single-word commands (exceptions to 2-word rule)
                valid_single_commands = {
                    'exit', 'quit', 'stop', 'help', 'pause', 'resume',
                    'mute', 'unmute', 'louder', 'quieter', 'status'
                }
                
                # Check if it's ONLY a noise word (not part of a phrase)
                words = text.lower().split()
                if len(words) == 1:
                    word = words[0]
                    # Allow valid single-word commands
                    if word in valid_single_commands:
                        logger.info(f"Vosk STT: '{text}' (single-word command)")
                        return text, 'vosk'
                    # Block noise words
                    if word in noise_words:
                        logger.debug(f"Vosk recognized noise word: '{text}' - ignoring")
                        return None, 'vosk'
                    # Block other single words (likely noise)
                    logger.debug(f"Vosk result too short (single word): '{text}' - ignoring")
                    return None, 'vosk'
                
                logger.info(f"Vosk STT: '{text}'")
                return text, 'vosk'
            else:
                logger.debug("Vosk could not understand audio")
                return None, 'vosk'
        except Exception as e:
            logger.error(f"Vosk recognition error: {e}")
            import traceback
            traceback.print_exc()
            return None, 'vosk'
    
    def listen_and_recognize(self, timeout: Optional[float] = None) -> Tuple[Optional[str], str]:
        """
        Convenience method to listen and recognize in one call
        
        Args:
            timeout: Timeout for listening
            
        Returns:
            Tuple of (recognized_text, backend_used)
        """
        audio = self.listen(timeout=timeout)
        if audio is None:
            return None, 'timeout'
        
        return self.recognize(audio)
    
    def listen_continuous(self, callback, source=None, chunk_duration=0.5):
        """
        Continuous listening using Vosk streaming (like project remake)
        Processes audio in small chunks without waiting for pauses
        
        Args:
            callback: Function to call with partial and final results (text, is_final)
            source: Audio source (if None, uses microphone)
            chunk_duration: Duration of each audio chunk in seconds
            
        Usage:
            def handle_result(text, is_final):
                if is_final:
                    print(f"Final: {text}")
                else:
                    print(f"Partial: {text}", end='\r')
            
            stt.listen_continuous(handle_result)
        """
        import pyaudio
        import queue
        import threading
        
        if self.vosk_recognizer is None:
            logger.error("Vosk model not loaded, cannot use continuous listening")
            return
        
        # Audio settings
        sample_rate = 16000
        chunk_size = int(sample_rate * chunk_duration)
        
        # Queue for audio chunks
        audio_queue = queue.Queue()
        
        # Recording flag
        stop_flag = threading.Event()
        
        def audio_callback(in_data, frame_count, time_info, status):
            """PyAudio callback to capture audio chunks"""
            audio_queue.put(in_data)
            return (in_data, pyaudio.paContinue)
        
        # Start PyAudio stream
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size,
            stream_callback=audio_callback
        )
        
        logger.info("Continuous listening started (Vosk streaming)...")
        stream.start_stream()
        
        try:
            while stream.is_active() and not stop_flag.is_set():
                try:
                    # Get audio chunk from queue (non-blocking with timeout)
                    data = audio_queue.get(timeout=0.1)
                    
                    # Feed to Vosk
                    if self.vosk_recognizer.AcceptWaveform(data):
                        # Final result (sentence complete)
                        result = json.loads(self.vosk_recognizer.Result())
                        text = result.get('text', '').strip()
                        
                        if text:
                            # Apply noise filtering
                            words = text.lower().split()
                            
                            # Define noise words (same as in recognize method)
                            noise_words = {
                                'the', 'a', 'an', 'i', 'you', 'we', 'they',
                                'uh', 'um', 'ah', 'mm', 'huh', 'hmm',
                                'er', 'like', 'so', 'well', 'okay', 'ok',
                                'is', 'are', 'was', 'were', 'be', 'been',
                                'have', 'has', 'had', 'do', 'does', 'did',
                                'it', 'he', 'she', 'my', 'your', 'our', 'their',
                                'this', 'that', 'these', 'those', 'to', 'for'
                            }
                            
                            # Filter noise words
                            if len(words) == 1 and words[0] in noise_words:
                                continue
                            
                            # Require 2+ words unless whitelisted
                            if len(words) < 2 and text.lower() not in ['yes', 'no', 'stop', 'pause', 'resume', 'list', 'clear']:
                                continue
                            
                            callback(text, is_final=True)
                    else:
                        # Partial result (user still speaking)
                        partial = json.loads(self.vosk_recognizer.PartialResult())
                        text = partial.get('partial', '').strip()
                        
                        if text:
                            callback(text, is_final=False)
                
                except queue.Empty:
                    continue
                except KeyboardInterrupt:
                    logger.info("Stopping continuous listening...")
                    stop_flag.set()
                    break
        
        finally:
            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()
            logger.info("Continuous listening stopped")
    
    def set_language(self, language: str):
        """Change recognition language (e.g., 'en-IN', 'hi-IN')"""
        self.language = language
        logger.info(f"STT language changed to {language}")
    
    def cleanup(self):
        """Clean up resources"""
        if self.vosk_recognizer:
            self.vosk_recognizer = None
        logger.info("HybridSTT cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create STT instance
    stt = HybridSTT(config)
    
    print("\n=== Hybrid STT Test ===")
    print("Speak something...")
    
    text, backend = stt.listen_and_recognize(timeout=10)
    
    if text:
        print(f"\nRecognized ({backend}): {text}")
    else:
        print(f"\nNo speech recognized (backend: {backend})")
    
    stt.cleanup()
