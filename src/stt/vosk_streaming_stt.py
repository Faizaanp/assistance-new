#!/usr/bin/env python3
"""
Pure Vosk Streaming STT (Based on Project Remake)

Continuous streaming speech recognition using Vosk's AcceptWaveform API.
No blocking, no pauses required, real-time partial results.
"""

import json
import logging
import time
import queue
import threading
import requests
import struct
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pyaudio
from vosk import Model, KaldiRecognizer

logger = logging.getLogger(__name__)


@dataclass
class SpeechResult:
    """Speech recognition result"""
    text: str
    confidence: float
    is_final: bool  # True for complete sentence, False for partial
    timestamp: datetime
    source: str = 'vosk'


class VoskStreamingSTT:
    """
    Pure Vosk Streaming STT
    
    Uses AcceptWaveform API for continuous audio processing without pauses.
    Shows real-time partial results as user speaks.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger('VoskStreamingSTT')
        
        # Vosk model
        self.vosk_model: Optional[Model] = None
        self.vosk_recognizer: Optional[KaldiRecognizer] = None
        
        # Audio settings
        self.sample_rate = config.get('stt', {}).get('vosk', {}).get('sample_rate', 16000)
        self.chunk_duration = 0.3  # Process 300ms chunks
        self.chunk_size = int(self.sample_rate * self.chunk_duration)
        
        # PyAudio
        self.audio = None
        self.stream = None
        
        # State
        self.is_running = False
        self.audio_queue = queue.Queue()
        
        # IP webcam audio settings
        self.use_ipcam_audio = False
        self.ipcam_audio_url = None
        self._check_ipcam_config()
        
        # Noise filtering
        self.noise_words = {
            'the', 'a', 'an', 'i', 'you', 'we', 'they',
            'uh', 'um', 'ah', 'mm', 'huh', 'hmm',
            'er', 'like', 'so', 'well', 'okay', 'ok',
            'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did',
            'it', 'he', 'she', 'my', 'your', 'our', 'their',
            'this', 'that', 'these', 'those', 'to', 'for'
        }
        
        # Single-word commands that are allowed
        self.allowed_single_words = {
            'yes', 'no', 'stop', 'pause', 'resume', 
            'list', 'clear', 'help', 'exit', 'quit'
        }
        
        self.logger.info(f"VoskStreamingSTT initialized (sample_rate={self.sample_rate}Hz)")
    
    def _check_ipcam_config(self):
        """Check if IP webcam audio should be used"""
        ipcam_cfg = self.config.get('ipcam', {})
        if ipcam_cfg.get('enabled', False) and ipcam_cfg.get('use_audio', False):
            audio_url = ipcam_cfg.get('audio_url')
            if audio_url:
                self.use_ipcam_audio = True
                self.ipcam_audio_url = audio_url
                self.logger.info(f"IP webcam audio configured: {audio_url}")
            else:
                self.logger.warning("IP webcam enabled but no audio_url configured")
        else:
            self.logger.info("Using system microphone")
    
    def initialize(self):
        """Load Vosk model"""
        try:
            model_path = self.config.get('stt', {}).get('vosk', {}).get('model_path')
            
            if not model_path:
                raise ValueError("Vosk model path not configured")
            
            self.logger.info(f"Loading Vosk model from {model_path}...")
            self.vosk_model = Model(model_path)
            
            # Create recognizer
            self.vosk_recognizer = KaldiRecognizer(self.vosk_model, self.sample_rate)
            self.vosk_recognizer.SetWords(True)  # Get word-level info
            
            self.logger.info("Vosk model loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to load Vosk model: {e}")
            raise
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback - captures audio chunks continuously"""
        if status:
            self.logger.warning(f"Audio callback status: {status}")
        
        # Put audio chunk in queue for processing
        self.audio_queue.put(in_data)
        
        return (in_data, pyaudio.paContinue)
    
    def _ipcam_audio_thread(self):
        """Thread to stream audio from IP webcam - continuous streaming without cuts"""
        self.logger.info(f"Starting IP webcam audio stream: {self.ipcam_audio_url}")
        
        retry_count = 0
        max_retries = 3
        
        while self.is_running and retry_count < max_retries:
            try:
                # Open persistent streaming connection (key: stream=True keeps connection alive)
                self.logger.info("Opening persistent audio stream connection...")
                response = requests.get(self.ipcam_audio_url, stream=True, timeout=10)
                
                if response.status_code != 200:
                    self.logger.error(f"Failed to get IP webcam audio: HTTP {response.status_code}")
                    retry_count += 1
                    time.sleep(2)
                    continue
                
                # Read WAV header (44 bytes) - only once at start
                self.logger.info("Reading WAV header...")
                header = response.raw.read(44)
                if len(header) < 44:
                    self.logger.error("Failed to read WAV header from IP webcam")
                    retry_count += 1
                    time.sleep(2)
                    continue
                
                # Parse WAV header
                try:
                    channels = struct.unpack('<H', header[22:24])[0]
                    ipcam_sample_rate = struct.unpack('<I', header[24:28])[0]
                    bits_per_sample = struct.unpack('<H', header[34:36])[0]
                    sample_width = bits_per_sample // 8
                    
                    self.logger.info(f"IP webcam audio: {ipcam_sample_rate}Hz, {channels}ch, {bits_per_sample}bit")
                except Exception as e:
                    self.logger.error(f"Failed to parse WAV header: {e}")
                    retry_count += 1
                    time.sleep(2)
                    continue
                
                # Calculate chunk size for smooth streaming
                # Use smaller chunks (~0.3s) to reduce latency and prevent cuts
                bytes_per_frame = sample_width * channels
                frames_per_chunk = int(ipcam_sample_rate * self.chunk_duration)
                ipcam_chunk_size = frames_per_chunk * bytes_per_frame
                
                self.logger.info(f"Streaming audio in {ipcam_chunk_size} byte chunks ({self.chunk_duration}s each)")
                
                # Reset retry counter on successful connection
                retry_count = 0
                chunk_count = 0
                
                # Stream audio chunks continuously from persistent connection
                while self.is_running:
                    # Read chunk from stream (this blocks until data available)
                    chunk = response.raw.read(ipcam_chunk_size)
                    
                    if not chunk:
                        self.logger.warning("IP webcam audio stream ended, reconnecting...")
                        break  # Break inner loop to reconnect
                    
                    chunk_count += 1
                    
                    # Convert to numpy array for processing
                    try:
                        audio_data = np.frombuffer(chunk, dtype=np.int16)
                        
                        # Convert stereo to mono if needed
                        if channels > 1:
                            audio_data = audio_data.reshape(-1, channels)
                            audio_data = np.mean(audio_data, axis=1).astype(np.int16)
                        
                        # Resample to 16kHz if necessary
                        if ipcam_sample_rate != self.sample_rate:
                            num_samples = len(audio_data)
                            target_samples = int(num_samples * self.sample_rate / ipcam_sample_rate)
                            
                            if target_samples > 0:
                                indices = np.linspace(0, num_samples - 1, target_samples)
                                audio_data = np.interp(indices, np.arange(num_samples), audio_data).astype(np.int16)
                        
                        # Convert back to bytes
                        chunk = audio_data.tobytes()
                        
                        # Put in audio queue (non-blocking to prevent queue backup)
                        try:
                            self.audio_queue.put_nowait(chunk)
                        except queue.Full:
                            # Queue full, drop oldest and add new
                            try:
                                self.audio_queue.get_nowait()
                                self.audio_queue.put_nowait(chunk)
                            except:
                                pass
                        
                        # Log progress periodically
                        if chunk_count % 100 == 0:
                            self.logger.debug(f"Streamed {chunk_count} audio chunks")
                            
                    except Exception as e:
                        self.logger.debug(f"Error processing audio chunk {chunk_count}: {e}")
                        continue
                
            except Exception as e:
                self.logger.error(f"IP webcam audio thread error: {e}")
                retry_count += 1
                if retry_count < max_retries:
                    self.logger.info(f"Retrying connection in 2 seconds... (attempt {retry_count}/{max_retries})")
                    time.sleep(2)
                else:
                    self.logger.error("Max retries reached, giving up")
                    break
        
        self.logger.info("IP webcam audio thread stopped")
    
    def start_continuous(self, callback: Callable[[SpeechResult], None], 
                        use_microphone: bool = True,
                        audio_source: Optional[str] = None):
        """
        Start continuous listening with streaming Vosk
        
        Args:
            callback: Function to call with each result (partial or final)
            use_microphone: Ignored - uses config setting for microphone vs IP webcam
            audio_source: Ignored - uses config setting
        """
        if self.vosk_recognizer is None:
            raise RuntimeError("Vosk model not loaded. Call initialize() first.")
        
        self.is_running = True
        
        # Decide audio source based on config
        if self.use_ipcam_audio:
            # Start IP webcam audio streaming thread
            self.logger.info("Using IP webcam audio for continuous listening")
            ipcam_thread = threading.Thread(target=self._ipcam_audio_thread, daemon=True)
            ipcam_thread.start()
        else:
            # Start PyAudio stream for system microphone
            self.logger.info("Using system microphone for continuous listening")
            self.audio = pyaudio.PyAudio()
            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            self.stream.start_stream()
        
        self.logger.info("Starting continuous listening (Vosk streaming)...")
        
        try:
            while self.is_running:
                try:
                    # Get audio chunk from queue (blocking with timeout)
                    data = self.audio_queue.get(timeout=0.1)
                    
                    # Process with Vosk AcceptWaveform
                    if self.vosk_recognizer.AcceptWaveform(data):
                        # Final result - sentence complete
                        result = json.loads(self.vosk_recognizer.Result())
                        text = result.get('text', '').strip()
                        
                        if text:
                            # Clean up text - remove leading noise words
                            cleaned_text = self._clean_text(text)
                            
                            # Apply noise filtering for final results
                            if not cleaned_text or self._should_filter(cleaned_text):
                                continue
                            
                            # Create result object
                            speech_result = SpeechResult(
                                text=cleaned_text,
                                confidence=result.get('confidence', 0.0),
                                is_final=True,
                                timestamp=datetime.now(),
                                source='vosk'
                            )
                            
                            # Call callback
                            callback(speech_result)
                    else:
                        # Partial result - user still speaking
                        partial = json.loads(self.vosk_recognizer.PartialResult())
                        text = partial.get('partial', '').strip()
                        
                        if text:
                            # Create partial result object
                            speech_result = SpeechResult(
                                text=text,
                                confidence=0.0,
                                is_final=False,
                                timestamp=datetime.now(),
                                source='vosk'
                            )
                            
                            # Call callback with partial result
                            callback(speech_result)
                
                except queue.Empty:
                    # No audio in queue, continue
                    continue
                    
                except KeyboardInterrupt:
                    self.logger.info("Stopping continuous listening (Ctrl+C)...")
                    self.is_running = False
                    break
                    
                except Exception as e:
                    self.logger.error(f"Error processing audio: {e}")
                    continue
        
        finally:
            # Cleanup
            self._cleanup_stream()
    
    def _clean_text(self, text: str) -> str:
        """
        Clean up recognized text by removing leading/trailing noise words
        
        Vosk sometimes adds "the", "i", "a" etc. at the start due to background noise.
        This aggressively cleans the text while preserving actual commands.
        
        Args:
            text: Raw recognized text
            
        Returns:
            Cleaned text with noise words removed
        """
        # Leading noise words to remove
        leading_noise = {'the', 'a', 'an', 'i', 'that', 'this', 'it'}
        
        words = text.split()
        
        # Remove leading noise words (up to 2)
        while len(words) > 0 and words[0].lower() in leading_noise:
            words.pop(0)
            if len(words) == 0:
                break
            # Only remove one more if next word is also noise
            if words[0].lower() in leading_noise:
                words.pop(0)
            break  # Max 2 noise words
        
        # Rejoin
        cleaned = ' '.join(words).strip()
        return cleaned
    
    def _should_filter(self, text: str) -> bool:
        """
        Check if text should be filtered out as noise
        
        Args:
            text: Recognized text
            
        Returns:
            True if should filter, False if should keep
        """
        words = text.lower().split()
        
        # Filter single noise words
        if len(words) == 1:
            word = words[0]
            
            # Allow whitelisted single words
            if word in self.allowed_single_words:
                return False
            
            # Filter noise words
            if word in self.noise_words:
                return True
        
        # Require at least 2 words for non-whitelisted commands
        if len(words) < 2:
            return True
        
        return False
    
    def stop(self):
        """Stop continuous listening"""
        self.logger.info("Stopping continuous listening...")
        self.is_running = False
    
    def _cleanup_stream(self):
        """Cleanup PyAudio resources"""
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception as e:
                self.logger.error(f"Error closing stream: {e}")
            finally:
                self.stream = None
        
        if self.audio:
            try:
                self.audio.terminate()
            except Exception as e:
                self.logger.error(f"Error terminating PyAudio: {e}")
            finally:
                self.audio = None
        
        self.logger.info("Audio stream cleanup complete")
    
    def cleanup(self):
        """Cleanup all resources"""
        self.stop()
        self._cleanup_stream()
        
        # Clear model from memory
        if self.vosk_recognizer:
            self.vosk_recognizer = None
        if self.vosk_model:
            self.vosk_model = None
        
        self.logger.info("VoskStreamingSTT cleanup complete")
    
    # ==================== Synchronous API (for backward compatibility) ====================
    
    def listen_once(self, timeout: float = 10.0) -> Optional[str]:
        """
        Listen for a single utterance (backward compatibility)
        
        This is a simplified synchronous API that uses the streaming engine
        but waits for one complete sentence.
        
        Args:
            timeout: Maximum seconds to wait for speech
            
        Returns:
            Recognized text or None
        """
        result_text = None
        result_event = threading.Event()
        
        def callback(result: SpeechResult):
            nonlocal result_text
            if result.is_final:
                result_text = result.text
                result_event.set()
                self.stop()
        
        # Start listening in background thread
        listen_thread = threading.Thread(
            target=self.start_continuous,
            args=(callback,),
            daemon=True
        )
        listen_thread.start()
        
        # Wait for result or timeout
        result_event.wait(timeout=timeout)
        self.stop()
        
        return result_text


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create STT instance
    stt = VoskStreamingSTT(config)
    stt.initialize()
    
    print("\n" + "="*60)
    print("VOSK STREAMING STT TEST")
    print("="*60)
    print("\nSpeak continuously - you'll see real-time partial results")
    print("Press Ctrl+C to stop\n")
    print("="*60 + "\n")
    
    last_partial = ""
    
    def handle_result(result: SpeechResult):
        """Handle speech results"""
        global last_partial
        
        if result.is_final:
            # Final result - print on new line
            print(f"\n✓ FINAL: {result.text}")
            print("-" * 60)
            last_partial = ""
        else:
            # Partial result - update same line
            if result.text != last_partial:
                print(f"\r⟳ Speaking: {result.text:<50}", end='', flush=True)
                last_partial = result.text
    
    # Start continuous listening
    try:
        stt.start_continuous(handle_result)
    except KeyboardInterrupt:
        print("\n\nStopping...")
    
    # Cleanup
    stt.cleanup()
    print("\nTest complete!")
