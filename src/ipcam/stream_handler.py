"""
IP Webcam Stream Handler
Handles video and audio streaming from IP Webcam Android app
Supports dual camera for stereo vision
"""

import cv2
import numpy as np
import logging
from typing import Optional, Tuple
import requests
from io import BytesIO
import threading
import time

logger = logging.getLogger(__name__)


class IPWebcamHandler:
    def __init__(self, config: dict):
        """
        Initialize IP webcam handler
        
        Args:
            config: Configuration dict
        """
        self.config = config
        ipcam_cfg = config.get('ipcam', {})
        
        # Configuration
        self.enabled = ipcam_cfg.get('enabled', False)
        self.video_url = ipcam_cfg.get('video_url', 'http://192.168.1.100:8080/video')
        self.audio_url = ipcam_cfg.get('audio_url', 'http://192.168.1.100:8080/audio.wav')
        self.resolution = tuple(ipcam_cfg.get('resolution', [640, 480]))
        self.fps = ipcam_cfg.get('fps', 10)
        self.stereo_enabled = ipcam_cfg.get('stereo_enabled', False)
        self.stereo_baseline = ipcam_cfg.get('stereo_baseline_cm', 6.5) / 100.0  # Convert to meters
        
        # Video capture
        self.cap = None
        self.last_frame = None
        self.last_frame_time = 0
        self.frame_lock = threading.Lock()
        
        # Stereo setup (if enabled)
        self.cap_left = None
        self.cap_right = None
        self.last_frame_left = None
        self.last_frame_right = None
        
        # Streaming thread
        self.streaming = False
        self.stream_thread = None
        
        # Connection status
        self.connected = False
        self.last_error = None
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 3  # Max attempts before giving up
        self.reconnect_delay = 5.0  # Wait 5 seconds before reconnecting
        self.last_reconnect_time = 0  # Track when we last tried to reconnect
        
        logger.info(f"IPWebcamHandler initialized: enabled={self.enabled}")
    
    def connect(self) -> bool:
        """Connect to IP webcam"""
        if not self.enabled:
            logger.warning("IP webcam not enabled in config")
            return False
        
        try:
            if self.stereo_enabled:
                # TODO: Implement dual camera support
                logger.warning("Stereo mode not yet implemented")
                return False
            
            # Try to open video stream
            logger.info(f"Connecting to {self.video_url}...")
            self.cap = cv2.VideoCapture(self.video_url)
            
            if not self.cap.isOpened():
                logger.error("Failed to open video stream")
                self.last_error = "Could not open video stream"
                return False
            
            # Test read
            ret, frame = self.cap.read()
            if not ret or frame is None:
                logger.error("Failed to read test frame")
                self.cap.release()
                self.cap = None
                self.last_error = "Could not read frame"
                return False
            
            self.connected = True
            logger.info("Connected to IP webcam successfully")
            return True
            
        except Exception as e:
            logger.error(f"Connection error: {e}")
            self.last_error = str(e)
            return False
    
    def disconnect(self):
        """Disconnect from IP webcam"""
        self.stop_streaming()
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        if self.cap_left:
            self.cap_left.release()
            self.cap_left = None
        
        if self.cap_right:
            self.cap_right.release()
            self.cap_right = None
        
        self.connected = False
        logger.info("Disconnected from IP webcam")
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get current frame from webcam
        
        Returns:
            Frame as numpy array or None
        """
        if not self.connected or not self.cap:
            # Don't try to reconnect here - too frequent
            return None
        
        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                # Frame read failed - connection may be lost
                # Don't immediately disconnect - try a few more times
                logger.debug("Failed to read frame (may be temporary)")
                return None
            
            # Reset reconnect attempts on successful read
            if self.reconnect_attempts > 0:
                logger.info("Connection recovered")
                self.reconnect_attempts = 0
            
            # Resize if needed
            if frame.shape[1] != self.resolution[0] or frame.shape[0] != self.resolution[1]:
                frame = cv2.resize(frame, self.resolution)
            
            # Update cached frame
            with self.frame_lock:
                self.last_frame = frame.copy()
                self.last_frame_time = time.time()
            
            return frame
            
        except Exception as e:
            # Only log error once per reconnect cycle
            if self.reconnect_attempts == 0:
                logger.error(f"Get frame error: {e}")
            
            # Check if we should try reconnecting
            now = time.time()
            if (now - self.last_reconnect_time) >= self.reconnect_delay:
                if self.reconnect_attempts < self.max_reconnect_attempts:
                    self.reconnect_attempts += 1
                    self.last_reconnect_time = now
                    logger.warning(f"Connection lost, attempting reconnect ({self.reconnect_attempts}/{self.max_reconnect_attempts})...")
                    
                    # Try to reconnect in background
                    threading.Thread(target=self._safe_reconnect, daemon=True).start()
                else:
                    # Give up after max attempts
                    if self.reconnect_attempts == self.max_reconnect_attempts:
                        logger.error(f"Failed to reconnect after {self.max_reconnect_attempts} attempts. Giving up.")
                        self.reconnect_attempts += 1  # Set to max+1 to stop logging
            
            return None
    
    def get_stereo_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get stereo frames (left and right)
        
        Returns:
            Tuple of (left_frame, right_frame) or (None, None)
        """
        if not self.stereo_enabled:
            return None, None
        
        # TODO: Implement stereo frame capture
        logger.warning("Stereo capture not yet implemented")
        return None, None
    
    def get_last_frame(self) -> Optional[np.ndarray]:
        """Get most recently cached frame"""
        with self.frame_lock:
            if self.last_frame is not None:
                return self.last_frame.copy()
        return None
    
    def start_streaming(self, callback=None):
        """
        Start background streaming thread
        
        Args:
            callback: Optional callback function(frame) called for each frame
        """
        if self.streaming:
            return
        
        if not self.connected:
            if not self.connect():
                return
        
        self.streaming = True
        
        def stream_loop():
            frame_interval = 1.0 / self.fps
            last_time = time.time()
            
            while self.streaming:
                try:
                    frame = self.get_frame()
                    
                    if frame is not None and callback:
                        callback(frame)
                    
                    # Maintain target FPS
                    elapsed = time.time() - last_time
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)
                    last_time = time.time()
                    
                except Exception as e:
                    logger.error(f"Streaming error: {e}")
                    time.sleep(1.0)
        
        self.stream_thread = threading.Thread(target=stream_loop, daemon=True)
        self.stream_thread.start()
        
        logger.info("Started background streaming")
    
    def stop_streaming(self):
        """Stop background streaming thread"""
        if not self.streaming:
            return
        
        self.streaming = False
        
        if self.stream_thread:
            self.stream_thread.join(timeout=2.0)
        
        logger.info("Stopped background streaming")
    
    def get_audio_stream(self):
        """
        Get audio stream (placeholder)
        
        Returns:
            Audio stream or None
        """
        # TODO: Implement audio streaming
        logger.warning("Audio streaming not yet implemented")
        return None
    
    def is_connected(self) -> bool:
        """Check if connected to webcam"""
        return self.connected
    
    def reconnect(self) -> bool:
        """Attempt to reconnect"""
        self.disconnect()
        time.sleep(1.0)
        return self.connect()
    
    def _safe_reconnect(self):
        """Safely attempt reconnection without blocking main thread"""
        try:
            success = self.reconnect()
            if success:
                logger.info("Reconnection successful!")
                self.reconnect_attempts = 0
            else:
                logger.warning("Reconnection failed")
        except Exception as e:
            logger.error(f"Reconnection error: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        self.disconnect()
        logger.info("IPWebcamHandler cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create handler
    webcam = IPWebcamHandler(config)
    
    print("\n=== IP Webcam Handler Test ===\n")
    
    # Try to connect
    if webcam.connect():
        print("Connected successfully!")
        
        # Get a frame
        frame = webcam.get_frame()
        if frame is not None:
            print(f"Got frame: {frame.shape}")
            cv2.imshow('IP Webcam', frame)
            cv2.waitKey(1000)
        
        # Test streaming
        frame_count = [0]
        
        def on_frame(frame):
            frame_count[0] += 1
            if frame_count[0] % 10 == 0:
                print(f"Received {frame_count[0]} frames")
        
        webcam.start_streaming(callback=on_frame)
        
        print("\nStreaming for 10 seconds...")
        time.sleep(10)
        
        webcam.stop_streaming()
        print(f"\nTotal frames received: {frame_count[0]}")
        
    else:
        print(f"Failed to connect: {webcam.last_error}")
        print("\nMake sure IP Webcam app is running on your phone")
        print("and update the video_url in config.yaml")
    
    webcam.cleanup()
    cv2.destroyAllWindows()
