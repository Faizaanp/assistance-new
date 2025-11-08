"""
Hybrid Object Detection Module
Combines local YOLO (fast, frequent) with cloud APIs (detailed, infrequent)
Optimized for Raspberry Pi 4 with 4GB RAM
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
import time
from collections import deque
import threading

logger = logging.getLogger(__name__)


class DetectedObject:
    """Represents a detected object"""
    def __init__(self, label: str, confidence: float, bbox: Tuple[int, int, int, int],
                 source: str = 'local', frame_width: int = 640, frame_height: int = 480):
        self.label = label
        self.confidence = confidence
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.source = source  # 'local' or 'cloud'
        self.timestamp = time.time()
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.distance_estimate = self.estimate_distance()  # Auto-calculate distance
        self.position_description = self.get_position()  # Auto-calculate position
    
    def __repr__(self):
        return f"DetectedObject({self.label}, {self.confidence:.2f}, {self.position_description}, ~{self.distance_estimate}m, {self.source})"
    
    def center(self) -> Tuple[int, int]:
        """Get center point of bounding box"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    def area(self) -> int:
        """Get area of bounding box"""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)
    
    def get_position(self) -> str:
        """Get position of object (left, center, right)"""
        center_x, _ = self.center()
        left_boundary = self.frame_width * 0.33
        right_boundary = self.frame_width * 0.67
        
        if center_x < left_boundary:
            return "left"
        elif center_x > right_boundary:
            return "right"
        else:
            return "center"
    
    def estimate_distance(self) -> float:
        """
        Estimate distance based on bounding box size
        Simple heuristic: larger bbox = closer object
        
        Returns distance in meters (rough estimate)
        """
        x1, y1, x2, y2 = self.bbox
        bbox_height = y2 - y1
        bbox_width = x2 - x1
        
        if bbox_height <= 0 or self.frame_height <= 0:
            return 5.0  # Default 5 meters
        
        # Heuristic: objects fill more of the frame when closer
        # Assume object at 1m fills ~50% of frame height
        # Distance roughly inversely proportional to bbox_height
        relative_height = bbox_height / self.frame_height
        
        if relative_height > 0.5:
            # Very close
            distance = 0.5 + (1.0 - relative_height) * 2.0
        elif relative_height > 0.3:
            # Close
            distance = 1.0 + (0.5 - relative_height) * 4.0
        elif relative_height > 0.15:
            # Medium distance
            distance = 2.0 + (0.3 - relative_height) * 8.0
        else:
            # Far away
            distance = 3.0 + (0.15 - relative_height) * 20.0
        
        # Clamp to reasonable range (0.3m to 10m)
        distance = max(0.3, min(10.0, distance))
        return round(distance, 1)
    
    def is_close(self, frame_height: int = 480, threshold: float = 0.25) -> bool:
        """
        Determine if object is close based on bbox size
        Objects occupying more than threshold of frame height are considered close
        """
        x1, y1, x2, y2 = self.bbox
        bbox_height = y2 - y1
        return (bbox_height / frame_height) > threshold
    
    def is_too_close(self, alert_distance: float = 1.5) -> bool:
        """Check if object is within alert distance (default 1.5m)"""
        return self.distance_estimate <= alert_distance
    
class HybridObjectDetection:
    def __init__(self, config: dict):
        """
        Initialize hybrid object detection
        
        Args:
            config: Configuration dict with object_detection settings
        """
        self.config = config
        det_cfg = config.get('object_detection', {})
        
        # Configuration
        self.mode = det_cfg.get('mode', 'hybrid')
        self.local_enabled = det_cfg.get('local_enabled', True)
        self.cloud_enabled = det_cfg.get('cloud_enabled', False)
        
        # Large objects to detect (filter out small objects)
        self.large_objects = set([
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
            'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
            'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
            'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
            'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
            'tennis racket', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
            'toilet', 'tv', 'laptop', 'refrigerator', 'oven', 'sink', 'microwave',
            'tree', 'building', 'wall', 'door', 'window'
        ])
        
        # Important and danger objects
        self.important_objects = set(det_cfg.get('important_objects', []))
        self.danger_objects = set(det_cfg.get('danger_objects', []))
        
        # Distance/proximity settings
        self.proximity_threshold = det_cfg.get('proximity_threshold', 0.25)  # 25% of frame height
        
        # Detection state
        self.local_model = None
        self.cloud_api = None
        self.last_cloud_detection = 0
        self.detection_history = deque(maxlen=30)  # Last 3 seconds at 10fps
        
        # Frame counters
        self.local_frame_count = 0
        self.cloud_frame_count = 0
        
        # Local settings
        local_cfg = det_cfg.get('local', {})
        self.local_fps = local_cfg.get('fps', 10)
        self.local_confidence = local_cfg.get('confidence', 0.4)
        
        # Cloud settings
        cloud_cfg = det_cfg.get('cloud', {})
        self.cloud_fps = cloud_cfg.get('fps', 1)
        self.cloud_confidence = cloud_cfg.get('confidence', 0.5)
        
        # Initialize backends
        self._init_backends()
        
        logger.info(f"HybridObjectDetection initialized: mode={self.mode}")
    
    def _init_backends(self):
        """Initialize detection backends"""
        if self.local_enabled or self.mode in ['local', 'hybrid']:
            self._load_yolo()
        
        if self.cloud_enabled and self.mode in ['cloud', 'hybrid']:
            self._init_cloud_api()
    
    def _load_yolo(self):
        """Load local YOLO model"""
        try:
            from ultralytics import YOLO
            
            # Get config from both old and new paths
            local_cfg = self.config.get('object_detection', {}).get('local', {})
            det_cfg = self.config.get('detection', {})
            
            # Use nano model for lower CPU usage
            model_path = det_cfg.get('model', local_cfg.get('model', 'yolov8n.pt'))  # Nano for speed
            
            logger.info(f"Loading YOLO model: {model_path}")
            
            # Suppress YOLO verbose output
            import warnings
            warnings.filterwarnings('ignore')
            
            self.local_model = YOLO(model_path, verbose=False)
            
            # Configure YOLO with balanced CPU optimization
            self.yolo_imgsz = det_cfg.get('imgsz', local_cfg.get('imgsz', 384))  # Balanced resolution
            self.yolo_iou = det_cfg.get('iou_threshold', local_cfg.get('iou', 0.45))
            self.yolo_max_det = det_cfg.get('max_detections', local_cfg.get('max_det', 12))  # Balanced amount
            self.yolo_conf = det_cfg.get('confidence', local_cfg.get('confidence', 0.45))  # Slightly lower for detection
            self.yolo_half = det_cfg.get('half', False)  # FP16 for speed (needs GPU)
            self.yolo_device = det_cfg.get('device', 'cpu')
            self.yolo_agnostic = det_cfg.get('agnostic_nms', True)  # Enable for faster NMS
            self.yolo_augment = det_cfg.get('augment', False)
            
            # Set number of threads for CPU inference - balanced
            import torch
            torch.set_num_threads(2)  # 2 threads for better responsiveness
            
            logger.info(f"YOLO model loaded successfully (imgsz={self.yolo_imgsz}, conf={self.yolo_conf})")
        except Exception as e:
            logger.error(f"Failed to load YOLO: {e}")
            self.local_enabled = False
    
    def _init_cloud_api(self):
        """Initialize cloud detection API"""
        try:
            cloud_cfg = self.config.get('object_detection', {}).get('cloud', {})
            provider = cloud_cfg.get('provider', 'roboflow')
            
            if provider == 'roboflow':
                roboflow_cfg = cloud_cfg.get('roboflow', {})
                if roboflow_cfg.get('enabled', False):
                    # TODO: Initialize Roboflow API
                    logger.info("Roboflow API initialized")
            
            elif provider == 'huggingface':
                hf_cfg = cloud_cfg.get('huggingface', {})
                if hf_cfg.get('enabled', False):
                    # TODO: Initialize Hugging Face API
                    logger.info("Hugging Face API initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize cloud API: {e}")
            self.cloud_enabled = False
    
    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detect objects in frame using hybrid approach
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            List of DetectedObject instances
        """
        if frame is None or frame.size == 0:
            return []
        
        detections = []
        
        # Local detection (frequent)
        if self.local_enabled and self._should_run_local():
            local_dets = self._detect_local(frame)
            detections.extend(local_dets)
            self.local_frame_count += 1
        
        # Cloud detection (infrequent but detailed)
        if self.cloud_enabled and self._should_run_cloud():
            cloud_dets = self._detect_cloud(frame)
            detections = self._merge_detections(detections, cloud_dets)
            self.cloud_frame_count += 1
            self.last_cloud_detection = time.time()
        
        # Update history
        self.detection_history.append(detections)
        
        return detections
    
    def _should_run_local(self) -> bool:
        """Check if local detection should run this frame"""
        # Run at configured FPS
        return True  # Always run for now (throttle in caller if needed)
    
    def _should_run_cloud(self) -> bool:
        """Check if cloud detection should run this frame"""
        # Run at configured FPS (e.g., 1 frame per second)
        interval = 1.0 / self.cloud_fps
        return (time.time() - self.last_cloud_detection) >= interval
    
    def _detect_local(self, frame: np.ndarray) -> List[DetectedObject]:
        """Run local YOLO detection"""
        if not self.local_model:
            return []
        
        try:
            # Run YOLO inference with optimized settings
            results = self.local_model(frame, 
                                      imgsz=self.yolo_imgsz,
                                      conf=self.yolo_conf,
                                      iou=self.yolo_iou,
                                      max_det=self.yolo_max_det,
                                      half=self.yolo_half,
                                      device=self.yolo_device,
                                      agnostic_nms=self.yolo_agnostic,
                                      augment=self.yolo_augment,
                                      verbose=False,
                                      stream=False)  # Don't use stream mode for single images
            
            detections = []
            frame_height, frame_width = frame.shape[:2]
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Extract detection info
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = result.names[cls]
                    
                    # Filter: Only detect large objects
                    if label not in self.large_objects:
                        continue
                    
                    # Create DetectedObject with frame dimensions
                    bbox = tuple(map(int, xyxy))
                    det = DetectedObject(label, conf, bbox, source='local', 
                                       frame_width=frame_width, frame_height=frame_height)
                    
                    # Filter: Only include if object is close enough
                    if det.is_close(frame_height, self.proximity_threshold):
                        detections.append(det)
            
            return detections
            
        except Exception as e:
            logger.error(f"Local detection error: {e}")
            return []
    
    def _detect_cloud(self, frame: np.ndarray) -> List[DetectedObject]:
        """Run cloud API detection"""
        # TODO: Implement cloud detection
        return []
    
    def _merge_detections(self, local_dets: List[DetectedObject], 
                         cloud_dets: List[DetectedObject]) -> List[DetectedObject]:
        """
        Merge local and cloud detections, preferring cloud for overlaps
        
        Args:
            local_dets: Detections from local YOLO
            cloud_dets: Detections from cloud API
            
        Returns:
            Merged list of detections
        """
        if not cloud_dets:
            return local_dets
        
        if not local_dets:
            return cloud_dets
        
        # Remove local detections that overlap significantly with cloud
        merged = []
        for local_det in local_dets:
            overlaps = False
            for cloud_det in cloud_dets:
                if self._iou(local_det.bbox, cloud_det.bbox) > 0.5:
                    overlaps = True
                    break
            
            if not overlaps:
                merged.append(local_det)
        
        # Add all cloud detections
        merged.extend(cloud_dets)
        
        return merged
    
    def _iou(self, bbox1: Tuple[int, int, int, int], 
            bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def get_important_objects(self, detections: List[DetectedObject]) -> List[DetectedObject]:
        """Filter detections to only important objects"""
        return [d for d in detections if d.label in self.important_objects]
    
    def get_danger_objects(self, detections: List[DetectedObject]) -> List[DetectedObject]:
        """Filter detections to only danger objects"""
        return [d for d in detections if d.label in self.danger_objects]
    
    def get_summary(self, detections: List[DetectedObject]) -> str:
        """
        Generate natural language summary with position info (left/center/right)
        Only announces objects that are close enough
        
        Args:
            detections: List of detected objects
            
        Returns:
            Human-readable summary with positions
        """
        if not detections:
            return "No objects detected nearby"
        
        # Group objects by position
        position_objects = {
            'left': [],
            'center': [],
            'right': []
        }
        
        for det in detections:
            position = det.get_position()
            position_objects[position].append(det)
        
        # Build announcement
        parts = []
        
        # Prioritize by danger, then important, then others
        for position in ['center', 'left', 'right']:  # Center first (most important)
            if not position_objects[position]:
                continue
            
            objs = position_objects[position]
            
            # Separate by priority
            dangers = [d for d in objs if d.label in self.danger_objects]
            important = [d for d in objs if d.label in self.important_objects and d.label not in self.danger_objects]
            others = [d for d in objs if d.label not in self.important_objects and d.label not in self.danger_objects]
            
            position_items = []
            
            # Dangers first
            if dangers:
                danger_counts = {}
                for det in dangers:
                    danger_counts[det.label] = danger_counts.get(det.label, 0) + 1
                for label, count in danger_counts.items():
                    if count > 1:
                        position_items.append(f"{count} {label}s")
                    else:
                        position_items.append(f"{label}")
            
            # Important objects
            if important:
                imp_counts = {}
                for det in important:
                    imp_counts[det.label] = imp_counts.get(det.label, 0) + 1
                for label, count in imp_counts.items():
                    if count > 1:
                        position_items.append(f"{count} {label}s")
                    else:
                        position_items.append(f"{label}")
            
            # Other objects (limit to 2 types per position)
            if others:
                other_counts = {}
                for det in others:
                    other_counts[det.label] = other_counts.get(det.label, 0) + 1
                sorted_others = sorted(other_counts.items(), key=lambda x: x[1], reverse=True)[:2]
                for label, count in sorted_others:
                    if count > 1:
                        position_items.append(f"{count} {label}s")
                    else:
                        position_items.append(f"{label}")
            
            if position_items:
                items_str = ", ".join(position_items)
                if position == 'center':
                    parts.append(f"{items_str} ahead")
                else:
                    parts.append(f"{items_str} on {position}")
        
        return ". ".join(parts) if parts else "No objects detected nearby"
    
    def draw_detections(self, frame: np.ndarray, detections: List[DetectedObject]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame with position and distance info
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Frame with drawn detections
        """
        output = frame.copy()
        frame_height, frame_width = frame.shape[:2]
        
        # Draw zone dividers (left/center/right)
        left_line = int(frame_width * 0.33)
        right_line = int(frame_width * 0.67)
        cv2.line(output, (left_line, 0), (left_line, frame_height), (100, 100, 100), 1)
        cv2.line(output, (right_line, 0), (right_line, frame_height), (100, 100, 100), 1)
        
        # Draw zone labels
        cv2.putText(output, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
        cv2.putText(output, "CENTER", (left_line + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
        cv2.putText(output, "RIGHT", (right_line + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            position = det.position_description
            distance = det.distance_estimate
            
            # Check if too close (< 1.5m) - use red warning
            is_too_close = det.is_too_close(alert_distance=1.5)
            
            # Choose color based on distance and object type
            if is_too_close:
                color = (0, 0, 255)  # RED - Too close warning!
                thickness = 4
            elif det.label in self.danger_objects:
                color = (0, 100, 255)  # Orange-red for danger
                thickness = 3
            elif det.label in self.important_objects:
                color = (0, 255, 0)  # Green for important
                thickness = 2
            else:
                color = (255, 165, 0)  # Orange for others
                thickness = 2
            
            # Draw box with thicker lines
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label with position and distance
            label_text = f"{det.label} ({position})"
            
            # Add background for better readability
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(output, (x1, y1 - text_height - 10), 
                         (x1 + text_width, y1), color, -1)
            cv2.putText(output, label_text, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw distance info BELOW the bounding box
            distance_text = f"{distance}m"
            if is_too_close:
                distance_text = f"⚠ {distance}m TOO CLOSE!"
                dist_color = (0, 0, 255)  # Red warning
            else:
                dist_color = (0, 255, 0)  # Green = safe
            
            (dist_width, dist_height), _ = cv2.getTextSize(
                distance_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            # Background for distance
            cv2.rectangle(output, (x1, y2), 
                         (x1 + dist_width + 10, y2 + dist_height + 10), (0, 0, 0), -1)
            cv2.putText(output, distance_text, (x1 + 5, y2 + dist_height + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, dist_color, 2)
            
            # Draw center point
            center_x, center_y = det.center()
            cv2.circle(output, (center_x, center_y), 5, color, -1)
        
        # Add detection count and performance info
        count_text = f"Objects: {len(detections)}"
        cv2.putText(output, count_text, (10, frame_height - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add CPU usage
        try:
            import psutil
            cpu_percent = psutil.cpu_percent(interval=0)
            cpu_text = f"CPU: {cpu_percent:.1f}%"
            cv2.putText(output, cpu_text, (10, frame_height - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        except:
            pass
        
        return output
    
    def cleanup(self):
        """Clean up resources"""
        if self.local_model:
            self.local_model = None
        logger.info("HybridObjectDetection cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create detector
    detector = HybridObjectDetection(config)
    
    print("\n=== Hybrid Object Detection Test ===")
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
    else:
        print("Press 'q' to quit\n")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            detections = detector.detect(frame)
            
            # Draw detections
            output = detector.draw_detections(frame, detections)
            
            # Show summary
            if frame_count % 10 == 0:  # Every 10 frames
                summary = detector.get_summary(detections)
                print(f"Frame {frame_count}: {summary}")
            
            # Display
            cv2.imshow('Hybrid Object Detection', output)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        # Stats
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\nProcessed {frame_count} frames in {elapsed:.2f}s ({fps:.2f} FPS)")
        print(f"Local detections: {detector.local_frame_count}")
        print(f"Cloud detections: {detector.cloud_frame_count}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    detector.cleanup()
