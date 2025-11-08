"""
Depth Estimator for Navigation
Uses stereo vision (dual camera) or monocular depth estimation
Provides obstacle detection and distance estimation
"""

import cv2
import numpy as np
import logging
from typing import Optional, Tuple, List
import time

logger = logging.getLogger(__name__)


class DepthEstimator:
    def __init__(self, config: dict):
        """
        Initialize depth estimator
        
        Args:
            config: Configuration dict
        """
        self.config = config
        nav_cfg = config.get('navigation', {})
        
        # Configuration
        self.enabled = nav_cfg.get('enabled', False)
        self.stereo_depth = nav_cfg.get('stereo_depth', True)
        self.obstacle_threshold = nav_cfg.get('obstacle_distance_threshold_m', 1.0)
        self.guidance_enabled = nav_cfg.get('guidance_enabled', False)
        
        # Depth settings
        depth_cfg = nav_cfg.get('depth', {})
        self.method = depth_cfg.get('method', 'stereo')
        self.baseline = depth_cfg.get('camera_baseline_m', 0.065)  # 6.5cm
        self.focal_length = depth_cfg.get('focal_length_px', 500)
        
        # Stereo matcher (for stereo depth)
        self.stereo_matcher = None
        if self.method == 'stereo':
            self._init_stereo_matcher()
        
        # Monocular depth model (placeholder)
        self.mono_depth_model = None
        
        logger.info(f"DepthEstimator initialized: method={self.method}")
    
    def _init_stereo_matcher(self):
        """Initialize stereo block matcher"""
        try:
            # Create stereo matcher
            self.stereo_matcher = cv2.StereoBM_create(numDisparities=16*5, blockSize=15)
            
            # Tune parameters
            self.stereo_matcher.setMinDisparity(0)
            self.stereo_matcher.setSpeckleWindowSize(100)
            self.stereo_matcher.setSpeckleRange(32)
            self.stereo_matcher.setDisp12MaxDiff(1)
            
            logger.info("Stereo matcher initialized")
            
        except Exception as e:
            logger.error(f"Stereo matcher init error: {e}")
    
    def estimate_depth_stereo(self, left_frame: np.ndarray, 
                             right_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Estimate depth from stereo pair
        
        Args:
            left_frame: Left camera frame
            right_frame: Right camera frame
            
        Returns:
            Depth map (in meters) or None
        """
        if not self.stereo_matcher:
            logger.error("Stereo matcher not initialized")
            return None
        
        try:
            # Convert to grayscale
            if len(left_frame.shape) == 3:
                left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
            else:
                left_gray = left_frame
            
            if len(right_frame.shape) == 3:
                right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
            else:
                right_gray = right_frame
            
            # Compute disparity
            disparity = self.stereo_matcher.compute(left_gray, right_gray)
            
            # Convert disparity to depth
            # depth = (baseline * focal_length) / disparity
            # Avoid division by zero
            disparity_float = disparity.astype(np.float32) / 16.0  # StereoSGBM stores disparity * 16
            
            # Create depth map
            depth_map = np.zeros_like(disparity_float)
            valid = disparity_float > 0
            depth_map[valid] = (self.baseline * self.focal_length) / disparity_float[valid]
            
            # Clip to reasonable range (0.1m to 10m)
            depth_map = np.clip(depth_map, 0.1, 10.0)
            
            return depth_map
            
        except Exception as e:
            logger.error(f"Stereo depth error: {e}")
            return None
    
    def estimate_depth_monocular(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Estimate depth from single frame using ML model
        
        Args:
            frame: Input frame
            
        Returns:
            Depth map (in meters) or None
        """
        # TODO: Implement monocular depth estimation
        # Could use MiDaS or other depth estimation models
        logger.warning("Monocular depth estimation not yet implemented")
        return None
    
    def detect_obstacles(self, depth_map: np.ndarray, 
                        threshold: Optional[float] = None) -> List[Tuple[int, int, float]]:
        """
        Detect obstacles within threshold distance
        
        Args:
            depth_map: Depth map in meters
            threshold: Distance threshold (default from config)
            
        Returns:
            List of (x, y, distance) tuples for obstacles
        """
        thresh = threshold or self.obstacle_threshold
        obstacles = []
        
        try:
            # Find points closer than threshold
            close_points = np.where(depth_map < thresh)
            
            if len(close_points[0]) == 0:
                return obstacles
            
            # Group nearby points into obstacles
            # Simple approach: grid-based clustering
            h, w = depth_map.shape
            grid_size = 50  # pixels
            
            for gy in range(0, h, grid_size):
                for gx in range(0, w, grid_size):
                    # Get points in this grid cell
                    mask_y = (close_points[0] >= gy) & (close_points[0] < gy + grid_size)
                    mask_x = (close_points[1] >= gx) & (close_points[1] < gx + grid_size)
                    mask = mask_y & mask_x
                    
                    if np.sum(mask) > 10:  # At least 10 points
                        # Get center and min distance
                        cell_y = close_points[0][mask]
                        cell_x = close_points[1][mask]
                        cell_depths = depth_map[cell_y, cell_x]
                        
                        center_x = int(np.mean(cell_x))
                        center_y = int(np.mean(cell_y))
                        min_dist = float(np.min(cell_depths))
                        
                        obstacles.append((center_x, center_y, min_dist))
            
            # Sort by distance (closest first)
            obstacles.sort(key=lambda o: o[2])
            
            return obstacles
            
        except Exception as e:
            logger.error(f"Obstacle detection error: {e}")
            return []
    
    def get_closest_obstacle(self, depth_map: np.ndarray) -> Optional[Tuple[int, int, float]]:
        """
        Get closest obstacle
        
        Args:
            depth_map: Depth map in meters
            
        Returns:
            (x, y, distance) of closest obstacle or None
        """
        obstacles = self.detect_obstacles(depth_map)
        if obstacles:
            return obstacles[0]
        return None
    
    def generate_guidance(self, depth_map: np.ndarray) -> str:
        """
        Generate navigation guidance based on depth map
        
        Args:
            depth_map: Depth map in meters
            
        Returns:
            Guidance text
        """
        if not self.guidance_enabled:
            return "Guidance not enabled"
        
        try:
            h, w = depth_map.shape
            
            # Divide into zones: left, center, right
            left_zone = depth_map[:, :w//3]
            center_zone = depth_map[:, w//3:2*w//3]
            right_zone = depth_map[:, 2*w//3:]
            
            # Get average distance in each zone (ignore far points)
            def safe_mean(zone):
                valid = zone[zone < 5.0]  # Only consider points closer than 5m
                return np.mean(valid) if len(valid) > 0 else 5.0
            
            left_dist = safe_mean(left_zone)
            center_dist = safe_mean(center_zone)
            right_dist = safe_mean(right_zone)
            
            # Generate guidance
            if center_dist > self.obstacle_threshold:
                if center_dist > 2.0:
                    return "Clear ahead, move forward"
                else:
                    return f"Obstacle {center_dist:.1f} meters ahead, proceed with caution"
            else:
                # Obstacle in center, suggest direction
                if left_dist > right_dist and left_dist > self.obstacle_threshold:
                    return f"Obstacle ahead at {center_dist:.1f}m, move left"
                elif right_dist > left_dist and right_dist > self.obstacle_threshold:
                    return f"Obstacle ahead at {center_dist:.1f}m, move right"
                else:
                    return f"Obstacles all around, stop!"
            
        except Exception as e:
            logger.error(f"Guidance generation error: {e}")
            return "Unable to generate guidance"
    
    def draw_depth_map(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Visualize depth map as color image
        
        Args:
            depth_map: Depth map in meters
            
        Returns:
            Color visualization
        """
        try:
            # Normalize to 0-255
            depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
            depth_uint8 = depth_norm.astype(np.uint8)
            
            # Apply colormap
            depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
            
            return depth_color
            
        except Exception as e:
            logger.error(f"Depth visualization error: {e}")
            return np.zeros((depth_map.shape[0], depth_map.shape[1], 3), dtype=np.uint8)
    
    def cleanup(self):
        """Clean up resources"""
        if self.stereo_matcher:
            self.stereo_matcher = None
        logger.info("DepthEstimator cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create depth estimator
    depth_est = DepthEstimator(config)
    
    print("\n=== Depth Estimator Test ===\n")
    print("Note: This requires stereo camera setup")
    print("For demonstration, using synthetic depth map\n")
    
    # Create synthetic depth map for testing
    h, w = 480, 640
    depth_map = np.random.uniform(0.5, 5.0, (h, w)).astype(np.float32)
    
    # Add some close obstacles
    depth_map[200:250, 100:150] = 0.5  # Left obstacle
    depth_map[200:250, 300:350] = 0.3  # Center obstacle (closer)
    depth_map[200:250, 500:550] = 1.0  # Right obstacle
    
    # Detect obstacles
    obstacles = depth_est.detect_obstacles(depth_map)
    print(f"Detected {len(obstacles)} obstacle regions:")
    for i, (x, y, dist) in enumerate(obstacles[:5]):
        print(f"  {i+1}. At ({x}, {y}), distance: {dist:.2f}m")
    
    # Get closest obstacle
    closest = depth_est.get_closest_obstacle(depth_map)
    if closest:
        print(f"\nClosest obstacle: {closest[2]:.2f}m at ({closest[0]}, {closest[1]})")
    
    # Generate guidance
    guidance = depth_est.generate_guidance(depth_map)
    print(f"\nGuidance: {guidance}")
    
    # Visualize
    depth_vis = depth_est.draw_depth_map(depth_map)
    cv2.imshow('Depth Map', depth_vis)
    print("\nShowing depth visualization (press any key to close)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    depth_est.cleanup()
