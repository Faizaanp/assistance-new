"""
Hybrid OCR Module
Combines local OCR (Tesseract/PaddleOCR) with cloud API (OCR.space)
- Tesseract: Continuous auto-OCR for signs, text objects
- OCR.space API: On-demand "read this" command for better accuracy
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
import time
from pathlib import Path
import base64
import io

logger = logging.getLogger(__name__)


class OCRResult:
    """Represents OCR result"""
    def __init__(self, text: str, confidence: float, bbox: Optional[Tuple[int, int, int, int]] = None,
                 source: str = 'local'):
        self.text = text.strip()
        self.confidence = confidence
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.source = source  # 'local' or 'cloud'
        self.timestamp = time.time()
    
    def __repr__(self):
        return f"OCRResult('{self.text[:30]}...', {self.confidence:.2f}, {self.source})"


class HybridOCR:
    def __init__(self, config: dict):
        """
        Initialize hybrid OCR
        
        Args:
            config: Configuration dict with ocr settings
        """
        self.config = config
        ocr_cfg = config.get('ocr', {})
        
        # Configuration
        self.mode = ocr_cfg.get('mode', 'hybrid')
        self.auto_ocr_enabled = ocr_cfg.get('auto_ocr_enabled', True)
        
        # Text objects that trigger auto-OCR
        self.text_objects = set(ocr_cfg.get('text_objects', []))
        
        # OCR engines
        self.tesseract_available = False
        self.paddleocr_available = False
        self.cloud_available = False
        self.paddle_engine = None  # Lazy load
        
        # Local OCR settings
        local_cfg = ocr_cfg.get('local', {})
        self.local_primary = local_cfg.get('primary', 'paddleocr')
        
        # Cloud OCR settings
        cloud_cfg = ocr_cfg.get('cloud', {})
        self.cloud_provider = cloud_cfg.get('provider', 'ocr_space')
        self.cloud_enabled = cloud_cfg.get('enabled', False)
        
        # Initialize only Tesseract at startup (fast)
        # PaddleOCR will be lazy-loaded when first used (slow)
        self._init_tesseract()
        
        # Skip PaddleOCR initialization - has tensor errors, use Tesseract only
        # if self.local_primary == 'paddleocr':
        #     logger.info("Primary OCR is PaddleOCR, initializing now...")
        #     self._init_paddleocr()
        logger.info("PaddleOCR disabled due to tensor errors - using Tesseract only")
        
        if self.cloud_enabled:
            self._init_cloud_api()
        
        logger.info(f"HybridOCR initialized: mode={self.mode}, primary={self.local_primary}, PaddleOCR={self.paddleocr_available}, Tesseract={self.tesseract_available}")
    
    def _init_tesseract(self):
        """Initialize Tesseract OCR"""
        try:
            import pytesseract
            import os
            import shutil
            
            # Possible installation paths
            possible_paths = [
                r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                r'C:\Tesseract-OCR\tesseract.exe',
            ]
            
            # First check if 'tesseract' command is available in PATH
            tesseract_cmd = shutil.which('tesseract')
            
            if tesseract_cmd:
                # Found in PATH
                logger.info(f"Tesseract found in PATH: {tesseract_cmd}")
            else:
                # Not in PATH, search known installation directories
                logger.info("Tesseract not in PATH, searching installation directories...")
                for path in possible_paths:
                    if os.path.exists(path):
                        pytesseract.pytesseract.tesseract_cmd = path
                        tesseract_cmd = path
                        logger.info(f"Tesseract found at: {path}")
                        break
            
            if tesseract_cmd:
                # Verify it works by getting version
                try:
                    version = pytesseract.get_tesseract_version()
                    logger.info(f"Tesseract version: {version}")
                    
                    # Get config from settings
                    local_cfg = self.config.get('ocr', {}).get('local', {})
                    tess_cfg = local_cfg.get('tesseract', {})
                    
                    self.tess_lang = tess_cfg.get('lang', 'eng+hin')
                    self.tess_config = tess_cfg.get('config', '--psm 6')
                    
                    self.tesseract_available = True
                    logger.info(f"Tesseract initialized successfully: lang={self.tess_lang}")
                except Exception as e:
                    logger.error(f"Tesseract found but failed to get version: {e}")
                    self.tesseract_available = False
            else:
                logger.info("Tesseract not installed - OCR features will be unavailable")
                logger.info("To install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki")
                self.tesseract_available = False
            
        except ImportError:
            logger.warning("pytesseract module not installed: pip install pytesseract")
            self.tesseract_available = False
        except Exception as e:
            logger.error(f"Tesseract initialization error: {e}")
            self.tesseract_available = False
    
    def _init_paddleocr(self):
        """Initialize PaddleOCR (lazy-loaded when first used)"""
        # Skip if already initialized
        if self.paddle_engine is not None:
            return
            
        try:
            logger.info("Loading PaddleOCR (first use, may take 10-15 seconds)...")
            
            # Suppress PaddleOCR verbose logging
            import os
            import sys
            os.environ['FLAGS_log_level'] = '3'  # Only show errors
            
            # Redirect stdout temporarily to suppress model download messages
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = open(os.devnull, 'w')
            sys.stderr = open(os.devnull, 'w')
            
            try:
                from paddleocr import PaddleOCR
                
                local_cfg = self.config.get('ocr', {}).get('local', {})
                paddle_cfg = local_cfg.get('paddleocr', {})
                
                lang = paddle_cfg.get('lang', 'en')
                use_angle_cls = paddle_cfg.get('use_angle_cls', True)
                det_db_thresh = paddle_cfg.get('det_db_thresh', 0.3)
                det_db_box_thresh = paddle_cfg.get('det_db_box_thresh', 0.5)
                # Note: use_gpu parameter removed in PaddleOCR 3.x+, uses paddle.device instead
                
                # Initialize PaddleOCR with detection thresholds
                self.paddle_engine = PaddleOCR(
                    lang=lang,
                    use_angle_cls=use_angle_cls,
                    det_db_thresh=det_db_thresh,
                    det_db_box_thresh=det_db_box_thresh
                    # use_gpu removed - PaddleOCR automatically detects GPU availability
                )
            finally:
                # Restore stdout/stderr
                sys.stdout.close()
                sys.stderr.close()
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            
            self.paddleocr_available = True
            logger.info(f"PaddleOCR loaded successfully: lang={lang}")
            
        except Exception as e:
            logger.warning(f"PaddleOCR not available: {e}")
            self.paddleocr_available = False
    
    def _init_cloud_api(self):
        """Initialize cloud OCR API"""
        try:
            cloud_cfg = self.config.get('ocr', {}).get('cloud', {})
            
            if self.cloud_provider == 'ocr_space':
                # Check for API key
                import os
                api_key = os.getenv('OCR_SPACE_API_KEY')
                if api_key:
                    self.cloud_api_key = api_key
                    self.cloud_available = True
                    logger.info("OCR.space API initialized")
                else:
                    logger.warning("OCR.space API key not found in environment")
            
        except Exception as e:
            logger.error(f"Failed to initialize cloud OCR: {e}")
    
    def recognize_local(self, image: np.ndarray, use_preprocessing: bool = True, multi_pass: bool = True) -> List[OCRResult]:
        """
        Perform local OCR on image (OFFLINE) with multi-pass preprocessing
        
        Args:
            image: Input image (BGR format)
            use_preprocessing: Apply preprocessing for better results (Default: True)
            multi_pass: Use multiple preprocessing variants (Default: True)
            
        Returns:
            List of OCRResult
        """
        results = []
        
        # Multi-pass strategy with preprocessing variants
        images_to_try: List[np.ndarray] = []
        
        if multi_pass and use_preprocessing:
            # Upsample if needed
            base_up = self._upsample_if_small(image, min_width=600)
            
            # Generate rotation variants and preprocessing variants
            for rot in self._rotate_variants(base_up):
                images_to_try.extend(self._preprocess_variants_generic(rot))
            
            # Limit to first 8 variants to avoid excessive processing time
            images_to_try = images_to_try[:8]
        elif use_preprocessing:
            # Single-pass preprocessing
            images_to_try = [self._preprocess_image(image)]
        else:
            # No preprocessing
            images_to_try = [image]
        
        # Try primary local OCR engine with all variants
        if self.local_primary == 'paddleocr' and self.paddleocr_available:
            for variant in images_to_try:
                variant_results = self._ocr_paddleocr(variant)
                if variant_results:
                    results.extend(variant_results)
                    # Break after first successful variant to save time
                    if len(results) > 0:
                        logger.info(f"PaddleOCR found {len(results)} text regions")
                        return results
        
        elif self.local_primary == 'tesseract' and self.tesseract_available:
            for variant in images_to_try:
                # Ensure grayscale for Tesseract
                if len(variant.shape) == 3:
                    variant = cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY)
                variant_results = self._ocr_tesseract(variant)
                if variant_results:
                    results.extend(variant_results)
                    if len(results) > 0:
                        logger.info(f"Tesseract found {len(results)} text regions")
                        return results
        
        # Fallback to other engine if primary didn't find text
        if not results:
            logger.debug("Primary OCR engine found no text, trying fallback...")
            
            if self.paddleocr_available and self.local_primary != 'paddleocr':
                for variant in images_to_try[:4]:  # Limit fallback attempts
                    variant_results = self._ocr_paddleocr(variant)
                    if variant_results:
                        results.extend(variant_results)
                        if len(results) > 0:
                            logger.info(f"PaddleOCR (fallback) found {len(results)} text regions")
                            return results
            
            elif self.tesseract_available and self.local_primary != 'tesseract':
                for variant in images_to_try[:4]:
                    if len(variant.shape) == 3:
                        variant = cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY)
                    variant_results = self._ocr_tesseract(variant)
                    if variant_results:
                        results.extend(variant_results)
                        if len(results) > 0:
                            logger.info(f"Tesseract (fallback) found {len(results)} text regions")
                            return results
        
        if not self.paddleocr_available and not self.tesseract_available:
            logger.error("No local OCR engine available! Install PaddleOCR or Tesseract.")
        else:
            logger.debug("No text detected in image after multi-pass processing")
        
        return []
    
    def recognize_cloud(self, image: np.ndarray) -> List[OCRResult]:
        """
        Perform cloud OCR on image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of OCRResult
        """
        if not self.cloud_available:
            logger.warning("Cloud OCR not available")
            return []
        
        if self.cloud_provider == 'ocr_space':
            return self._ocr_cloud_space(image)
        
        return []
    
    def recognize(self, image: np.ndarray, force_cloud: bool = False) -> List[OCRResult]:
        """
        Perform hybrid OCR based on mode
        
        Args:
            image: Input image (BGR format)
            force_cloud: Force cloud API usage (for "read this" command)
            
        Returns:
            List of OCRResult
        """
        # Check if we're in offline mode
        if self.mode == 'offline':
            # Only use local OCR, ignore force_cloud
            return self.recognize_local(image)
        
        if force_cloud and self.cloud_available:
            # Use cloud for better accuracy
            results = self.recognize_cloud(image)
            if results:
                return results
            
            # Fallback to local
            logger.warning("Cloud OCR failed, falling back to local")
            return self.recognize_local(image)
        
        # Default: use local OCR
        return self.recognize_local(image)
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize if too small
        h, w = gray.shape
        if h < 50 or w < 50:
            scale = max(50 / h, 50 / w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Adaptive threshold
        binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        
        return binary
    
    def _clahe(self, gray: np.ndarray) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(gray)
        except Exception:
            return gray
    
    def _unsharp_mask(self, gray: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
        """Apply unsharp masking for sharpening"""
        try:
            blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
            sharpened = cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)
            return sharpened
        except Exception:
            return gray
    
    def _preprocess_variants_generic(self, image: np.ndarray) -> List[np.ndarray]:
        """Generate multiple preprocessing variants for robust OCR"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
        except Exception:
            return [image]
        
        variants = []
        try:
            variants.append(gray)
            variants.append(self._clahe(gray))
            variants.append(self._unsharp_mask(gray))
            
            # Adaptive thresholds
            try:
                at_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                cv2.THRESH_BINARY, 31, 5)
                variants.append(at_mean)
            except Exception:
                pass
            
            try:
                at_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                 cv2.THRESH_BINARY, 31, 5)
                variants.append(at_gauss)
            except Exception:
                pass
            
            # Otsu
            try:
                _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                variants.append(otsu)
            except Exception:
                pass
            
            # Inverted
            try:
                variants.append(cv2.bitwise_not(gray))
            except Exception:
                pass
        except Exception:
            return [image]
        
        # Ensure original included
        if len(image.shape) == 3:
            variants.insert(0, image)
        else:
            # Reconvert to 3 channel for PaddleOCR if needed
            try:
                color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                variants.insert(0, color)
            except Exception:
                variants.insert(0, image)
        return variants
    
    def _rotate_variants(self, image: np.ndarray) -> List[np.ndarray]:
        """Generate rotation variants (0, 90, -90, 180 degrees)"""
        angles = [0, 90, -90]  # Most common orientations
        outs = []
        for ang in angles:
            try:
                if ang == 0:
                    outs.append(image)
                elif ang == 90:
                    outs.append(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
                elif ang == -90:
                    outs.append(cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE))
                elif ang == 180:
                    outs.append(cv2.rotate(image, cv2.ROTATE_180))
            except Exception:
                continue
        return outs if outs else [image]
    
    def _upsample_if_small(self, image: np.ndarray, min_width: int = 600) -> np.ndarray:
        """Upsample small images for better OCR"""
        try:
            h, w = image.shape[:2]
            if w < min_width:
                scale = min_width / float(w)
                nh = max(10, int(h * scale))
                return cv2.resize(image, (min_width, nh), interpolation=cv2.INTER_CUBIC)
            return image
        except Exception:
            return image
    
    def _ocr_tesseract(self, image: np.ndarray) -> List[OCRResult]:
        """Perform OCR using Tesseract"""
        if not self.tesseract_available:
            return []
        
        try:
            import pytesseract
            
            # Get detailed data with confidence scores
            data = pytesseract.image_to_data(image, lang=self.tess_lang, 
                                            config=self.tess_config, output_type=pytesseract.Output.DICT)
            
            results = []
            n_boxes = len(data['text'])
            
            for i in range(n_boxes):
                text = data['text'][i].strip()
                conf = float(data['conf'][i])
                
                # Filter out low confidence and empty results
                if conf > 0 and text:
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    bbox = (x, y, x + w, y + h)
                    
                    result = OCRResult(text, conf / 100.0, bbox, source='tesseract')
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Tesseract OCR error: {e}")
            return []
    
    def _ocr_paddleocr(self, image: np.ndarray) -> List[OCRResult]:
        """Perform OCR using PaddleOCR"""
        # Lazy load PaddleOCR on first use
        if self.paddle_engine is None:
            self._init_paddleocr()
        
        if not self.paddleocr_available:
            return []
        
        try:
            # IMPORTANT: PaddleOCR expects BGR or RGB image with 3 channels
            # If image is grayscale (2D), convert back to BGR
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif len(image.shape) == 3 and image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # Validate image has proper shape
            if len(image.shape) != 3 or image.shape[2] != 3:
                logger.error(f"Invalid image shape for PaddleOCR: {image.shape}. Expected (H, W, 3)")
                return []
            
            # Run PaddleOCR (cls parameter removed - it's set during initialization)
            ocr_results = self.paddle_engine.ocr(image)
            
            # Check if results are empty or None
            if not ocr_results:
                return []
            
            # PaddleOCR returns list of results, one per page/image
            # Check if first result exists and is not None
            if len(ocr_results) == 0 or ocr_results[0] is None:
                return []
            
            results = []
            for line in ocr_results[0]:
                # Safety check - ensure line has expected structure
                if not line or len(line) < 2:
                    continue
                
                bbox_points = line[0]  # 4 corner points
                text_data = line[1]    # (text, confidence)
                
                # Safety check for text_data
                if not text_data or len(text_data) < 2:
                    continue
                
                text = text_data[0]
                conf = text_data[1]
                
                # Skip empty text
                if not text or not text.strip():
                    continue
                
                # Convert bbox points to (x1, y1, x2, y2)
                x_coords = [p[0] for p in bbox_points]
                y_coords = [p[1] for p in bbox_points]
                bbox = (int(min(x_coords)), int(min(y_coords)), 
                       int(max(x_coords)), int(max(y_coords)))
                
                result = OCRResult(text, conf, bbox, source='paddleocr')
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"PaddleOCR error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _ocr_cloud_space(self, image: np.ndarray) -> List[OCRResult]:
        """Perform OCR using OCR.space API"""
        if not self.cloud_available:
            return []
        
        try:
            import httpx
            
            # Encode image to base64
            _, buffer = cv2.imencode('.png', image)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Prepare request
            url = 'https://api.ocr.space/parse/image'
            payload = {
                'apikey': self.cloud_api_key,
                'base64Image': f'data:image/png;base64,{img_base64}',
                'language': self.config.get('ocr', {}).get('cloud', {}).get('language', 'eng'),
                'isOverlayRequired': True
            }
            
            # Send request
            response = httpx.post(url, data=payload, timeout=10.0)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('IsErroredOnProcessing'):
                logger.error(f"OCR.space error: {data.get('ErrorMessage')}")
                return []
            
            # Parse results
            results = []
            parsed_results = data.get('ParsedResults', [])
            
            for parsed in parsed_results:
                text = parsed.get('ParsedText', '').strip()
                if not text:
                    continue
                
                # Get confidence (OCR.space doesn't provide per-word confidence)
                # Use exit code as rough confidence indicator
                exit_code = parsed.get('FileParseExitCode', 0)
                confidence = 1.0 if exit_code == 1 else 0.5
                
                # Get bounding boxes if available
                text_overlay = parsed.get('TextOverlay', {})
                lines = text_overlay.get('Lines', [])
                
                if lines:
                    for line in lines:
                        line_text = line.get('LineText', '').strip()
                        if not line_text:
                            continue
                        
                        # Get bbox (left, top, height, width)
                        left = line.get('MinTop', 0)
                        top = line.get('MinTop', 0)
                        height = line.get('MaxHeight', 0)
                        width = line.get('MaxWidth', 0)
                        
                        bbox = (left, top, left + width, top + height)
                        result = OCRResult(line_text, confidence, bbox, source='ocr.space')
                        results.append(result)
                else:
                    # No bbox info, use full text
                    result = OCRResult(text, confidence, None, source='ocr.space')
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"OCR.space API error: {e}")
            return []
    
    def get_full_text(self, results: List[OCRResult]) -> str:
        """
        Combine OCR results into full text
        
        Args:
            results: List of OCR results
            
        Returns:
            Combined text
        """
        if not results:
            return ""
        
        # Sort by vertical position (top to bottom)
        sorted_results = sorted(results, key=lambda r: r.bbox[1] if r.bbox else 0)
        
        # Combine text
        texts = [r.text for r in sorted_results if r.text]
        return " ".join(texts)
    
    def should_auto_ocr(self, object_label: str) -> bool:
        """
        Check if object should trigger auto-OCR
        
        Args:
            object_label: Detected object label
            
        Returns:
            True if should perform OCR
        """
        return self.auto_ocr_enabled and object_label in self.text_objects
    
    def draw_ocr_results(self, image: np.ndarray, results: List[OCRResult]) -> np.ndarray:
        """
        Draw OCR results on image
        
        Args:
            image: Input image
            results: List of OCR results
            
        Returns:
            Image with drawn results
        """
        output = image.copy()
        
        for result in results:
            if result.bbox:
                x1, y1, x2, y2 = result.bbox
                
                # Choose color based on confidence
                if result.confidence > 0.8:
                    color = (0, 255, 0)  # Green
                elif result.confidence > 0.5:
                    color = (0, 255, 255)  # Yellow
                else:
                    color = (0, 0, 255)  # Red
                
                # Draw box
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                
                # Draw text
                label = f"{result.text[:20]} ({result.confidence:.2f})"
                cv2.putText(output, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return output
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'paddle_engine'):
            self.paddle_engine = None
        logger.info("HybridOCR cleaned up")


# Example usage
if __name__ == "__main__":
    import yaml
    
    logging.basicConfig(level=logging.INFO)
    
    # Load config
    with open('../../config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create OCR instance
    ocr = HybridOCR(config)
    
    print("\n=== Hybrid OCR Test ===")
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
    else:
        print("Hold text in front of camera")
        print("Press 'space' for local OCR")
        print("Press 'c' for cloud OCR (if configured)")
        print("Press 'q' to quit\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imshow('Hybrid OCR', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                # Local OCR
                print("\nPerforming local OCR...")
                start = time.time()
                results = ocr.recognize_local(frame)
                elapsed = time.time() - start
                
                text = ocr.get_full_text(results)
                print(f"Local OCR ({elapsed:.2f}s): {text}")
                
                # Show results
                output = ocr.draw_ocr_results(frame, results)
                cv2.imshow('OCR Results', output)
                cv2.waitKey(2000)  # Show for 2 seconds
                
            elif key == ord('c'):
                # Cloud OCR
                print("\nPerforming cloud OCR...")
                start = time.time()
                results = ocr.recognize_cloud(frame)
                elapsed = time.time() - start
                
                text = ocr.get_full_text(results)
                print(f"Cloud OCR ({elapsed:.2f}s): {text}")
                
                # Show results
                if results:
                    output = ocr.draw_ocr_results(frame, results)
                    cv2.imshow('OCR Results', output)
                    cv2.waitKey(2000)
        
        cap.release()
        cv2.destroyAllWindows()
    
    ocr.cleanup()
