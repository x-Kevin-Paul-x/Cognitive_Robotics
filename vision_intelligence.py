import cv2
import numpy as np
import pybullet as p
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

@dataclass
class DetectedObject:
    """Represents a detected object in the workspace."""
    position: Tuple[float, float, float]
    color: str  # 'red', 'blue', or 'green'
    confidence: float
    pixel_coords: Tuple[int, int]
    area: float
    body_id: Optional[int] = None

class VisionSystem:
    """Computer vision system for object detection and classification."""
    
    # Color ranges in HSV - expanded and more robust
    COLOR_RANGES = {
        'red': [
            (np.array([0, 70, 70]), np.array([10, 255, 255])),
            (np.array([170, 70, 70]), np.array([180, 255, 255]))  # Red wraps around
        ],
        'blue': [
            (np.array([90, 70, 70]), np.array([130, 255, 255]))
        ],
        'green': [
            (np.array([35, 70, 70]), np.array([85, 255, 255]))
        ]
    }
    
    # Base locations for each color (updated to match new positions)
    BASE_LOCATIONS = {
        'red': [-0.25, 0.45, 0.02],
        'blue': [0.0, 0.5, 0.02],
        'green': [0.25, 0.45, 0.02]
    }
    
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.camera_setup = self._configure_camera()
        
    def _configure_camera(self):
        """Configure camera parameters for optimal viewing."""
        # Better camera position to see the picking zone clearly
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.4, 0.25, 0.0],  # Center on picking zone
            distance=0.8,  # Closer for better detail
            yaw=0,  # Look straight down
            pitch=-60,  # Steeper angle
            roll=0,
            upAxisIndex=2
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=70,  # Wider field of view
            aspect=float(self.width) / self.height,
            nearVal=0.1,
            farVal=100.0
        )
        return (view_matrix, proj_matrix)
    
    def capture_workspace(self):
        """Capture RGB, depth, and segmentation images from camera."""
        view_matrix, proj_matrix = self.camera_setup
        
        (_, _, rgb, depth, seg) = p.getCameraImage(
            self.width, self.height,
            view_matrix, proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        rgb_array = np.array(rgb, dtype=np.uint8).reshape((self.height, self.width, 4))
        depth_array = np.array(depth, dtype=np.float32).reshape((self.height, self.width))
        seg_array = np.array(seg, dtype=np.int32).reshape((self.height, self.width))
        
        return rgb_array, depth_array, seg_array
    
    def detect_objects(self) -> List[DetectedObject]:
        """Detect and classify all colored cubes in workspace."""
        rgb_array, depth_array, seg_array = self.capture_workspace()
        detected_objects = []
        
        # Convert to HSV for color detection
        hsv = cv2.cvtColor(rgb_array[:, :, :3], cv2.COLOR_RGB2HSV)
        
        # Apply bilateral filter to reduce noise while preserving edges
        hsv_filtered = cv2.bilateralFilter(hsv, 9, 75, 75)
        
        # Also try direct RGB analysis for more robust detection
        rgb_normalized = rgb_array[:, :, :3].astype(float) / 255.0
        
        for color_name, ranges in self.COLOR_RANGES.items():
            # Create mask for this color from HSV
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            for lower, upper in ranges:
                mask |= cv2.inRange(hsv_filtered, lower, upper)
            
            # Add RGB-based mask for more robust detection
            rgb_mask = self._rgb_color_mask(rgb_normalized, color_name)
            mask = cv2.bitwise_or(mask, rgb_mask)
            
            # Morphological operations to clean up mask
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.dilate(mask, kernel, iterations=1)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Lower minimum area threshold for better detection
                if area < 100:  # More lenient threshold
                    continue
                
                # Get center of contour
                M = cv2.moments(contour)
                if M["m00"] == 0:
                    continue
                    
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # Convert pixel coordinates to 3D world position
                world_pos = self._pixel_to_world(cx, cy, depth_array)
                # Read body id from segmentation buffer at this pixel (if available)
                seg_val = int(seg_array[cy, cx])
                body_id = seg_val if seg_val >= 0 else None
                
                if world_pos is not None:
                    # Calculate confidence based on contour properties
                    perimeter = cv2.arcLength(contour, True)
                    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                    confidence = min(circularity * 1.2, 1.0)  # Cubes appear squarish from above
                    
                    detected_objects.append(DetectedObject(
                        position=world_pos,
                        color=color_name,
                        confidence=confidence,
                        pixel_coords=(cx, cy),
                        area=area,
                        body_id=body_id
                    ))
        
        # Remove duplicates (same object detected multiple times)
        detected_objects = self._remove_duplicates(detected_objects)
        
        # Filter out objects outside reasonable workspace
        detected_objects = [obj for obj in detected_objects 
                          if 0.15 < obj.position[0] < 0.65 and 0.05 < obj.position[1] < 0.45]
        
        return detected_objects
    
    def _rgb_color_mask(self, rgb_normalized: np.ndarray, color: str) -> np.ndarray:
        """Create a mask based on RGB color dominance for more robust detection."""
        r, g, b = rgb_normalized[:, :, 0], rgb_normalized[:, :, 1], rgb_normalized[:, :, 2]
        
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        
        if color == 'red':
            # Red channel dominant and sufficiently bright
            condition = (r > 0.4) & (r > g * 1.3) & (r > b * 1.3) & ((r + g + b) > 0.3)
        elif color == 'blue':
            # Blue channel dominant
            condition = (b > 0.4) & (b > r * 1.3) & (b > g * 1.3) & ((r + g + b) > 0.3)
        elif color == 'green':
            # Green channel dominant
            condition = (g > 0.4) & (g > r * 1.3) & (g > b * 1.3) & ((r + g + b) > 0.3)
        else:
            return mask
        
        mask[condition] = 255
        return mask
    
    def _pixel_to_world(self, px: int, py: int, depth_array: np.ndarray) -> Tuple[float, float, float]:
        """Convert pixel coordinates to 3D world coordinates."""
        # Get depth value
        depth = depth_array[py, px]
        
        # PyBullet depth is in range [0, 1], need to convert to actual distance
        far = 100.0
        near = 0.1
        depth_meters = far * near / (far - (far - near) * depth)
        
        # Get camera parameters
        view_matrix, proj_matrix = self.camera_setup
        view_matrix_np = np.array(view_matrix).reshape(4, 4).T
        proj_matrix_np = np.array(proj_matrix).reshape(4, 4).T
        
        # Convert pixel to normalized device coordinates
        ndc_x = (2.0 * px / self.width) - 1.0
        ndc_y = 1.0 - (2.0 * py / self.height)
        ndc_z = 2.0 * depth - 1.0
        
        # Inverse projection
        proj_inv = np.linalg.inv(proj_matrix_np)
        view_inv = np.linalg.inv(view_matrix_np)
        
        ndc = np.array([ndc_x, ndc_y, ndc_z, 1.0])
        eye_coords = proj_inv @ ndc
        eye_coords = eye_coords / eye_coords[3]
        
        world_coords = view_inv @ eye_coords
        
        # Adjust Z to be on surface (cubes are ~0.025m tall, center at half)
        return (world_coords[0], world_coords[1], 0.025)
    
    def _remove_duplicates(self, objects: List[DetectedObject], threshold=0.08) -> List[DetectedObject]:
        """Remove duplicate detections of the same object."""
        if not objects:
            return []
        
        unique_objects = []
        
        for obj in objects:
            is_duplicate = False
            for unique_obj in unique_objects:
                # Check if positions are very close
                dist = np.linalg.norm(
                    np.array(obj.position) - np.array(unique_obj.position)
                )
                if dist < threshold and obj.color == unique_obj.color:
                    # Keep the one with higher confidence and larger area
                    if obj.confidence > unique_obj.confidence or obj.area > unique_obj.area:
                        unique_objects.remove(unique_obj)
                        unique_objects.append(obj)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_objects.append(obj)
        
        return unique_objects
    
    def visualize_detections(self, objects: List[DetectedObject], save_path="screenshots/detections.png"):
        """Visualize detected objects on camera image."""
        rgb_array, _, _ = self.capture_workspace()
        img = rgb_array[:, :, :3].copy()
        
        for obj in objects:
            px, py = obj.pixel_coords
            
            # Color mapping
            color_bgr = {
                'red': (255, 0, 0),
                'blue': (0, 0, 255),
                'green': (0, 255, 0)
            }
            
            # Draw circle at detection point
            cv2.circle(img, (px, py), 10, color_bgr[obj.color], -1)
            
            # Draw label
            label = f"{obj.color} ({obj.confidence:.2f})"
            cv2.putText(img, label, (px + 15, py), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr[obj.color], 2)
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_bgr)
        print(f"Detection visualization saved to {save_path}")
    
    @staticmethod
    def get_base_location(color: str) -> List[float]:
        """Get the target base location for a given color."""
        return VisionSystem.BASE_LOCATIONS.get(color, [0, 0, 0])