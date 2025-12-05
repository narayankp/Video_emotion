# constraints_loader.py
"""
Load and apply custom constraints from configuration file
Use this in your scripts to enforce your specific requirements
"""

import yaml
import os
from typing import Dict, Any


class ConstraintsManager:
    """Manage and enforce custom constraints"""
    
    def __init__(self, config_path='custom_constraints.yaml'):
        """Load constraints from YAML file"""
        self.config_path = config_path
        self.constraints = self._load_constraints()
    
    def _load_constraints(self) -> Dict[str, Any]:
        """Load constraints from YAML file"""
        if not os.path.exists(self.config_path):
            print(f"⚠️  Warning: {self.config_path} not found. Using defaults.")
            return self._get_defaults()
        
        with open(self.config_path, 'r') as f:
            constraints = yaml.safe_load(f)
        
        print(f"✅ Loaded constraints from {self.config_path}")
        return constraints
    
    def _get_defaults(self) -> Dict[str, Any]:
        """Default constraints if config file not found"""
        return {
            'model': {
                'num_classes': 2,
                'checkpoint': 'checkpoints/best.pth',
                'min_confidence': 0.6,
                'labels': ['Happy', 'Sad']
            },
            'video_processing': {
                'max_duration_sec': 300,
                'frame_skip': 1,
                'max_faces_per_frame': 5
            },
            'query': {
                'default_min_confidence': 0.7,
                'default_max_results': 50
            }
        }
    
    def get(self, key_path: str, default=None):
        """
        Get constraint value using dot notation
        Example: get('model.min_confidence') or get('video_processing.max_duration_sec')
        """
        keys = key_path.split('.')
        value = self.constraints
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def validate_video_duration(self, duration_sec: float) -> bool:
        """Check if video duration is within constraints"""
        max_duration = self.get('video_processing.max_duration_sec', float('inf'))
        
        if duration_sec > max_duration:
            print(f"❌ Video duration ({duration_sec}s) exceeds maximum ({max_duration}s)")
            return False
        
        return True
    
    def validate_confidence(self, confidence: float, emotion: str = None) -> bool:
        """Check if confidence meets threshold"""
        # Check emotion-specific threshold
        if emotion:
            threshold = self.get(f'my_constraints.emotion_thresholds.{emotion}')
            if threshold and confidence < threshold:
                return False
        
        # Check global threshold
        min_conf = self.get('model.min_confidence', 0.0)
        return confidence >= min_conf
    
    def should_process_frame(self, frame_idx: int) -> bool:
        """Check if frame should be processed based on frame_skip"""
        frame_skip = self.get('video_processing.frame_skip', 1)
        return frame_idx % frame_skip == 0
    
    def get_max_faces(self) -> int:
        """Get maximum faces to track per frame"""
        return self.get('video_processing.max_faces_per_frame', 5)
    
    def get_clip_duration(self) -> float:
        """Get clip duration for extraction"""
        return self.get('query.clip_duration_sec', 3)
    
    def get_emotion_color(self, emotion: str) -> list:
        """Get BGR color for emotion visualization"""
        colors = self.get('output.visualization.colors', {})
        return colors.get(emotion, [255, 255, 255])  # Default white
    
    def check_alerts(self, emotion: str, confidence: float) -> bool:
        """Check if alert should be triggered"""
        if not self.get('my_constraints.alerts.enabled', False):
            return False
        
        alert_emotions = self.get('my_constraints.alerts.alert_on_emotions', [])
        alert_threshold = self.get('my_constraints.alerts.alert_threshold', 0.9)
        
        if emotion in alert_emotions and confidence >= alert_threshold:
            print(f"🚨 ALERT: {emotion} detected with {confidence:.2%} confidence!")
            return True
        
        return False
    
    def get_allowed_extensions(self) -> list:
        """Get allowed video file extensions"""
        return self.get('web_interface.allowed_extensions', ['mp4', 'avi', 'mov'])
    
    def get_max_upload_size_bytes(self) -> int:
        """Get maximum upload size in bytes"""
        size_mb = self.get('web_interface.max_upload_size_mb', 500)
        return size_mb * 1024 * 1024
    
    def should_save_frames(self) -> bool:
        """Check if sample frames should be saved"""
        return self.get('video_processing.save_sample_frames', True)
    
    def get_samples_per_emotion(self) -> int:
        """Get number of sample frames to save per emotion"""
        return self.get('video_processing.samples_per_emotion', 5)
    
    def apply_temporal_smoothing(self) -> bool:
        """Check if temporal smoothing should be applied"""
        return self.get('custom_features.advanced_filters.temporal_smoothing', False)
    
    def get_smoothing_window(self) -> int:
        """Get smoothing window size"""
        return self.get('custom_features.advanced_filters.smoothing_window', 5)
    
    def print_summary(self):
        """Print summary of loaded constraints"""
        print("\n" + "="*60)
        print("📋 LOADED CONSTRAINTS SUMMARY")
        print("="*60)
        
        print("\n🤖 Model Settings:")
        print(f"  - Classes: {self.get('model.num_classes')}")
        print(f"  - Labels: {self.get('model.labels')}")
        print(f"  - Min Confidence: {self.get('model.min_confidence')}")
        print(f"  - Checkpoint: {self.get('model.checkpoint')}")
        
        print("\n🎬 Video Processing:")
        print(f"  - Max Duration: {self.get('video_processing.max_duration_sec')}s")
        print(f"  - Frame Skip: {self.get('video_processing.frame_skip')}")
        print(f"  - Max Faces: {self.get('video_processing.max_faces_per_frame')}")
        print(f"  - Save Frames: {self.should_save_frames()}")
        
        print("\n🔍 Query Settings:")
        print(f"  - Default Min Confidence: {self.get('query.default_min_confidence')}")
        print(f"  - Default Max Results: {self.get('query.default_max_results')}")
        print(f"  - Clip Duration: {self.get_clip_duration()}s")
        
        print("\n🌐 Web Interface:")
        print(f"  - Host: {self.get('web_interface.host')}")
        print(f"  - Port: {self.get('web_interface.port')}")
        print(f"  - Max Upload: {self.get('web_interface.max_upload_size_mb')}MB")
        print(f"  - Allowed Formats: {self.get_allowed_extensions()}")
        
        custom_constraints = self.get('my_constraints', {})
        if custom_constraints:
            print("\n⚙️  Custom Constraints:")
            for key, value in custom_constraints.items():
                print(f"  - {key}: {value}")
        
        print("\n" + "="*60 + "\n")


# Example usage functions
def load_constraints(config_path='custom_constraints.yaml'):
    """Load constraints - use this in your scripts"""
    return ConstraintsManager(config_path)


def validate_video_file(filepath: str, constraints: ConstraintsManager) -> tuple:
    """
    Validate video file against constraints
    Returns: (is_valid, error_message)
    """
    # Check file exists
    if not os.path.exists(filepath):
        return False, "File not found"
    
    # Check file extension
    ext = os.path.splitext(filepath)[1][1:].lower()
    allowed = constraints.get_allowed_extensions()
    if ext not in allowed:
        return False, f"Invalid format. Allowed: {allowed}"
    
    # Check file size
    file_size = os.path.getsize(filepath)
    max_size = constraints.get_max_upload_size_bytes()
    if file_size > max_size:
        size_mb = file_size / (1024 * 1024)
        max_mb = max_size / (1024 * 1024)
        return False, f"File too large ({size_mb:.1f}MB). Max: {max_mb:.1f}MB"
    
    return True, None


# Command-line interface
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="View and test constraints")
    parser.add_argument('--config', default='custom_constraints.yaml',
                       help='Path to constraints config file')
    parser.add_argument('--validate-video', help='Validate a video file')
    parser.add_argument('--test-confidence', type=float,
                       help='Test confidence value')
    parser.add_argument('--test-emotion', help='Test emotion for confidence')
    
    args = parser.parse_args()
    
    # Load constraints
    constraints = load_constraints(args.config)
    constraints.print_summary()
    
    # Test video validation
    if args.validate_video:
        is_valid, error = validate_video_file(args.validate_video, constraints)
        if is_valid:
            print(f"✅ Video validation passed: {args.validate_video}")
        else:
            print(f"❌ Video validation failed: {error}")
    
    # Test confidence
    if args.test_confidence is not None:
        emotion = args.test_emotion or "Happy"
        is_valid = constraints.validate_confidence(args.test_confidence, emotion)
        if is_valid:
            print(f"✅ Confidence {args.test_confidence} is valid for {emotion}")
        else:
            print(f"❌ Confidence {args.test_confidence} is too low for {emotion}")
        
        # Check alerts
        constraints.check_alerts(emotion, args.test_confidence)