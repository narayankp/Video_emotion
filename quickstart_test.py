# quickstart_test.py
"""
Quick start script to test your 2-class model with all new features
Run: python quickstart_test.py --video path/to/your/video.mp4
"""

import argparse
import os
import sys
from constraints_loader import load_constraints, validate_video_file
import subprocess
import json


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")


def check_prerequisites():
    """Check if all required files exist"""
    print_header("🔍 Checking Prerequisites")
    
    required_files = {
        'Model checkpoint': 'checkpoints/best.pth',
        'Config file': 'configs.yaml',
        'Inference script': 'inference_video_enhanced.py',
        'Query tool': 'query_emotions.py',
        'Constraints config': 'custom_constraints.yaml'
    }
    
    all_exist = True
    for name, path in required_files.items():
        if os.path.exists(path):
            print(f"✅ {name}: {path}")
        else:
            print(f"❌ {name}: {path} NOT FOUND")
            all_exist = False
    
    return all_exist


def test_video_processing(video_path, constraints):
    """Test video processing with your model"""
    print_header("🎬 Processing Video")
    
    # Validate video file
    is_valid, error = validate_video_file(video_path, constraints)
    if not is_valid:
        print(f"❌ Video validation failed: {error}")
        return None
    
    print(f"✅ Video validated: {video_path}")
    
    # Get output path
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_video = f"outputs/{video_name}_annotated.mp4"
    
    print(f"\n📹 Processing with your trained model...")
    print(f"   Input: {video_path}")
    print(f"   Output: {output_video}")
    
    # Run inference
    cmd = [
        'python', 'inference_video_enhanced.py',
        '--video', video_path,
        '--out', output_video,
        '--ckpt', constraints.get('model.checkpoint', 'checkpoints/best.pth')
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"\n✅ Video processed successfully!")
        return output_video
    except subprocess.CalledProcessError as e:
        print(f"❌ Processing failed: {e}")
        print(e.stderr)
        return None


def query_emotions(output_video, constraints):
    """Query both emotions and show results"""
    print_header("🔍 Querying Emotions")
    
    base_name = os.path.splitext(output_video)[0]
    timestamps_file = f"{base_name}_emotion_timestamps.json"
    
    if not os.path.exists(timestamps_file):
        print(f"❌ Timestamps file not found: {timestamps_file}")
        return
    
    # Load timestamps
    with open(timestamps_file, 'r') as f:
        emotion_data = json.load(f)
    
    # Show summary for each emotion
    labels = constraints.get('model.labels', ['Happy', 'Sad'])
    
    for emotion in labels:
        moments = emotion_data.get(emotion, [])
        print(f"\n{emotion}:")
        print(f"  Total moments: {len(moments)}")
        
        if moments:
            # Show first 3 moments
            print(f"  First {min(3, len(moments))} moments:")
            for i, moment in enumerate(moments[:3]):
                print(f"    {i+1}. {moment['timestamp']} - Confidence: {moment['confidence']:.2%}")
        else:
            print(f"  No {emotion} moments detected")


def create_test_montage(output_video, emotion, constraints):
    """Create a montage for testing"""
    print_header(f"🎞️  Creating {emotion} Montage")
    
    base_name = os.path.splitext(output_video)[0]
    timestamps_file = f"{base_name}_emotion_timestamps.json"
    montage_path = f"outputs/{emotion}_montage.mp4"
    
    cmd = [
        'python', 'query_emotions.py',
        '--timestamps', timestamps_file,
        '--video', output_video,
        '--emotion', emotion,
        '--montage',
        '--max-results', '10'
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"✅ Montage created: {montage_path}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Montage creation failed: {e}")


def show_statistics(output_video):
    """Display video statistics"""
    print_header("📊 Video Statistics")
    
    base_name = os.path.splitext(output_video)[0]
    stats_file = f"{base_name}_statistics.json"
    
    if not os.path.exists(stats_file):
        print(f"❌ Statistics file not found: {stats_file}")
        return
    
    with open(stats_file, 'r') as f:
        stats = json.load(f)
    
    # Video info
    print("Video Information:")
    for key, value in stats.get('video_info', {}).items():
        print(f"  {key}: {value}")
    
    # Detection stats
    print("\nDetection Statistics:")
    for key, value in stats.get('detection_stats', {}).items():
        print(f"  {key}: {value}")
    
    # Emotion distribution
    print("\nEmotion Distribution:")
    for emotion, count in stats.get('emotion_counts', {}).items():
        pct = stats['emotion_percentages'].get(emotion, 0)
        print(f"  {emotion}: {count} detections ({pct}%)")


def run_full_test(video_path, constraints):
    """Run complete test workflow"""
    print("\n" + "🚀"*30)
    print("TESTING YOUR 2-CLASS MODEL WITH NEW FEATURES")
    print("🚀"*30)
    
    # Step 1: Process video
    output_video = test_video_processing(video_path, constraints)
    if not output_video:
        print("\n❌ Testing stopped due to processing error")
        return False
    
    # Step 2: Query emotions
    query_emotions(output_video, constraints)
    
    # Step 3: Show statistics
    show_statistics(output_video)
    
    # Step 4: Create sample montage (Happy)
    labels = constraints.get('model.labels', ['Happy', 'Sad'])
    if labels:
        create_test_montage(output_video, labels[0], constraints)
    
    # Final summary
    print_header("✅ Testing Complete!")
    print("Output files generated:")
    base_name = os.path.splitext(output_video)[0]
    print(f"  📹 Annotated video: {output_video}")
    print(f"  📄 Timestamps: {base_name}_emotion_timestamps.json")
    print(f"  📄 All detections: {base_name}_all_detections.csv")
    print(f"  📄 Frame summary: {base_name}_frame_summary.csv")
    print(f"  📊 Statistics: {base_name}_statistics.json")
    print(f"  🖼️  Sample frames: outputs/emotion_frames/")
    print(f"  🎞️  Montage: outputs/{labels[0]}_montage.mp4")
    
    print("\n🎯 Next Steps:")
    print("  1. Watch the annotated video")
    print("  2. Check the timestamps JSON")
    print("  3. Try the web interface: python app.py")
    print("  4. Query specific emotions: python query_emotions.py --help")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Quick test script for your 2-class emotion detection model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic test
  python quickstart_test.py --video test.mp4
  
  # Skip prerequisites check
  python quickstart_test.py --video test.mp4 --skip-check
  
  # Use custom constraints
  python quickstart_test.py --video test.mp4 --constraints my_config.yaml
        """
    )
    
    parser.add_argument('--video', required=True, 
                       help='Path to test video file')
    parser.add_argument('--constraints', default='custom_constraints.yaml',
                       help='Path to constraints config file')
    parser.add_argument('--skip-check', action='store_true',
                       help='Skip prerequisites check')
    parser.add_argument('--process-only', action='store_true',
                       help='Only process video, skip other steps')
    
    args = parser.parse_args()
    
    # Check prerequisites
    if not args.skip_check:
        if not check_prerequisites():
            print("\n❌ Some required files are missing. Please check your setup.")
            print("   Run with --skip-check to bypass this check.")
            return 1
    
    # Load constraints
    constraints = load_constraints(args.constraints)
    constraints.print_summary()
    
    # Check video file
    if not os.path.exists(args.video):
        print(f"❌ Video file not found: {args.video}")
        return 1
    
    # Run test
    if args.process_only:
        output_video = test_video_processing(args.video, constraints)
        if output_video:
            print(f"\n✅ Video processed: {output_video}")
            return 0
        return 1
    else:
        success = run_full_test(args.video, constraints)
        return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())