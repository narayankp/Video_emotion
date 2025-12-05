# src/inference_video.py
"""
inference_video.py — Run emotion detection on a video.
Detects faces, predicts emotions (happy/sad or multi-class),
and outputs an annotated video + CSV summary.

Author: ChatGPT (Your AI Developer)
"""

import cv2
import torch
from facenet_pytorch import MTCNN
from model import EmotionModel
from torchvision import transforms
import pandas as pd
import numpy as np
from tqdm import tqdm
import yaml
import os
from PIL import Image


# -------------------------------------------------------------
# Helper: load model and config
# -------------------------------------------------------------
def load_model(checkpoint='checkpoints/best.pth', cfg_path='configs.yaml'):
    """Load model weights and configuration."""
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model = EmotionModel(num_classes=cfg['num_classes'])
    ckpt = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, cfg


# -------------------------------------------------------------
# Preprocessing transform for face crops
# -------------------------------------------------------------
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# -------------------------------------------------------------
# Inference function for video
# -------------------------------------------------------------
def infer_video(video_path, out_path='outputs/annotated.mp4', checkpoint='checkpoints/best.pth'):
    """Run face detection + emotion prediction on video."""

    # Load model and config
    model, cfg = load_model(checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    labels = cfg['labels']

    # Initialize face detector (MTCNN)
    mtcnn = MTCNN(keep_all=True, device=device if device.type == 'cuda' else 'cpu')

    # Create output folders
    os.makedirs('outputs', exist_ok=True)

    # Load video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"❌ Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Prepare video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    print(f"🎥 Processing video: {video_path}")
    print(f"Frames: {total_frames}, FPS: {fps:.2f}, Resolution: {width}x{height}")

    results = []
    frame_idx = 0

    pbar = tqdm(total=total_frames, desc="Processing frames", ncols=100)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(rgb_frame)

        frame_emotions = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                crop = rgb_frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                pil_img = Image.fromarray(crop).convert('RGB')
                inp = TRANSFORM(pil_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    outp = model(inp)
                    probs = torch.nn.functional.softmax(outp, dim=1).cpu().numpy()[0]
                    pred_idx = int(np.argmax(probs))
                    pred_label = labels[pred_idx]
                    conf = float(probs[pred_idx])

                # Draw bounding box and label
                color = (0, 255, 0) if pred_label.lower() == 'happy' else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{pred_label} ({conf:.2f})",
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                frame_emotions.append({
                    "frame": frame_idx,
                    "label": pred_label,
                    "confidence": conf,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

        # Record frame result (major emotion)
        if frame_emotions:
            main_label = frame_emotions[0]['label']
        else:
            main_label = "no_face"

        results.append({
            "frame": frame_idx,
            "time_sec": round(frame_idx / fps, 2),
            "main_label": main_label
        })

        out.write(frame)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    # Save summary CSV
    df = pd.DataFrame(results)
    summary_path = os.path.splitext(out_path)[0] + "_summary.csv"
    df.to_csv(summary_path, index=False)

    print(f"✅ Inference complete!")
    print(f"📁 Annotated video saved to: {out_path}")
    print(f"📄 Summary CSV saved to: {summary_path}")

    # Print emotion distribution
    emotion_counts = df["main_label"].value_counts()
    print("\n🎭 Emotion Distribution:")
    print(emotion_counts)

    return summary_path


# -------------------------------------------------------------
# Entry point (CLI)
# -------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run emotion detection on video.")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--out", default="outputs/annotated.mp4", help="Output annotated video path")
    parser.add_argument("--ckpt", default="checkpoints/best.pth", help="Path to trained model checkpoint")

    args = parser.parse_args()

    infer_video(args.video, args.out, args.ckpt)
