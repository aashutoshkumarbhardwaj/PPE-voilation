# ppe_inference.py — MoviePy PPE Detection (No OpenCV VideoCapture)

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import time
from moviepy.editor import VideoFileClip
from pathlib import Path
from ultralytics import YOLO

# ============== SETTINGS ============== #
MODEL_PATH = "runs/best.pt"

MIN_CONF = 0.35

# Directory to save snapshots
VIOLATION_DIR = Path("static/violations")
VIOLATION_DIR.mkdir(parents=True, exist_ok=True)

# Load YOLO model once
print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("Model loaded successfully.")


# ============== HELPERS ============== #

def bbox_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def overlaps(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    return iw * ih


def has_ppe(person_box, detections, ppe_name):
    """Check if person has specific PPE item."""
    p_area = bbox_area(person_box)
    if p_area == 0:
        return False

    for det in detections:
        if det["name"] == ppe_name and det["conf"] >= MIN_CONF:
            inter = overlaps(person_box, det["bbox"])
            if inter / p_area > 0.03:
                return True

    return False


# ============== MOVIEPY PROCESSOR ============== #

def process_video(input_path, output_path):
    """
    Main PPE detection logic using MoviePy frame-by-frame processing.
    No OpenCV VideoCapture → ZERO async_lock errors.
    """

    print(f"\n▶️ Starting PPE detection on: {input_path}\n")

    clip = VideoFileClip(str(input_path))
    ppe_items = ["helmet", "vest", "mask"]

    def process_frame(frame_rgb):
        """MoviePy gives RGB frames; convert → BGR before YOLO."""
        frame_bgr = frame_rgb[:, :, ::-1]

        # YOLO inference
        results = model.predict(frame_bgr, conf=MIN_CONF, verbose=False, workers=1)[0]

        detections = []
        persons = []

        # Extract detections
        for box in results.boxes:
            xy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = map(int, xy)
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            name = results.names[cls_id]

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "name": name,
                "conf": conf
            })

            if name == "person":
                persons.append([x1, y1, x2, y2])

        # Process each person
        for px1, py1, px2, py2 in persons:
            missing = []

            # check for PPE items
            for ppe in ppe_items:
                if not has_ppe([px1, py1, px2, py2], detections, ppe):
                    missing.append(ppe)

            # Draw person box
            color = (0, 255, 0) if not missing else (0, 0, 255)
            cv2.rectangle(frame_bgr, (px1, py1), (px2, py2), color, 2)

            # Annotate missing PPE
            if missing:
                cv2.putText(
                    frame_bgr,
                    f"Missing: {','.join(missing)}",
                    (px1, py2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                # Save violation snapshot
                snap_path = VIOLATION_DIR / f"violation_{int(time.time())}.jpg"
                cv2.imwrite(str(snap_path), frame_bgr)

        # Draw all detections
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            name = det["name"]
            conf = det["conf"]
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                frame_bgr,
                f"{name} {conf:.2f}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        # Convert BGR → RGB for MoviePy output
        return frame_bgr[:, :, ::-1]

    # Apply processing to all frames
    processed_clip = clip.fl_image(process_frame)

    # Export final processed video
    processed_clip.write_videofile(
        str(output_path),
        codec="libx264",
        audio=False,
        fps=clip.fps
    )

    print(f"\n✅ Processing complete!\nOutput saved at: {output_path}\n")
