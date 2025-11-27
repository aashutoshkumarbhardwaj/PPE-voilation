# main.py — Upload → Process with MoviePy → Download

import os
import time
from pathlib import Path
from werkzeug.utils import secure_filename

# prevent backend thread issues
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from flask import Flask, render_template, request, redirect, url_for, send_file, flash

# only used for drawing, not for video reading
import cv2  

from moviepy.editor import VideoFileClip
from ultralytics import YOLO

# ---------------- CONFIG ---------------- #
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
OUTPUT_DIR = BASE_DIR / "static" / "processed"
ALLOWED_EXT = {"mp4", "mov", "avi", "webm", "mkv"}

MODEL_PATH = "runs/detect/train5/weights/best.pt"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- HELPERS ---------------- #
MIN_CONF = 0.35

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def annotate_frame(frame, detections):
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        name = d.get("class", d.get("name", ""))
        conf = d["conf"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame




# ---------------- PROCESSOR ---------------- #

def process_video(input_path, output_path):
    print("Loading video with MoviePy...")

    try:
        clip = VideoFileClip(str(input_path))
    except Exception as e:
        print("MoviePy failed to open video:", e)
        raise e

    print("Video loaded. FPS:", clip.fps, "Resolution:", clip.size)

    def process_frame(frame_rgb):
        # Convert RGB → BGR
        frame_bgr = frame_rgb[:, :, ::-1]

        try:
            results = model.predict(frame_bgr, conf=MIN_CONF, verbose=False, workers=1)[0]
        except Exception as e:
            print("YOLO failed:", e)
            return frame_rgb

        detections = []
        persons = []

        for box in results.boxes:
            xy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = map(int, xy)
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            name = results.names[cls_id]

            detections.append({"bbox":[x1,y1,x2,y2], "name":name, "conf":conf})

            if name == "person":
                persons.append([x1,y1,x2,y2])

        # annotate persons
        for px1,py1,px2,py2 in persons:
            missing = []
            for ppe in ["helmet","vest","mask"]:
                if not has_ppe([px1,py1,px2,py2], detections, ppe):
                    missing.append(ppe)

            color = (0,255,0) if len(missing)==0 else (0,0,255)
            cv2.rectangle(frame_bgr,(px1,py1),(px2,py2),color,2)

            if missing:
                cv2.putText(
                    frame_bgr, 
                    "Missing: "+",".join(missing),
                    (px1, py2+25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,0,255), 2
                )

        # return RGB
        return frame_bgr[:, :, ::-1]

    print("Starting frame-by-frame processing...")

    processed_clip = clip.fl_image(process_frame)

    processed_clip.write_videofile(
        str(output_path),
        codec="libx264",
        audio=False,
        fps=clip.fps
    )

    print("DONE! File saved:", output_path)




# ---------------- ROUTES ---------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        flash("No video file selected!")
        return redirect(url_for("index"))

    video = request.files["video"]

    if video.filename == "":
        flash("No selected file")
        return redirect(url_for("index"))

    if not allowed_file(video.filename):
        flash("Unsupported format")
        return redirect(url_for("index"))

    # Save file
    filename = secure_filename(video.filename)
    timestamp = int(time.time())
    saved_name = f"{timestamp}_{filename}"
    input_path = UPLOAD_DIR / saved_name
    video.save(str(input_path))

    # Output file
    output_name = f"processed_{timestamp}.mp4"
    output_path = OUTPUT_DIR / output_name

    # Run MoviePy PPE processor
    try:
        process_video(input_path, output_path)
    except Exception as e:
        print("Processing error:", e)
        flash(f"Processing failed: {e}")
        return redirect(url_for("index"))

    # Done → Provide download link
    return f"Processing complete. <a href='{url_for('download', fname=output_name)}'>Download processed video</a>"


@app.route("/download/<fname>")
def download(fname):
    file_path = OUTPUT_DIR / fname
    if not file_path.exists():
        return "File not found", 404
    return send_file(str(file_path), as_attachment=True)


# ---------------- RUN SERVER ---------------- #
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)
