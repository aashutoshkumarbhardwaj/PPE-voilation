#!/bin/bash

echo "=============================================="
echo "   PPE PROJECT CLEAN ENVIRONMENT SETUP"
echo "   Python 3.10 + YOLO + MoviePy (No Crashes)"
echo "=============================================="

# --------------------------
# 1) Remove old venv (3.13)
# --------------------------
echo "🧹 Cleaning old virtual environment (.venv)..."
rm -rf .venv

# --------------------------
# 2) Create NEW Python 3.10 venv
# --------------------------
echo "🐍 Creating new Python 3.10 virtual environment..."
python3.10 -m venv .venv

# --------------------------
# 3) Activate venv
# --------------------------
echo "🔄 Activating new environment..."
source .venv/bin/activate

# --------------------------
# 4) Verify Python version
# --------------------------
version=$(python -c "import sys; print(sys.version)")
echo "Python version in venv: $version"

if [[ $version != 3.10* ]]; then
    echo "❌ ERROR: Not using Python 3.10. Setup failed."
    exit 1
fi

echo "✔ Python 3.10 confirmed."

# --------------------------
# 5) Upgrade pip
# --------------------------
echo "⬆ Upgrading pip..."
pip install --upgrade pip setuptools wheel

# --------------------------
# 6) Install required packages
# --------------------------
echo "📦 Installing core dependencies (stable versions)..."
pip install ultralytics==8.2.0
pip install moviepy==1.0.3
pip install imageio==2.34.0
pip install imageio-ffmpeg==0.5.1
pip install numpy==1.26.4
pip install opencv-python==4.8.0.74
pip install flask

# (Optional) speed-ups
pip install tqdm

# --------------------------
# 7) Test imports
# --------------------------
echo "🧪 Testing import compatibility..."

python << 'EOF'
try:
    import cv2
    import moviepy
    from moviepy.editor import VideoFileClip
    from ultralytics import YOLO
    print("✔ All imports OK.")
except Exception as e:
    print("❌ Import test failed:", e)
    raise SystemExit(1)
EOF

echo "=============================================="
echo "🎉 Environment is ready!"
echo "   To activate manually: source .venv/bin/activate"
echo "   To run your app:      python main.py"
echo "=============================================="
