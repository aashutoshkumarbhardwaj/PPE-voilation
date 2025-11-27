
FROM python:3.9-slim


WORKDIR /app

# Install system dependencies required for OpenCV and other packages
RUN apt-get update && apt-get install -y \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt


COPY . .


RUN mkdir -p static/video static/violations static/reports


EXPOSE 5000

ENV FLASK_APP=app.py
ENV FLASK_ENV=production


CMD ["python", "app.py"]
