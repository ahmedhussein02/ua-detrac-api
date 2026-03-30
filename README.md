# UA-DETRAC Object Detection API

## Overview

This project is a deep learning-powered object detection API built using **FastAPI** and **Detectron2**.  
It provides real-time inference for *images and video*, detecting and classifying objects of these classes:

- Car  
- Van  
- Bus  
- Others  

The system is designed for computer vision applications, leveraging a pre-trained **Faster R-CNN model** fine-tuned on the **UA-DETRAC** dataset.

---

## Features

- FastAPI-based REST API for easy integration  
- Deep learning inference using **Detectron2**  
- Image object detection with structured JSON output  
- Visualization of detections on images  
- frame-by-frame detection  
- Saves processed frames for later use
- Utilizing CUDA and WSL for GPU acceleration support (Default: GPU, Fallback: CPU)

---

## Tech Stack

- Python  
- FastAPI  
- OpenCV  
- PyTorch  
- Detectron2  
- NumPy  

---

## API Endpoints

### 1. Health Check
```bash
GET /
```
Output: API state in JSON
### 2. Image Prediction
```bash
POST /predict-image
```
Input: Image file
Output: predictions in JSON
### 3. Image Prediction with Visualization
```bash
POST /predict-image-viz
```
Input: Image file
Output: Image with bounding boxes
### 4. Video Prediction
```bash
POST /predict-video
```
Input: Video file
Output: Locally saved annotated frames with bounding boxes

---

## Deep Learning Architecture

### Model: Faster R-CNN (R-50-FPN)
### Framework: Detectron2

---

## Instructions

### 1. Install Dependencies
```bash
pip install fastapi uvicorn opencv-python torch detectron2 numpy
```
```bash
pip install fastapi uvicorn opencv-python torch detectron2 numpy
```
```bash
pip install fastapi uvicorn opencv-python torch detectron2 numpy
```
### 2. Run the server
```bash
uvicorn app:app --reload
```
### 3. Access API Docs
```bash
http://127.0.0.1:8000/docs
```

---

## Future Improvements
- Add more object classes
- Improve model accuracy
- Stream real-time video detection
- Add authentication & rate limiting
- Deploy on cloud (AWS / Azure / GCP)

---

## Author
### Ahmed Hussein
	•	Portfolio: https://www.ahmed-hussein.com
	•	LinkedIn: https://www.linkedin.com/in/ahmedhussein02/
	•	Email: ahmedhussein.root@gmail.com
