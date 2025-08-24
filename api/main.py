# api/main.py
import numpy as np
import io
from pathlib import Path

import cv2
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from fastapi.responses import StreamingResponse
from detectron2.utils.visualizer import Visualizer, ColorMode
# ----------------------------
# CONFIG
# ----------------------------
CLASSES = ["others", "car", "van", "bus"]
OUT_DIR = Path("out")
MODEL_PATH = OUT_DIR / "model_final.pth"

# ----------------------------
# LOAD MODEL ON STARTUP
# ----------------------------
def load_model():
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(CLASSES)
    cfg.MODEL.WEIGHTS = str(MODEL_PATH)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DefaultPredictor(cfg)

predictor = load_model()
app = FastAPI(title="UA-DETRAC Object Detection API")

# ----------------------------
# ROUTES
# ----------------------------
@app.get("/")
def root():
    return {"message": "UA-DETRAC Object Detection API is running"}

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    # read uploaded image
    contents = await file.read()
    img_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    # run inference
    outputs = predictor(image)
    instances = outputs["instances"].to("cpu")

    # format predictions
    results = []
    for box, cls, score in zip(
        instances.pred_boxes.tensor.numpy(),
        instances.pred_classes.numpy(),
        instances.scores.numpy()
    ):
        results.append({
            "class": CLASSES[int(cls)],
            "score": float(score),
            "bbox": box.tolist()  # [x1, y1, x2, y2]
        })

    return JSONResponse(content={"predictions": results})

@app.post("/predict-image-viz")
async def predict_image_viz(file: UploadFile = File(...)):
    contents = await file.read()
    img_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    # run inference
    outputs = predictor(image)
    v = Visualizer(
        image[:, :, ::-1],
        metadata={"thing_classes": CLASSES},
        scale=0.8,
        instance_mode=ColorMode.IMAGE
    )
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    result_img = out.get_image()[:, :, ::-1]

    # encode to JPEG in memory
    _, encoded_img = cv2.imencode(".jpg", result_img)
    return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")

from fastapi.staticfiles import StaticFiles
import uuid

# Mount static folder for serving files
app.mount("/files", StaticFiles(directory="out/videos"), name="files")

@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    import shutil

    # Ensure output folder exists
    output_dir = Path("out/videos")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Count how many videos have already been processed
    existing_videos = list(output_dir.glob("vid_*.mp4"))
    vid_number = len(existing_videos) + 1
    vid_name = f"vid_{vid_number}"

    # Save uploaded video
    original_video_path = output_dir / f"{vid_name}.mp4"
    with open(original_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Open video
    cap = cv2.VideoCapture(str(original_video_path))

    # Create a folder for frames
    frame_dir = output_dir / f"{vid_name}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    # Process frames
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # Run inference
        outputs = predictor(frame)
        v = Visualizer(
            frame[:, :, ::-1],
            metadata={"thing_classes": CLASSES},
            scale=0.8,
            instance_mode=ColorMode.IMAGE,
        )
        out_frame = v.draw_instance_predictions(outputs["instances"].to("cpu"))

        # Save frame with naming convention
        frame_file = frame_dir / f"{vid_name}_frame_{frame_count}.jpg"
        cv2.imwrite(str(frame_file), out_frame.get_image()[:, :, ::-1])

    cap.release()

    return {
        "message": "Frames processed successfully" if frame_count > 0 else "No frames processed",
        "frames_processed": frame_count,
        "original_video": f"/files/{original_video_path.name}",
        "frames_folder": f"/files/{frame_dir.name}" if frame_count > 0 else None
    }
