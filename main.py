from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ----------------------------------------------------------------- config ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "best.pt"))  # pothole-trained weights
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.40"))       # min confidence to count
IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))                      # YOLO inference size
COOLDOWN_S = float(os.getenv("COOLDOWN_S", "3"))                  # min seconds between saves
MIN_DISTANCE_M = float(os.getenv("MIN_DISTANCE_M", "5"))          # min metres between saves
MAX_GPS_ACCURACY_M = float(os.getenv("MAX_GPS_ACCURACY_M", "100"))  # 0 disables the check
# Only classes whose name contains one of these words are detected and saved. "all" disables the filter.
TARGET_CLASSES = [c.strip().lower() for c in os.getenv("TARGET_CLASSES", "pothole").split(",") if c.strip()]

DATA_DIR = BASE_DIR / "detections"
IMAGE_DIR = DATA_DIR / "images"
JSON_PATH = DATA_DIR / "potholes.json"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ state ---
model: YOLO
target_ids: list[int] | None = None  # class ids to keep (None = all)
infer_lock = asyncio.Lock()      # one inference at a time on the shared model
file_lock = threading.Lock()     # protects potholes.json


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, target_ids
    # A bare name such as "yolov8n.pt" is allowed: Ultralytics downloads it on first use.
    if not MODEL_PATH.exists() and MODEL_PATH.parent != Path("."):
        raise RuntimeError(
            f"YOLO weights not found at {MODEL_PATH}. Put your pothole-trained "
            "weights there (best.pt) or set MODEL_PATH. See README.md."
        )
    model = YOLO(str(MODEL_PATH))
    if TARGET_CLASSES and TARGET_CLASSES[0] not in ("all", "*"):
        target_ids = [
            i for i, name in model.names.items() if any(t in name.lower() for t in TARGET_CLASSES)
        ]
        if not target_ids:
            raise RuntimeError(
                f"This model has no class matching {TARGET_CLASSES}. Its classes are: "
                f"{list(model.names.values())}. Use pothole-trained weights, or set "
                "TARGET_CLASSES to the class name your model uses for potholes."
            )
    model.predict(np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8), verbose=False)  # warm-up
    yield


app = FastAPI(title="Pothole Detector", lifespan=lifespan)
app.mount("/detections", StaticFiles(directory=DATA_DIR), name="detections")


# ---------------------------------------------------------------- helpers ---
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def valid_coord(lat, lon) -> bool:
    return (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and -90 <= lat <= 90
        and -180 <= lon <= 180
    )


def decode_frame(data_url: str):
    try:
        b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        arr = np.frombuffer(base64.b64decode(b64), np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def detect(frame) -> list[dict]:
    result = model.predict(
        frame, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, classes=target_ids, verbose=False
    )[0]
    out = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(v, 1) for v in box.xyxy[0].tolist())
        out.append(
            {
                "label": result.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return out


def draw_boxes(frame, dets: list[dict]):
    img = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (4, 93, 232), 3)
        cv2.putText(
            img, f'{d["label"]} {d["confidence"]:.2f}', (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (4, 93, 232), 2, cv2.LINE_AA,
        )
    return img


def load_records() -> list[dict]:
    if not JSON_PATH.exists():
        return []
    try:
        return json.loads(JSON_PATH.read_text())
    except json.JSONDecodeError:
        return []


def save_detection(frame, dets, lat, lon, accuracy, speed) -> dict:
    """Write the images and append one record to potholes.json (runs in a worker thread)."""
    rid = uuid.uuid4().hex[:12]
    annotated_name, raw_name = f"{rid}.jpg", f"{rid}_raw.jpg"
    cv2.imwrite(str(IMAGE_DIR / annotated_name), draw_boxes(frame, dets))
    cv2.imwrite(str(IMAGE_DIR / raw_name), frame)

    record = {
        "id": rid,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latitude": lat,
        "longitude": lon,
        "gps_accuracy_m": accuracy,
        "speed_mps": speed,
        "confidence": max(d["confidence"] for d in dets),
        "detections": dets,
        "image": f"/detections/images/{annotated_name}",
        "raw_image": f"/detections/images/{raw_name}",
    }

    with file_lock:
        records = load_records()
        records.append(record)
        tmp = JSON_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2))
        os.replace(tmp, JSON_PATH)  # atomic: never leaves a half-written file
    return record


# ----------------------------------------------------------------- routes ---
@app.get("/")
def landing_page():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/detect")
def detector_page():
    return FileResponse(BASE_DIR / "static" / "detector.html")


@app.get("/map")
def map_page():
    return FileResponse(BASE_DIR / "static" / "map.html")


@app.get("/api/potholes")
def list_potholes():
    return load_records()


@app.get("/api/health")
def health():
    return {"model_loaded": model is not None, "model": MODEL_PATH.name}


@app.websocket("/ws")
async def ws_detect(ws: WebSocket):
    """
    Client message: {"image": "data:image/jpeg;base64,...", "lat": 12.3, "lon": 45.6,
                     "accuracy": 8.0, "speed": 3.2}
    Server reply:   {"width", "height", "detections": [...], "saved": record | null,
                     "skipped": reason | null}
    """
    await ws.accept()
    last_save_t = 0.0
    last_pos: tuple[float, float] | None = None

    try:
        while True:
            msg = await ws.receive_json()
            frame = decode_frame(msg.get("image", ""))
            if frame is None:
                await ws.send_json({"error": "Could not decode frame"})
                continue

            async with infer_lock:
                dets = await asyncio.to_thread(detect, frame)

            h, w = frame.shape[:2]
            reply = {"width": w, "height": h, "detections": dets, "saved": None, "skipped": None}

            if dets:
                lat, lon = msg.get("lat"), msg.get("lon")
                accuracy, speed = msg.get("accuracy"), msg.get("speed")
                now = time.monotonic()

                if not valid_coord(lat, lon):
                    reply["skipped"] = "no_gps"
                elif MAX_GPS_ACCURACY_M and (accuracy or 0) > MAX_GPS_ACCURACY_M:
                    reply["skipped"] = "poor_gps"
                elif now - last_save_t < COOLDOWN_S:
                    reply["skipped"] = "cooldown"
                elif last_pos and haversine_m(*last_pos, lat, lon) < MIN_DISTANCE_M:
                    reply["skipped"] = "same_spot"
                else:
                    reply["saved"] = await asyncio.to_thread(
                        save_detection, frame, dets, lat, lon, accuracy, speed
                    )
                    last_save_t, last_pos = now, (lat, lon)

            await ws.send_json(reply)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)