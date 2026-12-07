# Real-time pothole detector

FastAPI + YOLO (Ultralytics) + a plain HTML page.
The browser streams camera frames and live GPS to the server over a WebSocket.
The server runs YOLO on each frame, sends boxes back to draw, and when it sees a pothole it saves the image and the latitude/longitude to `detections/potholes.json`.

```
pothole-detector/
├── main.py            # FastAPI app, YOLO inference, JSON logging
├── static/detector.html  # page at /: camera + GPS client, live overlay, saved list
├── static/map.html       # page at /map: Leaflet map of every saved pothole
├── requirements.txt
└── best.pt            # YOUR pothole-trained weights (not included)
```

## 1. You need pothole-trained weights

The stock `yolov8n.pt` knows 80 everyday objects, not potholes. You need a model trained on potholes:

- Download a ready pothole dataset (Roboflow Universe and Kaggle both host several) in YOLO format and train:

  ```bash
  yolo detect train data=path/to/data.yaml model=yolov8n.pt epochs=50 imgsz=640
  ```

- Copy `runs/detect/train/weights/best.pt` into this folder as `best.pt`
  (or point to it with `MODEL_PATH=/path/to/weights.pt`).

## 2. Install and run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                                         # or: uvicorn main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000>, press **Start**, and allow camera and location.
Open <http://localhost:8000/map> to see every saved pothole on a map (reload the page to pick up new ones).

| Route | What it is |
|---|---|
| `/` | Live detector page |
| `/map` | Map of saved potholes |
| `/api/potholes` | Saved records as JSON |
| `/detections/images/...` | Saved pothole photos |
| `/ws` | WebSocket used by the detector page |

## 3. Using it from a phone (HTTPS required)

Browsers only give camera and GPS access on `https://` pages or `localhost`. For a phone on the same Wi-Fi, serve over HTTPS:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 -subj "/CN=localhost"
uvicorn main:app --host 0.0.0.0 --port 8000 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

Then open `https://<your-computer-ip>:8000` on the phone and accept the self-signed certificate warning.
A tunnel such as ngrok or cloudflared also works and gives you a real HTTPS URL.

## 4. Output format

Each saved pothole is appended to `detections/potholes.json` (also served at `GET /api/potholes`):

```json
[
  {
    "id": "3f9c1a7be204",
    "timestamp": "2026-12-07T09:41:12+00:00",
    "latitude": 23.814562,
    "longitude": 86.441237,
    "gps_accuracy_m": 6.0,
    "speed_mps": 4.2,
    "confidence": 0.87,
    "detections": [
      { "label": "pothole", "confidence": 0.87, "bbox": [212.4, 301.0, 398.7, 402.5] }
    ],
    "image": "/detections/images/3f9c1a7be204.jpg",
    "raw_image": "/detections/images/3f9c1a7be204_raw.jpg"
  }
]
```

`image` has the boxes drawn on it; `raw_image` is the untouched frame (handy for retraining).
`bbox` is `[x1, y1, x2, y2]` in pixels of the 640-wide frame the browser sent.

## 5. Settings (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `MODEL_PATH` | `best.pt` | Path to your YOLO weights |
| `CONF_THRESHOLD` | `0.40` | Minimum confidence for a detection |
| `IMG_SIZE` | `640` | Inference image size |
| `COOLDOWN_S` | `3` | Minimum seconds between two saved potholes |
| `MIN_DISTANCE_M` | `5` | Minimum metres between two saved potholes |
| `MAX_GPS_ACCURACY_M` | `100` | Skip saving when the GPS fix is rougher than this (`0` turns the check off) |

The cooldown and distance checks stop the same pothole being saved dozens of times while it stays in view.

## Good to know

- The saved coordinates are where the phone/camera was, not the pothole itself. Expect a few metres of offset. Mounting the phone facing forward and keeping speed low keeps it small.
- Desktop browsers often report Wi-Fi-based locations that are hundreds of metres off, so they get skipped by `MAX_GPS_ACCURACY_M`. A phone with GPS gives usable fixes.
- With a CPU only, expect a few frames per second with `yolov8n`. A GPU raises that a lot.
