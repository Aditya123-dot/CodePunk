# CrowdGuard AI — Crowd Panic Detection System

## Summary

CrowdGuard AI is a real-time crowd panic and stampede detection system designed for public safety and event security. It analyzes live CCTV footage, uploaded video files, or streaming URLs to detect dangerous crowd behavior before it escalates into a stampede. The system uses computer vision and motion analysis to count people, measure crowd density, track movement speed, and compute a live danger score. When a critical threshold is crossed, it automatically fires alerts to security personnel via Telegram. A built-in 2D crowd evacuation simulator lets operators model panic scenarios and test exit strategies before deploying them in the real world.

---

## Project Structure

```
Crowd Panic/
├── backend/
│   ├── main.py              # FastAPI server — REST + WebSocket endpoints
│   ├── model_runner.py      # YOLOv8 inference, optical flow, panic scoring
│   ├── notifier.py          # Telegram alert system
│   ├── requirements.txt     # Python dependencies
│   ├── test_telegram.py     # Telegram bot test script
│   └── uploads/             # Uploaded video files
├── frontend/
│   ├── index.html           # Single-page app shell
│   ├── app.js               # Router, Firebase auth, WebSocket bus
│   ├── styles.css           # Dark-theme UI styles
│   └── pages/
│       ├── home.js          # Landing / about page
│       ├── login.js         # Auth page (Google + Email)
│       ├── dashboard.js     # Live command center UI
│       └── simulator.js     # 2D crowd evacuation simulator
├── best.pt                  # Custom YOLOv8 crowd-specific model
├── pipeline.py              # Offline video processing pipeline
├── train_classifier.py      # ML classifier training script
├── extract_features.py      # Feature extraction from video
├── download_videos.py       # Dataset video downloader
├── panic_classifier.pkl     # Trained panic classifier (scikit-learn)
└── output_annotated.mp4     # Sample annotated output video
```

---

## Core Technologies

### AI / Computer Vision

| Tool | Version | Purpose |
|---|---|---|
| **YOLOv8** (Ultralytics) | Latest | Object detection — person and head detection in dense crowds |
| **OpenCV** (`opencv-python`) | Latest | Video capture, frame processing, optical flow, heatmap generation |
| **SAHI-style Tiled Inference** | Custom | Slices frames into overlapping 512px tiles for detecting small/distant people |
| **Farneback Optical Flow** | OpenCV built-in | Measures crowd movement speed, direction chaos, and flow conflict |
| **PyTorch** (`torch`) | Latest | GPU acceleration for YOLO inference (CUDA if available, CPU fallback) |
| **NumPy** | Latest | Numerical operations — z-score baseline, density variance, smoothing |

### Custom Models

- **`best.pt`** — A crowd-specific YOLOv8 model trained to detect both `head` (class 0) and `person` (class 1). Head detection is used in dense crowds where bodies are occluded, giving significantly better counts than standard person detection alone.
- **`panic_classifier.pkl`** — A scikit-learn `GradientBoostingClassifier` trained on extracted video features (speed, chaos, density variance) to classify panic vs. normal crowd behavior.

### Panic Detection Algorithm

The panic score is computed from four signals, each normalized against an adaptive baseline built from the first 60 frames of the video:

| Signal | Weight | Description |
|---|---|---|
| Speed Z-score | 25% | How much faster the crowd is moving vs. its own baseline |
| Chaos Z-score | 30% | Variance in optical flow direction angles |
| Direction Conflict | 25% | Degree to which people are moving against each other |
| Density Variance Z-score | 20% | Uneven clustering — people piling into certain zones |

A temporal consistency filter requires the score to exceed a threshold for at least 5 of the last 12 frames before it is reported, preventing false positives from brief motion bursts.

---

### Backend

| Tool | Purpose |
|---|---|
| **FastAPI** | Async Python web framework — REST API and WebSocket server |
| **Uvicorn** | ASGI server to run FastAPI |
| **WebSockets** | Real-time bidirectional streaming of annotated frames and stats to the browser |
| **aiofiles** | Async file I/O for video uploads |
| **aiohttp** | Async HTTP client for sending Telegram alerts |
| **yt-dlp** | Resolves YouTube and Twitch stream URLs to direct video streams for OpenCV |
| **python-multipart** | Handles multipart form data for video file uploads |

The backend serves the frontend as static files and exposes:
- `POST /api/upload` — Upload an MP4 video
- `POST /api/stream-url` — Resolve and validate a live stream URL
- `GET /api/health` — Health check
- `WS /ws/stream` — WebSocket endpoint that streams annotated frames + stats in real time

---

### Frontend

| Tool | Purpose |
|---|---|
| **Vanilla JavaScript (ES Modules)** | No framework — pure JS with native module imports |
| **Firebase Authentication** (v10) | Google OAuth and Email/Password login via Firebase JS SDK |
| **Plotly.js** (v2.27) | Interactive charts — danger timeline, people count timeline, density donut, speed sparkline, and the AI danger gauge |
| **Lucide Icons** | SVG icon library used throughout the UI |
| **Google Fonts** (Outfit + Inter) | Typography |
| **HTML5 Canvas API** | Powers the 2D crowd evacuation simulator |
| **WebSocket API** | Connects to the backend stream endpoint for live frame and stats updates |

The frontend is a client-side SPA (Single Page Application) with a custom hash-free router. Navigation between pages does not reload the page, and the WebSocket stream survives page transitions via a persistent background connection (`window._bgStream`).

---

### Authentication

| Tool | Purpose |
|---|---|
| **Firebase** (Google Cloud) | Authentication backend — project `codepunk-19b61` |
| **Google OAuth** | One-click sign-in with Google account |
| **Email/Password Auth** | Standard registration and login |

Protected routes (`/dashboard`, `/simulator`) require authentication. Auth state is tracked globally and persists across page refreshes.

---

### Alerting

| Tool | Purpose |
|---|---|
| **Telegram Bot API** | Sends formatted alert messages to configured chat IDs when crowd count exceeds the threshold (default: 70 people) |
| **aiohttp** | Async HTTP calls to the Telegram API — non-blocking, does not delay frame processing |

Alert messages include people count, danger level percentage, crowd density, speed index, and timestamp. A 60-second cooldown prevents alert spam.

---

### ML Training Pipeline

| Tool | Purpose |
|---|---|
| **scikit-learn** | `GradientBoostingClassifier` with `StandardScaler` pipeline for panic classification |
| **pandas** | Loading and processing the feature CSV dataset |
| **joblib** | Saving and loading the trained classifier |

Training uses 5-fold cross-validation and stratified train/test split. Features are extracted from video using `extract_features.py` and stored in `real_features.csv`.

---

## 2D Crowd Evacuation Simulator

The simulator is a physics-based agent simulation built entirely on the HTML5 Canvas API. It implements a **Social Force Model** where each agent is influenced by:

- **Exit attraction** — agents move toward the nearest exit
- **Agent repulsion** — agents push away from each other when too close
- **Wall repulsion** — agents avoid drawn wall obstacles
- **Boundary repulsion** — agents stay within the canvas
- **Bottleneck slowdown** — agents slow down when too many are crowding an exit
- **Panic contagion** — panicking agents spread panic to nearby normal agents
- **Crushing mechanic** — agents surrounded by too many neighbors become injured
- **Erratic jitter** — at danger level > 70, panicking agents move unpredictably

The simulator can be driven by the live video stream — when "Live Check" mode is active, the agent count and panic level are automatically synced from the real-time detection data.

---

## Key Features

- **Real-time video analysis** — processes uploaded MP4 files or live RTSP/HTTP/YouTube streams
- **SAHI tiled inference** — detects people in high-resolution, dense crowd footage with overlapping tiles and cross-tile NMS
- **Adaptive baseline** — calibrates to each video's normal behavior before scoring anomalies
- **Optical flow heatmap** — visualizes crowd movement direction and speed as a color overlay
- **Live danger gauge** — Plotly gauge showing 0–100% risk score updated every frame
- **Telegram alerts** — automatic push notifications to security personnel
- **Persistent WebSocket stream** — stream continues even when navigating between dashboard and simulator pages
- **2D evacuation simulator** — interactive physics simulation with exits, walls, and live data sync
- **Firebase auth** — secure login with Google or email/password

---

## Setup & Running

### Backend

```bash
cd backend
pip install -r requirements.txt
python main.py
```

The server starts at `http://localhost:8000` and serves both the API and the frontend.

### Requirements

```
fastapi
uvicorn
python-multipart
websockets
ultralytics
opencv-python
numpy
aiofiles
aiohttp
yt-dlp
```

GPU acceleration is used automatically if CUDA is available. Falls back to CPU otherwise.

### Frontend

No build step required. The frontend is served as static files by the FastAPI backend from the `frontend/` directory. Open `http://localhost:8000` in a browser.

---

## Environment Configuration

Before running, configure the following in the source files:

| File | Variable | Description |
|---|---|---|
| `frontend/app.js` | `firebaseConfig` | Firebase project credentials |
| `backend/notifier.py` | `TELEGRAM_BOT_TOKEN` | Telegram bot token from @BotFather |
| `backend/notifier.py` | `ALERT_RECIPIENTS` | List of Telegram chat IDs to receive alerts |
| `backend/notifier.py` | `PEOPLE_THRESHOLD` | People count that triggers an alert (default: 70) |
