# ClassSense

Classroom attention monitor. A camera feed is analysed live for head direction, hand activity and phones, and shown on a dashboard. All cues are advisory only and are meant to help a teacher notice, not to judge a student.

## What it detects

| Cue | Colour | Meaning |
|---|---|---|
| Attentive | Green | Looking forward |
| Looking away | Orange | Head turned sideways or tipped up |
| Head down | Red | Looking down with no hand activity seen |
| Writing / reading | Blue | Looking down while a hand is moving below the chin |
| Too far to read | Grey | Face too small to measure |
| Phone | Red "Phone" box | Phone seen near a student |
| Hand raised | Hand icon | Wrist above the nose |

## How it works

1. **YuNet** finds faces and `run_live.py` (`SimpleTracker`) gives each face an id.
2. **MediaPipe** (`mp_pitch.py`) and `head_pose.py` estimate head turn and tilt.
3. **YOLO26-pose** (`yolo26_people.py`) finds bodies and wrists.
4. **MediaPipe HandLandmarker** (`hand_tracking.py`) finds hands on the full frame.
5. **Phone detector** (`phone_detection.py`) runs a 3-class YOLO26 model (phone, calculator, wallet).
6. `attention.py` turns all of this into a state per student.
7. `server.py` (FastAPI) streams results to the React dashboard over a WebSocket.

## Setup

Python 3.11 is recommended.

    cd ~/Desktop/ClassSense
    python3.11 -m venv venv
    source venv/bin/activate
    pip install ultralytics mediapipe opencv-python fastapi uvicorn numpy
    cd frontend && npm install

If a `requirements.txt` exists, use `pip install -r requirements.txt` instead.

Model files: `yolo26m-pose.pt` downloads automatically on first run. The hand model `cv_modules/models/hand_landmarker.task` must exist. If it is missing:

    curl -L -o cv_modules/models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

## Run

Use two terminal tabs.

Tab 1, backend:

    cd ~/Desktop/ClassSense
    source venv/bin/activate
    python3 server.py

Wait for `Camera running.`

Tab 2, frontend:

    cd ~/Desktop/ClassSense/frontend
    npm run dev

Open http://localhost:5173. The sidebar shows "Online" when the camera is connected and "Sample data" when it is not.

### Server options

| Option | Purpose |
|---|---|
| `--demo` | Fake students, no camera needed |
| `--camera N` | Camera index (default 0) |
| `--phone-model PATH` | Phone model (default `models/object_detection/yolo26n_3class_wallet_v2.pt`) |
| `--no-phones` | Turn phone detection off |
| `--no-yolo26` | Turn YOLO26 body tracking off |
| `--no-hands` | Turn the hand tracker off |
| `--no-mediapipe` | Turn the MediaPipe pitch estimate off |
| `--port N` | Server port (default 8000) |

Environment variables: `CLASSSENSE_YOLO` picks the YOLO26 pose model (default `yolo26m-pose.pt`; use `yolo26s-pose.pt` or `yolo26n-pose.pt` on slower machines) and `CLASSSENSE_DOWN_SECONDS` sets the long head-down timer (default 60).

## Settings page

Changes apply to the live camera immediately and are saved to `data/settings.json`.

| Setting | Default | Effect |
|---|---|---|
| Mode | Normal | Paper mode waits much longer before marking head-down as distracted. Use it for tests or reading time. |
| Looking-away delay | 1.5 s | How long a head turn must last before it turns orange |
| Head-down delay (normal) | 3 s | Head down with no hand seen, before it turns red |
| Head-down delay (paper) | 20 s | Same rule in paper mode |
| Writing sensitivity | 0.12 | Lower means smaller hand movements count as writing |
| Phone confidence | 0.7 | Higher means fewer false phones |
| Detect raised hands | On | Turn off if it fires too often |

The same values are available at `GET /api/settings` and `POST /api/settings`.

## Calibration

Head-angle limits are stored in `data/pose_calibration.json`. To recalibrate for a new camera position:

    python3 scripts/calibrate_pose.py
    python3 scripts/calibrate_front.py

## API

| Endpoint | Purpose |
|---|---|
| `/ws` | Live results, twice a second |
| `/video` | Annotated camera stream |
| `/api/state` | Latest results as JSON |
| `/api/settings` | Read or change settings |
| `/api/analyses` | Recorded video analyses |

## Project layout

    server.py            backend, camera loop and API
    run_live.py          face tracker (SimpleTracker)
    analyze_video.py     analysis of recorded videos
    cv_modules/          attention, head pose, hands, YOLO26, phones, settings
    models/              trained phone, calculator and wallet models
    scripts/             calibration tools
    data/                calibration and settings (local)
    frontend/            React + Vite + Tailwind dashboard

## Known limitations

- A wallet can still be read as a phone, because the models have not seen enough wallets. The fix is more training photos of wallets and look-alikes, then a retrain.
- Writing is guessed from hand movement, not from seeing a pen, so fidgeting can look like writing.
- A student who turns far sideways can briefly get a new id.
- Tested so far with one person at a laptop camera. Behaviour with a full classroom still needs testing.

## Privacy

ClassSense analyses faces and posture of students. Get consent from the school and parents before using it in a real classroom. Do not commit camera frames, recordings or training photos that show people. `dataset_wallet/` and similar folders are git-ignored for this reason.
