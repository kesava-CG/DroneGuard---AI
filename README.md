# DroneGuard AI

DroneGuard AI is an evidence-grounded security analyst for a VisDrone aerial video sample. The deployed application is a query-only Streamlit dashboard over a published SQLite frame index. It does not rerun YOLO or ByteTrack at request time.

This project is a hiring-assignment prototype. Alerts come from demo rules. Telemetry is simulated. Results are not real-world security intelligence and do not represent certified flight or sensor measurements.

## What the application does

- Answer natural-language security questions
- Search indexed object detections and tracking IDs
- List and explain security alerts
- Retrieve frame and timestamp evidence
- Show simulated telemetry with a clear disclaimer
- Phrase answers with Gemini 3.1 Flash-Lite when a key is configured
- Fall back to deterministic SQLite answers if Gemini is unavailable or grounding fails

The live sample covers frames 1-100 of reconstructed sequence `uav0000086_00000_v`. That reconstructed video contains 464 frames.

## Local setup

Python 3.14 is the target runtime.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Put a Gemini API key in `.env` as `DRONEGUARD_LLM_API_KEY`. Do not commit `.env`.

Start the dashboard:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

The app opens the published index at `outputs/index/uav0000086_00000_v_frame_index.sqlite` in read-only mode and fails closed if that file is missing or corrupt.

## Configuration

| Variable | Purpose |
|---|---|
| `DRONEGUARD_LLM_API_KEY` | Gemini API key |
| `DRONEGUARD_LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `DRONEGUARD_LLM_MODEL` | `gemini-3.1-flash-lite` |

Local runs load the project-root `.env` without overriding existing process variables. Streamlit Community Cloud uses platform secrets for the same variable names.

## Deployment

Primary host: Streamlit Community Cloud.

1. Push this repository without `.env`, `venv/`, or `data/`.
2. Create a Streamlit Community Cloud app with entry point `app.py`.
3. Select Python 3.14.
4. Add the three Gemini variables as secrets.
5. Open the public URL and confirm Overview, Analyst, Alerts, Detections, Tracks, and Telemetry.

The deployed process installs only the query-only requirements pinned in `requirements.txt`. Those pins include Streamlit, pandas, requests, numpy, pyarrow, and OpenCV headless. PyTorch, TensorFlow, and Ultralytics are not required to serve the dashboard. OpenCV is present only because the published telemetry module imports it when the analyst tools load; the app does not rerun video analytics.

## Pipeline already completed

| Milestone | Result |
|---|---|
| M1 | 7 VisDrone-VID validation sequences reconstructed to MP4 |
| M2 | YOLO11n CPU detection on 100 frames: 1542 person detections |
| M3 | ByteTrack: 1433 observations, 36 track IDs |
| M4 | Simulated telemetry, seed 42 |
| M5 | 26 demo alerts, including 18 HIGH |
| M6 | SQLite frame index |
| M7 | Grounded analyst with deterministic fallback |
| M7.5 | Gemini 3.1 Flash-Lite phrasing |
| M8 | End-to-end integration: 23/23 passed |

## Limitations

- Indexed coverage is 100 frames, not the full 464-frame reconstructed video.
- Telemetry values are simulated.
- Restricted-zone and loitering alerts are demo rules.
- Unique track IDs are not unique people.
- The dashboard does not claim real-world detection or security accuracy.
