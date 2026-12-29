# DroneGuard AI Technical Report

## 1. Problem statement and requirements

DroneGuard AI inspects aerial video, indexes detections, tracks, simulated telemetry, and demo security alerts, then answers operator questions from that evidence. The assignment requires a working pipeline, a grounded analyst, a publicly accessible application, a technical report, and a 5-8 minute walkthrough.

This report uses measured results from the completed M1-M8 pipeline and the M9 query application. Telemetry is simulated. Alerts are demo rules. The system does not claim real-world security accuracy.

## 2. System architecture

The offline pipeline is:

1. Reconstruct VisDrone frame sequences to MP4.
2. Detect objects with YOLO11n on CPU.
3. Track people with ByteTrack.
4. Generate simulated telemetry and synchronize it to frames.
5. Evaluate demo security rules.
6. Publish a SQLite frame index.
7. Answer questions through allowlisted retrieval tools.
8. Optionally phrase the grounded answer with Gemini 3.1 Flash-Lite.

The deployed application does not rerun detection or tracking. Streamlit reads the published SQLite index in read-only mode, calls the existing analyst and query tools, and displays evidence references.

## 3. Dataset and preprocessing

The experiment uses VisDrone sequence `uav0000086_00000_v`.

- Reconstructed frames: 464
- Resolution: 1344 x 756
- Frame rate: 24 FPS
- Indexed experiment window: frames 1-100
- Indexed timestamps: 0.000 to 4.125 seconds

Seven validation sequences were reconstructed in M1. Two odd-height sequences were padded to even output height for MP4 encoding. The live dashboard uses the published 100-frame sample of `uav0000086_00000_v`.

## 4. YOLO object detection

M2 ran YOLO11n on CPU with confidence 0.25 and IoU 0.45.

- Frames processed: 100
- Total detections: 1542
- Class counts: person 1542; bicycle, car, motorcycle, bus, and truck 0
- Average inference time: 61.622 ms
- Processing FPS: 13.361
- Elapsed time: 7.485 s
- Unreadable frames: 0
- Inference errors: 0

These figures describe this sample and this CPU run. They are not a general accuracy claim.

## 5. ByteTrack tracking

M3 tracked people on the clean reconstructed video.

- Observations: 1433
- Unique track IDs: 36
- Detections without ID: 0
- Average track duration: 1.8553 s / 44.528 frames
- Maximum track duration: 4.1667 s / 100 frames
- Average inference time: 71.997 ms
- Processing FPS: 11.575
- Elapsed time: 8.639 s

Unique track IDs are not unique people. ByteTrack may assign a new ID after a lost track.

## 6. Simulated telemetry and synchronization

M4 generated deterministic simulated telemetry with seed 42 and `data_source=simulated`.

- Frames generated: 100
- Battery range: 95.867 to 95.998 percent
- Altitude range: 29.977 to 30.478 m
- Speed range: 0.815 to 1.514 m/s
- Heading range: 27.672 to 48.869 deg

Disclaimer: Simulated telemetry for pipeline testing only. These values do not represent actual VisDrone flight measurements, GPS logs, or real drone sensor data.

## 7. Security rules and alert engine

M5 applied demo rules to the indexed sample.

- Alerts total: 26
- HIGH: 18
- MEDIUM: 7
- INFO: 1
- Restricted-zone intrusion: 12
- Loitering: 13
- Simulated telemetry context: 1
- Suppressed duplicates: 518

Restricted-zone alerts require a track center inside the demo zone for 3 consecutive frames. Loitering becomes MEDIUM at 3.0 s and HIGH at 4.0 s, with gap-aware handling.

Disclaimer: Demo alert generated from VisDrone video analytics and simulated telemetry. This is not real-world security intelligence and does not represent actual VisDrone flight measurements or a certified security assessment.

## 8. SQLite frame indexing

M6 published `outputs/index/uav0000086_00000_v_frame_index.sqlite`.

- Tables: `index_meta`, `frames`, `detections`, `tracks`, `telemetry`, `alerts`
- Frame rows: 100
- Detection rows: 1542
- Track rows: 1433
- Telemetry rows: 100
- Alert rows: 26
- Build time: 0.7421 s
- Database size: 872448 bytes
- Validation errors: 0

The M9 application opens this file read-only and does not rebuild it.

## 9. Agent architecture and tool calling

The M7 analyst uses a deterministic router and an allowlist:

- `get_index_overview`
- `list_alerts`
- `get_alert`
- `explain_alert`
- `search_objects`
- `get_track`
- `get_frame`
- `search_time_range`
- `get_telemetry`

The LLM cannot execute SQL, Python, or shell commands. Session memory supports follow-up questions inside one analyst instance. Ambiguous follow-ups without context ask for a frame number or timestamp.

Published M7 fallback evaluation:

- Scenarios passed: 17/17 plus regression scenario 18
- Tool routing accuracy: 1.0
- Answer count accuracy: 1.0
- Evidence reference coverage: 1.0
- Unsupported claims: 0
- Mean query latency: 13.555 ms
- Max query latency: 49.282 ms

## 10. Gemini 3.1 Flash-Lite integration

M7.5 connected the existing `OptionalLLMClient` to Gemini through the OpenAI-compatible Chat Completions endpoint.

- Model ID: `gemini-3.1-flash-lite`
- Base URL: `https://generativelanguage.googleapis.com/v1beta/openai`
- Request path: `/chat/completions`
- `temperature=0`
- `reasoning_effort=minimal`

A live question, `Show HIGH alerts`, returned a grounded Gemini answer reporting 18 HIGH alerts. Measured latency for that successful grounded response was 2741.582 ms, with `used_fallback=false`.

## 11. Grounding and deterministic fallback

SQLite remains the only factual source. The grounding checker rejects unsupported alert IDs, unsupported numbers, and banned unsupported claims. If the key is missing, the endpoint fails, the response is invalid, or grounding fails, the application returns the deterministic fallback.

M7.5 tests confirmed:

- Missing API key fallback succeeded
- Invalid endpoint fallback succeeded
- A fixture with a fabricated alert ID, unsupported number, and unsupported claim was rejected
- All 18 M7 fallback scenarios passed

## 12. M8 integration testing and evaluation

M8 ran 23 required integration checks and passed 23/23. M1-M7 hashes were unchanged. The traceability question `Explain the restricted-zone alert for track 11` recovered alert ID `RULE_A_RESTRICTED_ZONE:11:demo_restricted_zone:0.0833:HIGH`, frame 3, timestamp 0.0833, track 11, simulated telemetry, and the reconstructed video frame.

## 13. Performance measurements

| Measurement | Value | Notes |
|---|---|---|
| YOLO average inference | 61.622 ms | CPU, 100-frame sample |
| YOLO processing FPS | 13.361 | Offline M2 run |
| ByteTrack processing FPS | 11.575 | Offline M3 run |
| SQLite build | 0.7421 s | Published index |
| M8 SQLite query | 31.844 ms | Published index queries |
| M7 mean analyst latency | 13.555 ms | Fallback evaluation |
| M8 agent mean latency | 8.814 ms | Fallback questions |
| Live Gemini HIGH-alert query | 2741.582 ms | Grounded phrasing, M7.5 |
| M8 total runtime | 25.4865 s | Isolated integration run |

Offline pipeline timings and live LLM latency measure different stages and should not be compared as equivalent.

## 14. M9 application

The deployed runtime targets Python 3.14. Query-only pins are Streamlit 1.69.0, pandas 3.1.2, requests 2.34.2, numpy 2.6.0, pyarrow 26.0.1, and opencv-python-headless 5.1.0.95. PyTorch, TensorFlow, and Ultralytics are excluded from the deployed application.

The M9 dashboard provides six sections:

1. Overview and system health
2. AI Security Analyst
3. Security Alerts
4. Object Detection search
5. Track Explorer
6. Simulated Drone Telemetry

The application displays the annotated 100-frame tracking sample and states the 100-frame coverage. Session state is isolated per Streamlit user session. Temporary analyst logs are written outside published M1-M8 outputs.

Local M9 verification on Python 3.14.2:

- Clean query-only environment installed the pinned requirements and imported the dashboard without torch, tensorflow, or ultralytics.
- SQLite integrity check passed. Missing and corrupt indexes failed closed.
- Overview counts: 100 frames, 1542 detections, 1433 track observations, 26 alerts, 36 track IDs, 18 HIGH alerts.
- Live Gemini question `Show HIGH alerts` returned a grounded answer reporting 18 HIGH alerts with `used_fallback=false` and latency 3022.273 ms.
- Forced fallback and missing-key fallback both returned 18 HIGH alerts with `used_fallback=true`.
- Streamlit AppTest loaded all six sections without exceptions.
- Protected M1-M8 source and published-output hashes were unchanged.

Public Streamlit Community Cloud verification is recorded only after the GitHub repository and platform secrets are available.

## 15. Limitations and future improvements

- The live app covers 100 indexed frames, not all 464 reconstructed frames.
- Only the `person` class appears in this sample.
- Telemetry is simulated.
- Alerts are demo rules, not a certified security assessment.
- Track IDs are not identities.
- Free hosting may sleep when idle.
- Future work could index additional sequences, add authenticated operator review, and evaluate against labeled ground truth. Those steps would still need a clear separation between measured sample results and any later real-world claims.
