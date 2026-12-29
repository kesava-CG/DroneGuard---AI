# DroneGuard AI Walkthrough Script

Target length: 6 minutes 45 seconds. Acceptable range: 5-8 minutes.

Do not show `.env`, API keys, or secret values on screen.

## 0:00-0:40 Introduction

Say: "This is DroneGuard AI, a drone video security analyst built for the FlytBase assignment. It reconstructs VisDrone video, detects and tracks people, attaches simulated telemetry, raises demo alerts, and answers questions from a SQLite evidence index."

Show the public application URL and the title screen.

## 0:40-1:30 Architecture

Say: "The offline pipeline is reconstruction, YOLO11n detection, ByteTrack tracking, simulated telemetry, demo alert rules, and SQLite indexing. The deployed app is query-only. It reads the published index and does not rerun the detector."

Show Overview metrics: 100 frames, 1542 detections, 1433 track observations, 26 alerts.

## 1:30-2:20 Live application and coverage

Say: "The dashboard covers frames 1 to 100 of sequence uav0000086_00000_v. The reconstructed video has 464 frames. Telemetry is simulated, and the alerts are demo rules."

Play the annotated tracking sample. Point out the 100-frame coverage note and both disclaimers.

## 2:20-3:20 Object search and tracking

Open Object Detection search and search for person. Show 1542 detections and 1433 track observations.

Open Track Explorer and look up track 11. Show the observation span and related restricted-zone alert.

Say: "Track IDs are tracker identifiers, not unique people."

## 3:20-4:20 Security alerts

Open Security Alerts, filter HIGH, and show 18 HIGH alerts.

Explain `RULE_A_RESTRICTED_ZONE:11:demo_restricted_zone:0.0833:HIGH` at frame 3, timestamp 0.0833.

Say: "This is a demo restricted-zone rule, not a certified security assessment."

## 4:20-5:30 Natural-language analyst

Open AI Security Analyst. Ask: "Show HIGH alerts."

Then ask: "Explain the restricted-zone alert for track 11."

Ask a follow-up such as "What was the battery then?" to show in-session context.

## 5:30-6:20 Gemini answer and evidence

Show that the successful Gemini response reports 18 HIGH alerts and that `used_fallback` is false when grounding succeeds.

Show evidence references: alert IDs, track IDs, frame numbers, and timestamps.

If useful, enable deterministic fallback and repeat one question to show the grounded fallback path.

## 6:20-6:45 Limitations and conclusion

Say: "This prototype is limited to a 100-frame sample. Telemetry is simulated. Track IDs are not identities. The system reports indexed evidence and does not claim real-world security accuracy. Thank you."
