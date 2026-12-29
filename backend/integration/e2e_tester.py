"""End-to-end integration tests for the DroneGuard AI M1-M7 pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agent.analyst import SecurityAnalyst
from backend.index.query_engine import FrameQueryEngine


LIMITATIONS = (
    "This integration run covers the indexed 100-frame sample of "
    "uav0000086_00000_v, which contains 464 reconstructed frames. "
    "Telemetry is simulated and is not real drone sensor data. "
    "Alerts come from demo security rules, not a certified security assessment. "
    "Unique track IDs are not equal to unique people."
)

ZONE_TRACKS = [5, 7, 8, 11, 13, 24, 49, 52, 70, 96]
LOITER_TRACKS = [1, 2, 3, 4, 6, 13, 24]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def milestone_paths(project_root: Path) -> list[Path]:
    """Return M1-M7 source and published output files."""
    relative = [
        "backend/video/video_reconstructor.py",
        "backend/detection/__init__.py",
        "backend/detection/yolo_detector.py",
        "backend/tracking/__init__.py",
        "backend/tracking/multi_object_tracker.py",
        "backend/telemetry/__init__.py",
        "backend/telemetry/telemetry_simulator.py",
        "backend/telemetry/telemetry_synchronizer.py",
        "backend/alerts/__init__.py",
        "backend/alerts/rules.py",
        "backend/alerts/alert_engine.py",
        "backend/index/__init__.py",
        "backend/index/frame_indexer.py",
        "backend/index/query_engine.py",
        "backend/agent/__init__.py",
        "backend/agent/tools.py",
        "backend/agent/analyst.py",
        "outputs/videos/reconstruction_manifest.csv",
        "outputs/videos/uav0000086_00000_v.mp4",
        "outputs/videos/uav0000117_02622_v.mp4",
        "outputs/videos/uav0000137_00458_v.mp4",
        "outputs/videos/uav0000182_00000_v.mp4",
        "outputs/videos/uav0000268_05773_v.mp4",
        "outputs/videos/uav0000305_00000_v.mp4",
        "outputs/videos/uav0000339_00001_v.mp4",
        "outputs/detections/uav0000086_00000_v_detections.csv",
        "outputs/detections/uav0000086_00000_v_summary.csv",
        "outputs/detections/uav0000086_00000_v_sample100.mp4",
        "outputs/tracking/uav0000086_00000_v_tracking.csv",
        "outputs/tracking/uav0000086_00000_v_tracking_summary.csv",
        "outputs/tracking/uav0000086_00000_v_sample100_tracking.mp4",
        "outputs/telemetry/uav0000086_00000_v_telemetry.csv",
        "outputs/telemetry/uav0000086_00000_v_telemetry_summary.csv",
        "outputs/telemetry/uav0000086_00000_v_synced_frames.csv",
        "outputs/alerts/uav0000086_00000_v_alerts.csv",
        "outputs/alerts/uav0000086_00000_v_alert_summary.csv",
        "outputs/index/uav0000086_00000_v_frame_index.sqlite",
        "outputs/index/uav0000086_00000_v_index_summary.csv",
        "outputs/agent/uav0000086_00000_v_analyst_eval.csv",
        "outputs/agent/uav0000086_00000_v_analyst_summary.csv",
        "outputs/agent/uav0000086_00000_v_session.jsonl",
    ]
    return [project_root / item for item in relative]


class IntegrationTester:
    """Run verification-first integration tests without rewriting M1-M7 outputs."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = Path(project_root or _PROJECT_ROOT)
        self.output_dir = self.project_root / "outputs" / "integration"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.python = sys.executable
        self.results: list[dict[str, Any]] = []
        self.traceability: dict[str, Any] = {}
        self.performance: dict[str, float] = {}
        self.sandbox = Path(tempfile.mkdtemp(prefix="dg_m8_"))
        self.cli_help: dict[str, str] = {}

    def run(self) -> dict[str, Any]:
        """Execute the full integration suite and write the approved reports."""
        started = time.perf_counter()
        before = self._hash_milestones()
        try:
            self._inspect_cli_flags()
            self.test_video_ingestion()
            self.test_detection_outputs()
            self.test_tracking_outputs()
            self.test_telemetry_outputs()
            self.test_alert_outputs()
            self.test_sqlite_index()
            self.test_cross_stage_relationships()
            self.test_agent_questions()
            self.test_followups_and_isolation()
            self.test_interactive_workflow()
            self.test_error_handling()
            self.test_traceability()
            self.test_disclaimers()
        finally:
            after = self._hash_milestones()
            hashes_ok = before == after
            self._record(
                "integrity",
                "m1_m7_hashes_unchanged",
                hashes_ok,
                {"changed": [path for path in before if before[path] != after.get(path)]},
                required=True,
            )
            self.performance["total_seconds"] = round(time.perf_counter() - started, 4)
            summary = self._write_reports(before, after, hashes_ok)
            shutil.rmtree(self.sandbox, ignore_errors=True)
        return summary

    def _hash_milestones(self) -> dict[str, str]:
        hashes = {}
        for path in milestone_paths(self.project_root):
            hashes[str(path.relative_to(self.project_root)).replace("\\", "/")] = (
                sha256_file(path) if path.is_file() else "MISSING"
            )
        return hashes

    def _record(
        self,
        area: str,
        name: str,
        passed: bool,
        details: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        required: bool = True,
    ) -> None:
        self.results.append(
            {
                "area": area,
                "name": name,
                "passed": bool(passed),
                "required": required,
                "duration_ms": round(duration_ms, 3),
                "details": json.dumps(details or {}, default=str),
            }
        )

    def _cli_help(self, script: Path) -> str:
        if str(script) not in self.cli_help:
            completed = subprocess.run(
                [self.python, str(script), "--help"],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.cli_help[str(script)] = (completed.stdout or "") + (completed.stderr or "")
        return self.cli_help[str(script)]

    def _cli_supports(self, script: Path, flag: str) -> bool:
        return flag in self._cli_help(script)

    def _inspect_cli_flags(self) -> None:
        checks = {
            "telemetry_output_dir": (
                self.project_root / "backend" / "telemetry" / "telemetry_simulator.py",
                "--output-dir",
            ),
            "telemetry_no_sync": (
                self.project_root / "backend" / "telemetry" / "telemetry_simulator.py",
                "--no-sync",
            ),
            "indexer_output_dir": (
                self.project_root / "backend" / "index" / "frame_indexer.py",
                "--output-dir",
            ),
            "analyst_output_dir": (
                self.project_root / "backend" / "agent" / "analyst.py",
                "--output-dir",
            ),
            "analyst_interactive": (
                self.project_root / "backend" / "agent" / "analyst.py",
                "--interactive",
            ),
            "analyst_fallback": (
                self.project_root / "backend" / "agent" / "analyst.py",
                "--fallback",
            ),
            "query_db": (
                self.project_root / "backend" / "index" / "query_engine.py",
                "--db",
            ),
        }
        details = {}
        passed = True
        for name, (script, flag) in checks.items():
            supported = self._cli_supports(script, flag)
            details[name] = supported
            passed = passed and supported
        query_has_output_dir = self._cli_supports(
            self.project_root / "backend" / "index" / "query_engine.py",
            "--output-dir",
        )
        recon_has_output_dir = "--output-dir" in (
            self.project_root / "backend" / "video" / "video_reconstructor.py"
        ).read_text(encoding="utf-8")
        details["query_engine_has_output_dir"] = query_has_output_dir
        details["reconstructor_source_mentions_output_dir"] = recon_has_output_dir
        self._record("cli", "optional_flags_exist_before_use", passed, details)

    def _open_video(self, path: Path) -> dict[str, Any]:
        capture = cv2.VideoCapture(str(path))
        try:
            opened = bool(capture.isOpened())
            info = {
                "opened": opened,
                "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0,
                "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0) if opened else 0.0,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if opened else 0,
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if opened else 0,
                "first_frame_readable": False,
            }
            if opened:
                ok, frame = capture.read()
                info["first_frame_readable"] = bool(ok and frame is not None)
            return info
        finally:
            capture.release()

    def test_video_ingestion(self) -> None:
        started = time.perf_counter()
        manifest = pd.read_csv(self.project_root / "outputs" / "videos" / "reconstruction_manifest.csv")
        videos_ok = True
        video_details = []
        for _, row in manifest.iterrows():
            path = Path(str(row["output_path"]))
            info = self._open_video(path)
            match = (
                row["status"] == "success"
                and bool(row["verified"])
                and info["opened"]
                and info["first_frame_readable"]
                and info["frames"] == int(row["verified_frames"])
                and abs(info["fps"] - float(row["verified_fps"])) < 0.01
            )
            videos_ok = videos_ok and match
            video_details.append({"sequence": row["sequence"], "ok": match, **info})
        sample = self.project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4"
        sample_info = self._open_video(sample)
        sample_ok = (
            sample_info["frames"] == 464
            and abs(sample_info["fps"] - 24.0) < 0.01
            and sample_info["width"] == 1344
            and sample_info["height"] == 756
        )
        self.performance["video_open_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        self._record(
            "m1",
            "reconstructed_videos_verified",
            videos_ok and sample_ok and len(manifest) == 7,
            {"videos": video_details, "sample": sample_info},
            self.performance["video_open_ms"],
        )

        missing = self.sandbox / "missing.mp4"
        missing_info = self._open_video(missing)
        corrupt = self.sandbox / "corrupt.mp4"
        corrupt.write_bytes(b"not-a-video")
        corrupt_info = self._open_video(corrupt)
        self._record(
            "m1",
            "missing_and_corrupt_video_fail_closed",
            (not missing_info["opened"]) and (not corrupt_info["opened"] or not corrupt_info["first_frame_readable"]),
            {"missing": missing_info, "corrupt": corrupt_info},
        )

    def test_detection_outputs(self) -> None:
        detections = pd.read_csv(
            self.project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv"
        )
        summary = pd.read_csv(
            self.project_root / "outputs" / "detections" / "uav0000086_00000_v_summary.csv"
        )
        metrics = dict(zip(summary["metric"], summary["value"]))
        sample = self._open_video(
            self.project_root / "outputs" / "detections" / "uav0000086_00000_v_sample100.mp4"
        )
        required = {"frame_number", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"}
        passed = (
            required.issubset(detections.columns)
            and len(detections) == 1542
            and set(detections["class_name"]) == {"person"}
            and detections["frame_number"].nunique() == 100
            and int(float(metrics["total_detections"])) == 1542
            and sample["opened"]
            and sample["first_frame_readable"]
        )
        self._record(
            "m2",
            "detection_csv_and_sample_video",
            passed,
            {
                "rows": len(detections),
                "classes": sorted(set(detections["class_name"])),
                "sample_video": sample,
            },
        )

    def test_tracking_outputs(self) -> None:
        tracking = pd.read_csv(
            self.project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv"
        )
        detections = pd.read_csv(
            self.project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv"
        )
        expected_ts = ((tracking["frame_number"] - 1) / 24.0).round(4)
        ts_ok = bool(((tracking["timestamp"] - expected_ts).abs() <= 5e-5).all())
        det_counts = detections.groupby("frame_number").size()
        trk_counts = tracking.groupby("frame_number").size()
        more_det = int((det_counts > trk_counts.reindex(det_counts.index).fillna(0)).sum())
        passed = (
            len(tracking) == 1433
            and tracking["track_id"].nunique() == 36
            and int((tracking["track_id"] == 1).sum()) == 100
            and int((tracking["track_id"] == 14).sum()) == 64
            and ts_ok
            and more_det == 70
        )
        self._record(
            "m3",
            "tracking_csv_counts_and_timestamps",
            passed,
            {
                "rows": len(tracking),
                "ids": int(tracking["track_id"].nunique()),
                "frames_with_more_detections_than_tracks": more_det,
            },
        )

    def test_telemetry_outputs(self) -> None:
        telemetry = pd.read_csv(
            self.project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv"
        )
        synced = pd.read_csv(
            self.project_root / "outputs" / "telemetry" / "uav0000086_00000_v_synced_frames.csv"
        )
        tracking = pd.read_csv(
            self.project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv"
        )
        passed = (
            len(telemetry) == 100
            and set(telemetry["data_source"]) == {"simulated"}
            and telemetry["notes"].astype(str).str.contains("Simulated telemetry").all()
            and float(telemetry["battery_percent"].min()) >= 95.867
            and float(telemetry["battery_percent"].max()) <= 95.998
            and len(synced) == len(tracking) == 1433
        )
        join_ok = set(zip(synced["frame_number"], synced["track_id"])) == set(
            zip(tracking["frame_number"], tracking["track_id"])
        )
        self._record(
            "m4",
            "simulated_telemetry_and_sync",
            passed and join_ok,
            {
                "telemetry_rows": len(telemetry),
                "synced_rows": len(synced),
                "data_source": sorted(set(telemetry["data_source"])),
            },
        )

        script = self.project_root / "backend" / "telemetry" / "telemetry_simulator.py"
        if not self._cli_supports(script, "--output-dir") or not self._cli_supports(script, "--no-sync"):
            self._record("m4", "isolated_seed_rerun", False, {"error": "required CLI flags missing"})
            return
        sandbox_tel = self.sandbox / "telemetry"
        sandbox_tel.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        completed = subprocess.run(
            [
                self.python,
                str(script),
                "--output-dir",
                str(sandbox_tel),
                "--no-sync",
                "--seed",
                "42",
                "--max-frames",
                "100",
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.performance["telemetry_rerun_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        regenerated = sandbox_tel / "uav0000086_00000_v_telemetry.csv"
        match = False
        if regenerated.is_file():
            left = pd.read_csv(regenerated)
            right = telemetry
            cols = [
                "frame_number",
                "timestamp",
                "latitude",
                "longitude",
                "altitude_m",
                "heading_deg",
                "speed_mps",
                "battery_percent",
            ]
            match = left[cols].equals(right[cols])
        self._record(
            "m4",
            "isolated_seed_rerun",
            completed.returncode == 0 and match,
            {"returncode": completed.returncode, "values_match": match},
            self.performance["telemetry_rerun_ms"],
        )

    def test_alert_outputs(self) -> None:
        alerts = pd.read_csv(self.project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv")
        zone_tracks = sorted(
            {
                int(value)
                for value in alerts.loc[
                    alerts["event_type"] == "RESTRICTED_ZONE_INTRUSION", "track_id"
                ].dropna()
            }
        )
        loiter_tracks = sorted(
            {
                int(value)
                for value in alerts.loc[alerts["event_type"] == "LOITERING", "track_id"].dropna()
            }
        )
        parents = alerts["parent_alert_id"].dropna().astype(str)
        parents_ok = set(parents).issubset(set(alerts["alert_id"].astype(str)))
        track14 = alerts[alerts["track_id"] == 14]
        passed = (
            len(alerts) == 26
            and int((alerts["event_type"] == "RESTRICTED_ZONE_INTRUSION").sum()) == 12
            and int((alerts["event_type"] == "LOITERING").sum()) == 13
            and zone_tracks == ZONE_TRACKS
            and loiter_tracks == LOITER_TRACKS
            and parents_ok
            and track14.empty
            and alerts["disclaimer"].astype(str).str.contains("simulated", case=False).all()
        )
        self._record(
            "m5",
            "alert_counts_ids_and_parents",
            passed,
            {"alerts": len(alerts), "zone_tracks": zone_tracks, "loiter_tracks": loiter_tracks},
        )

    def test_sqlite_index(self) -> None:
        db_path = self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"
        connection = sqlite3.connect(str(db_path))
        try:
            counts = {
                table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ["index_meta", "frames", "detections", "tracks", "telemetry", "alerts"]
            }
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
            frames = [
                row[0]
                for row in connection.execute("SELECT frame_number FROM frames ORDER BY frame_number")
            ]
        finally:
            connection.close()
        counts_ok = counts == {
            "index_meta": 1,
            "frames": 100,
            "detections": 1542,
            "tracks": 1433,
            "telemetry": 100,
            "alerts": 26,
        }
        self._record(
            "m6",
            "sqlite_counts_and_integrity",
            counts_ok and str(integrity).lower() == "ok" and not fk_issues and frames == list(range(1, 101)),
            {"counts": counts, "integrity": integrity, "fk_issues": len(fk_issues)},
        )

        engine = FrameQueryEngine(db_path)
        started = time.perf_counter()
        person = engine.search_by_class("person")
        car = engine.search_by_class("car")
        track = engine.search_by_track_id(1)
        frame = engine.get_frame(73)
        span = engine.search_by_time_range(3.0, 4.125)
        self.performance["sqlite_query_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        query_ok = (
            person["detection_count"] == 1542
            and person["track_count"] == 1433
            and car["detection_count"] == 0
            and track["observation_count"] == 100
            and len(frame["alerts"]) == 6
            and span["frame_count"] == 28
            and span["alert_count"] == 15
        )
        self._record(
            "m6",
            "published_index_queries",
            query_ok,
            {
                "person_detections": person["detection_count"],
                "car_detections": car["detection_count"],
                "track1": track["observation_count"],
                "frame73_alerts": len(frame["alerts"]),
                "range_frames": span["frame_count"],
            },
            self.performance["sqlite_query_ms"],
        )

        script = self.project_root / "backend" / "index" / "frame_indexer.py"
        if not self._cli_supports(script, "--output-dir"):
            self._record("m6", "isolated_index_rebuild", False, {"error": "--output-dir missing"})
            return
        sandbox_index = self.sandbox / "index"
        sandbox_index.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        completed = subprocess.run(
            [self.python, str(script), "--output-dir", str(sandbox_index)],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.performance["index_rebuild_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        rebuilt = sandbox_index / "uav0000086_00000_v_frame_index.sqlite"
        ids_match = False
        if rebuilt.is_file():
            ids_match = self._index_ids(db_path) == self._index_ids(rebuilt)
        published_still_present = db_path.is_file()
        self._record(
            "m6",
            "isolated_index_rebuild",
            completed.returncode == 0 and ids_match and published_still_present,
            {"returncode": completed.returncode, "ids_match": ids_match},
            self.performance["index_rebuild_ms"],
        )

    def _index_ids(self, db_path: Path) -> dict[str, list[str]]:
        connection = sqlite3.connect(str(db_path))
        try:
            return {
                "detections": [
                    row[0]
                    for row in connection.execute(
                        "SELECT detection_id FROM detections ORDER BY detection_id"
                    )
                ],
                "tracks": [
                    row[0]
                    for row in connection.execute(
                        "SELECT track_obs_id FROM tracks ORDER BY track_obs_id"
                    )
                ],
                "alerts": [
                    row[0]
                    for row in connection.execute("SELECT alert_id FROM alerts ORDER BY alert_id")
                ],
            }
        finally:
            connection.close()

    def test_cross_stage_relationships(self) -> None:
        detections = pd.read_csv(
            self.project_root / "outputs" / "detections" / "uav0000086_00000_v_detections.csv"
        )
        tracking = pd.read_csv(
            self.project_root / "outputs" / "tracking" / "uav0000086_00000_v_tracking.csv"
        )
        telemetry = pd.read_csv(
            self.project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv"
        )
        alerts = pd.read_csv(self.project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv")
        connection = sqlite3.connect(
            str(self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite")
        )
        try:
            sqlite_counts = {
                "detections": connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0],
                "tracks": connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0],
                "telemetry": connection.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0],
                "alerts": connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0],
            }
        finally:
            connection.close()
        passed = (
            sqlite_counts["detections"] == len(detections) == 1542
            and sqlite_counts["tracks"] == len(tracking) == 1433
            and sqlite_counts["telemetry"] == len(telemetry) == 100
            and sqlite_counts["alerts"] == len(alerts) == 26
            and set(tracking["frame_number"]).issubset(set(detections["frame_number"]))
            and set(alerts["frame_number"]).issubset(set(telemetry["frame_number"]))
        )
        self._record("cross", "csv_sqlite_count_alignment", passed, sqlite_counts)

    def _analyst(self, session_name: str) -> SecurityAnalyst:
        return SecurityAnalyst(
            db_path=self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite",
            output_dir=self.sandbox / "agent",
            force_fallback=True,
            session_name=session_name,
        )

    def test_agent_questions(self) -> None:
        analyst = self._analyst("m8-agent")
        cases = [
            ("List restricted-zone intrusions", ["12", "alert_id="]),
            ("Which tracks have loitering alerts?", ["13", "1, 2, 3, 4, 6, 13, 24"]),
            ("Show HIGH alerts", ["18"]),
            ("Search for people", ["1542", "1433"]),
            ("Search for cars", ["No indexed detections"]),
            ("Show observations for track ID 1", ["100 observations"]),
            ("Show observations for track ID 14", ["64 observations", "No loitering alert"]),
            ("Show frame 73", ["6 alerts", "simulated"]),
            ("Show frames from 3.0 to 4.125", ["28 frames", "15 alerts"]),
            (
                "What is the battery, altitude, speed and flight status at frame 73?",
                ["95.902", "30.162", "1.184", "patrol", "simulated"],
            ),
            (
                "Explain the restricted-zone alert for track 11",
                ["RULE_A_RESTRICTED_ZONE:11:demo_restricted_zone:0.0833:HIGH", "3 consecutive frames"],
            ),
            (
                "Explain the HIGH loitering alert for track 13",
                ["RULE_B_LOITERING:13:scene:4.0000:HIGH", "RULE_B_LOITERING:13:scene:3.0000:MEDIUM"],
            ),
            ("Summarize the indexed video", ["100 frames", "26 alerts", "1542", "1433"]),
            ("Show frame 200", ["outside the indexed sample"]),
            ("Was there a fire in the video?", ["do not contain evidence"]),
        ]
        started = time.perf_counter()
        failures = []
        latencies = []
        for question, needles in cases:
            result = analyst.ask(question)
            latencies.append(result["latency_ms"])
            missing = [needle for needle in needles if needle not in result["answer"]]
            if missing or not result["used_fallback"]:
                failures.append({"question": question, "missing": missing, "intent": result["intent"]})
        self.performance["agent_questions_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        self.performance["agent_mean_latency_ms"] = round(sum(latencies) / len(latencies), 3)
        self._record(
            "m7",
            "agent_question_set",
            not failures,
            {"failures": failures, "mean_latency_ms": self.performance["agent_mean_latency_ms"]},
            self.performance["agent_questions_ms"],
        )

    def test_followups_and_isolation(self) -> None:
        follow = self._analyst("m8-follow")
        follow.ask("Which tracks have loitering alerts?")
        explained = follow.ask("Why was that HIGH alert raised?")
        frame_session = self._analyst("m8-frame")
        frame_session.ask("Show frame 73")
        battery = frame_session.ask("What was the battery then?")
        fresh = self._analyst("m8-fresh")
        ambiguous = fresh.ask("What was the battery then?")
        session_a = self._analyst("m8-a")
        session_b = self._analyst("m8-b")
        session_a.ask("Show frame 73")
        leaked = session_b.ask("What was the battery then?")
        passed = (
            explained["intent"] == "followup_explain"
            and "HIGH" in explained["answer"]
            and battery["intent"] == "followup_telemetry"
            and "95.902" in battery["answer"]
            and ambiguous["intent"] == "need_frame_or_timestamp"
            and "Please specify a frame number or timestamp" in ambiguous["answer"]
            and "95.998" not in ambiguous["answer"]
            and leaked["intent"] == "need_frame_or_timestamp"
            and "95.902" not in leaked["answer"]
        )
        self._record(
            "m7",
            "followups_and_session_isolation",
            passed,
            {
                "followup_intent": explained["intent"],
                "contextual_battery": battery["intent"],
                "fresh_intent": ambiguous["intent"],
                "isolated_intent": leaked["intent"],
            },
        )

    def test_interactive_workflow(self) -> None:
        script = self.project_root / "backend" / "agent" / "analyst.py"
        if not all(
            self._cli_supports(script, flag)
            for flag in ("--interactive", "--fallback", "--output-dir", "--db")
        ):
            self._record("m7", "interactive_cli", False, {"error": "required analyst flags missing"})
            return
        agent_dir = self.sandbox / "interactive"
        agent_dir.mkdir(parents=True, exist_ok=True)
        db_path = self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"
        session = subprocess.run(
            [
                self.python,
                str(script),
                "--interactive",
                "--fallback",
                "--output-dir",
                str(agent_dir),
                "--db",
                str(db_path),
            ],
            cwd=self.project_root,
            input="List restricted-zone intrusions\nShow frame 73\nWhat was the battery then?\nquit\n",
            capture_output=True,
            text=True,
            check=False,
        )
        isolated = subprocess.run(
            [
                self.python,
                str(script),
                "--interactive",
                "--fallback",
                "--output-dir",
                str(agent_dir),
                "--db",
                str(db_path),
            ],
            cwd=self.project_root,
            input="What was the battery then?\nquit\n",
            capture_output=True,
            text=True,
            check=False,
        )
        passed = (
            session.returncode == 0
            and "Found 12 restricted-zone intrusion alerts" in session.stdout
            and "Frame 73" in session.stdout
            and "95.902" in session.stdout
            and isolated.returncode == 0
            and "Please specify a frame number or timestamp" in isolated.stdout
            and "95.902" not in isolated.stdout
        )
        self._record(
            "m7",
            "interactive_cli",
            passed,
            {
                "session_returncode": session.returncode,
                "isolated_returncode": isolated.returncode,
                "session_has_battery": "95.902" in session.stdout,
                "isolated_asks": "Please specify a frame number or timestamp" in isolated.stdout,
            },
        )

    def test_error_handling(self) -> None:
        script = self.project_root / "backend" / "index" / "frame_indexer.py"
        fail_dir = self.sandbox / "fail_index"
        fail_dir.mkdir(parents=True, exist_ok=True)
        missing = subprocess.run(
            [
                self.python,
                str(script),
                "--output-dir",
                str(fail_dir),
                "--detections-csv",
                str(self.sandbox / "missing_detections.csv"),
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        published = list(fail_dir.glob("*.sqlite"))
        self._record(
            "errors",
            "missing_detections_no_success_db",
            missing.returncode != 0 and not published,
            {"returncode": missing.returncode, "sqlite_files": [path.name for path in published]},
        )

        corrupt_csv = self.sandbox / "corrupt_detections.csv"
        corrupt_csv.write_text("not_a_valid_schema\n1\n", encoding="utf-8")
        corrupt_dir = self.sandbox / "corrupt_index"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        corrupt = subprocess.run(
            [
                self.python,
                str(script),
                "--output-dir",
                str(corrupt_dir),
                "--detections-csv",
                str(corrupt_csv),
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self._record(
            "errors",
            "corrupt_csv_rejected",
            corrupt.returncode != 0 and not list(corrupt_dir.glob("*.sqlite")),
            {"returncode": corrupt.returncode},
        )

        missing_db = self.sandbox / "missing.sqlite"
        analyst_script = self.project_root / "backend" / "agent" / "analyst.py"
        missing_agent = subprocess.run(
            [
                self.python,
                str(analyst_script),
                "--question",
                "List restricted-zone intrusions",
                "--db",
                str(missing_db),
                "--output-dir",
                str(self.sandbox / "missing_agent"),
                "--fallback",
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self._record(
            "errors",
            "missing_index_agent_fails",
            missing_agent.returncode != 0,
            {"returncode": missing_agent.returncode, "stderr": missing_agent.stderr[-300:]},
        )

        env = os.environ.copy()
        env.pop("DRONEGUARD_LLM_API_KEY", None)
        env["DRONEGUARD_LLM_BASE_URL"] = "http://127.0.0.1:9"
        llm_dir = self.sandbox / "llm_unavailable"
        llm_dir.mkdir(parents=True, exist_ok=True)
        unavailable = subprocess.run(
            [
                self.python,
                str(analyst_script),
                "--question",
                "Show HIGH alerts",
                "--output-dir",
                str(llm_dir),
                "--db",
                str(self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"),
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        env_with_key = env.copy()
        env_with_key["DRONEGUARD_LLM_API_KEY"] = "invalid-test-key"
        bad_llm = subprocess.run(
            [
                self.python,
                str(analyst_script),
                "--question",
                "Show HIGH alerts",
                "--output-dir",
                str(llm_dir),
                "--db",
                str(self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"),
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
            env=env_with_key,
        )
        self._record(
            "errors",
            "unavailable_llm_uses_fallback",
            unavailable.returncode == 0
            and "Found 18 HIGH alerts" in unavailable.stdout
            and bad_llm.returncode == 0
            and "Found 18 HIGH alerts" in bad_llm.stdout,
            {
                "no_key_returncode": unavailable.returncode,
                "bad_endpoint_returncode": bad_llm.returncode,
            },
        )

        tel_script = self.project_root / "backend" / "telemetry" / "telemetry_simulator.py"
        missing_video_dir = self.sandbox / "missing_video_tel"
        missing_video_dir.mkdir(parents=True, exist_ok=True)
        missing_video = subprocess.run(
            [
                self.python,
                str(tel_script),
                "--video",
                str(self.sandbox / "does_not_exist.mp4"),
                "--output-dir",
                str(missing_video_dir),
                "--no-sync",
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        summary_path = missing_video_dir / "uav0000086_00000_v_telemetry_summary.csv"
        # Video stem comes from the missing filename, so also accept any failed summary.
        summaries = list(missing_video_dir.glob("*summary.csv"))
        failed_status = False
        for path in summaries:
            frame = pd.read_csv(path)
            metrics = dict(zip(frame["metric"], frame["value"]))
            failed_status = failed_status or metrics.get("status") == "failed"
        self._record(
            "errors",
            "missing_video_telemetry_fails",
            missing_video.returncode != 0 or failed_status,
            {
                "returncode": missing_video.returncode,
                "summaries": [path.name for path in summaries],
                "failed_status": failed_status,
                "default_summary_exists": summary_path.exists(),
            },
        )

    def test_traceability(self) -> None:
        analyst = self._analyst("m8-trace")
        question = "Explain the restricted-zone alert for track 11"
        started = time.perf_counter()
        result = analyst.ask(question)
        self.performance["traceability_question_ms"] = result["latency_ms"]
        db_path = self.project_root / "outputs" / "index" / "uav0000086_00000_v_frame_index.sqlite"
        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row
        try:
            alert = dict(
                connection.execute(
                    "SELECT * FROM alerts WHERE alert_id = ?",
                    ("RULE_A_RESTRICTED_ZONE:11:demo_restricted_zone:0.0833:HIGH",),
                ).fetchone()
            )
            track = dict(
                connection.execute(
                    "SELECT * FROM tracks WHERE track_obs_id = ?",
                    ("uav0000086_00000_v:3:11",),
                ).fetchone()
            )
            detections = [
                dict(row)
                for row in connection.execute(
                    "SELECT detection_id, frame_number, class_name, confidence FROM detections WHERE frame_number = 3"
                )
            ]
            telemetry = dict(
                connection.execute("SELECT * FROM telemetry WHERE frame_number = 3").fetchone()
            )
        finally:
            connection.close()

        video_path = self.project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4"
        capture = cv2.VideoCapture(str(video_path))
        frame_readable = False
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 2)
            ok, frame = capture.read()
            frame_readable = bool(ok and frame is not None)
        finally:
            capture.release()

        chain = {
            "question": question,
            "answer_contains_alert_id": alert["alert_id"] in result["answer"],
            "alert": {
                "alert_id": alert["alert_id"],
                "frame_number": alert["frame_number"],
                "timestamp": alert["timestamp"],
                "track_id": alert["track_id"],
                "event_type": alert["event_type"],
                "rule_id": alert["rule_id"],
            },
            "track": {
                "track_obs_id": track["track_obs_id"],
                "frame_number": track["frame_number"],
                "timestamp": track["timestamp"],
                "track_id": track["track_id"],
            },
            "detections_on_frame_3": {
                "count": len(detections),
                "sample_ids": [row["detection_id"] for row in detections[:5]],
            },
            "telemetry": {
                "frame_number": telemetry["frame_number"],
                "timestamp": telemetry["timestamp"],
                "battery_percent": telemetry["battery_percent"],
                "data_source": telemetry["data_source"],
                "notes": telemetry["notes"],
            },
            "video": {
                "path": str(video_path),
                "frame_number": 3,
                "readable": frame_readable,
            },
        }
        loiter = analyst.ask("Explain the HIGH loitering alert for track 13")
        chain["loitering_follow_on"] = {
            "question": "Explain the HIGH loitering alert for track 13",
            "high_alert": "RULE_B_LOITERING:13:scene:4.0000:HIGH" in loiter["answer"],
            "parent_alert": "RULE_B_LOITERING:13:scene:3.0000:MEDIUM" in loiter["answer"],
        }
        passed = (
            chain["answer_contains_alert_id"]
            and alert["frame_number"] == 3
            and track["track_id"] == 11
            and len(detections) > 0
            and telemetry["data_source"] == "simulated"
            and frame_readable
            and chain["loitering_follow_on"]["high_alert"]
            and chain["loitering_follow_on"]["parent_alert"]
        )
        self.traceability = chain
        self._record(
            "trace",
            "question_to_video_detection_track_telemetry_alert",
            passed,
            chain,
            round((time.perf_counter() - started) * 1000.0, 3),
        )

    def test_disclaimers(self) -> None:
        telemetry = pd.read_csv(
            self.project_root / "outputs" / "telemetry" / "uav0000086_00000_v_telemetry.csv"
        )
        alerts = pd.read_csv(self.project_root / "outputs" / "alerts" / "uav0000086_00000_v_alerts.csv")
        analyst = self._analyst("m8-disclaimer")
        answer = analyst.ask("Summarize the indexed video")["answer"]
        passed = (
            telemetry["notes"].astype(str).str.contains("Simulated telemetry").all()
            and alerts["disclaimer"].astype(str).str.contains("simulated", case=False).all()
            and "simulated" in answer.lower()
            and "100-frame" in answer
            and "464" in answer
        )
        self._record(
            "limits",
            "simulated_and_demo_limitations_disclosed",
            passed,
            {"answer_excerpt": answer[:240]},
        )

    def _write_reports(
        self,
        before: dict[str, str],
        after: dict[str, str],
        hashes_ok: bool,
    ) -> dict[str, Any]:
        required = [row for row in self.results if row["required"]]
        passed = [row for row in required if row["passed"]]
        failed = [row for row in required if not row["passed"]]
        status = "success" if not failed and hashes_ok else "failed"
        results_path = self.output_dir / "e2e_results.csv"
        with results_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["area", "name", "passed", "required", "duration_ms", "details"],
            )
            writer.writeheader()
            writer.writerows(self.results)

        summary = {
            "status": status,
            "required_tests": len(required),
            "required_passed": len(passed),
            "required_failed": len(failed),
            "m1_m7_hashes_unchanged": hashes_ok,
            "video_open_ms": self.performance.get("video_open_ms"),
            "sqlite_query_ms": self.performance.get("sqlite_query_ms"),
            "agent_mean_latency_ms": self.performance.get("agent_mean_latency_ms"),
            "traceability_question_ms": self.performance.get("traceability_question_ms"),
            "telemetry_rerun_ms": self.performance.get("telemetry_rerun_ms"),
            "index_rebuild_ms": self.performance.get("index_rebuild_ms"),
            "total_seconds": self.performance.get("total_seconds"),
            "limitations": LIMITATIONS,
        }
        summary_path = self.output_dir / "e2e_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
            writer.writeheader()
            for key, value in summary.items():
                writer.writerow({"metric": key, "value": value})

        trace_path = self.output_dir / "e2e_traceability.json"
        trace_path.write_text(json.dumps(self.traceability, indent=2, default=str), encoding="utf-8")

        report_lines = [
            "DroneGuard AI M8 end-to-end integration report",
            f"Status: {status}",
            f"Required tests: {len(passed)}/{len(required)} passed",
            f"M1-M7 hashes unchanged: {hashes_ok}",
            "",
            "Limitations:",
            LIMITATIONS,
            "",
            "Performance:",
        ]
        for key, value in self.performance.items():
            report_lines.append(f"- {key}: {value}")
        report_lines.extend(["", "Results:"])
        for row in self.results:
            mark = "PASS" if row["passed"] else "FAIL"
            report_lines.append(
                f"- [{mark}] {row['area']} / {row['name']} ({row['duration_ms']} ms)"
            )
        if failed:
            report_lines.extend(["", "Failed required tests:"])
            for row in failed:
                report_lines.append(f"- {row['area']} / {row['name']}: {row['details']}")
        report_lines.extend(["", "Traceability chain:", json.dumps(self.traceability, indent=2)])
        report_path = self.output_dir / "e2e_report.txt"
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        summary["results_csv"] = str(results_path)
        summary["summary_csv"] = str(summary_path)
        summary["traceability_json"] = str(trace_path)
        summary["report_txt"] = str(report_path)
        summary["failed"] = failed
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DroneGuard AI end-to-end integration tester")
    parser.add_argument("--test", action="store_true", help="Run the full integration suite.")
    args = parser.parse_args()
    if not args.test:
        raise SystemExit("Specify --test to run the integration suite.")
    summary = IntegrationTester().run()
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"}, indent=2))
    if summary["status"] != "success":
        for row in summary.get("failed") or []:
            print(f"FAILED {row['area']} / {row['name']}: {row['details']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
