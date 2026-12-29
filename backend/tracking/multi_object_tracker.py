"""YOLO11n + ByteTrack multi-object tracking engine for drone videos."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


LOGGER = logging.getLogger("droneguard.tracking")

PERSON_CLASS_ID = 0
PERSON_CLASS_NAME = "person"
TRACKING_FIELDS = [
    "frame_number",
    "timestamp",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]
SUMMARY_FIELDS = ["metric", "value"]
BOX_COLOR = (0, 220, 255)


class MultiObjectTrackingEngine:
    """Track people across video frames with YOLO11n detections and ByteTrack IDs."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        max_frames: int | None = 100,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        """Initialize the tracker and load existing YOLO11n weights.

        Args:
            weights_path: Path to local YOLO11n weights. Defaults to ``models/yolo11n.pt``.
            output_dir: Directory for tracking video and CSV reports.
            conf_threshold: Minimum detection confidence passed to YOLO.
            iou_threshold: NMS IoU threshold.
            device: Inference device. CPU is required for this environment.
            max_frames: Optional frame limit. ``None`` processes the full video.
            tracker_config: Ultralytics tracker configuration name.
        """
        if not 0.0 < conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be in the range (0, 1].")
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in the range (0, 1].")
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be greater than 0 when provided.")

        self.project_root = Path(__file__).resolve().parents[2]
        self.weights_path = Path(
            weights_path or (self.project_root / "models" / "yolo11n.pt")
        )
        self.output_dir = Path(
            output_dir or (self.project_root / "outputs" / "tracking")
        )
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.max_frames = max_frames
        self.tracker_config = tracker_config
        self._tracker_initialized = False

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"YOLO11n weights not found: {self.weights_path}"
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Loading YOLO11n weights from %s", self.weights_path)
        self.model = YOLO(str(self.weights_path))
        LOGGER.info("YOLO11n loaded on device '%s'", self.device)

    def process_video(self, video_path: str | Path) -> dict[str, Any]:
        """Track people in a video and write annotated output plus CSV reports.

        Args:
            video_path: Path to a reconstructed source video.

        Returns:
            Summary dictionary with tracking metrics and output paths.
        """
        video_path = Path(video_path)
        summary = self._empty_summary(video_path)
        self._reset_tracker_state()

        if not video_path.exists():
            summary["status"] = "failed"
            summary["error"] = f"Video not found: {video_path}"
            LOGGER.error(summary["error"])
            self._write_summary(summary)
            return summary

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            summary["status"] = "failed"
            summary["error"] = f"OpenCV could not open video: {video_path}"
            LOGGER.error(summary["error"])
            self._write_summary(summary)
            return summary

        writer: cv2.VideoWriter | None = None
        observations: list[dict[str, Any]] = []
        inference_times: list[float] = []
        frames_processed = 0
        unreadable_frames = 0
        tracking_errors = 0
        detections_without_id = 0
        started = time.perf_counter()

        try:
            source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
            if source_fps <= 0:
                source_fps = 24.0

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            output_width, output_height = self._even_size(width, height)

            stem = video_path.stem
            sample_tag = (
                f"sample{self.max_frames}" if self.max_frames is not None else "full"
            )
            annotated_path = (
                self.output_dir / f"{stem}_{sample_tag}_tracking.mp4"
            )
            tracking_csv = self.output_dir / f"{stem}_tracking.csv"
            summary_csv = self.output_dir / f"{stem}_tracking_summary.csv"

            summary["source_fps"] = round(source_fps, 3)
            summary["source_width"] = width
            summary["source_height"] = height
            summary["output_width"] = output_width
            summary["output_height"] = output_height
            summary["annotated_video"] = str(annotated_path)
            summary["tracking_csv"] = str(tracking_csv)
            summary["summary_csv"] = str(summary_csv)

            writer = cv2.VideoWriter(
                str(annotated_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (output_width, output_height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"Failed to open VideoWriter for {annotated_path.name}."
                )

            LOGGER.info(
                "Tracking %s (max_frames=%s, conf=%.2f, iou=%.2f, tracker=%s)",
                video_path.name,
                self.max_frames,
                self.conf_threshold,
                self.iou_threshold,
                self.tracker_config,
            )

            while True:
                if self.max_frames is not None and frames_processed >= self.max_frames:
                    break

                ok, frame = capture.read()
                if not ok:
                    if frames_processed == 0:
                        unreadable_frames += 1
                    break

                if frame is None or frame.size == 0:
                    unreadable_frames += 1
                    LOGGER.warning(
                        "Skipping unreadable frame %s in %s",
                        frames_processed + 1,
                        video_path.name,
                    )
                    continue

                frame_number = frames_processed + 1
                timestamp = (frame_number - 1) / source_fps
                annotated = self._pad_frame(frame, output_width, output_height)

                try:
                    frame_tracks, missing_ids, inference_seconds = self._track_frame(
                        annotated,
                        frame_number,
                        timestamp,
                    )
                except Exception as exc:
                    tracking_errors += 1
                    LOGGER.exception(
                        "Tracking failed on frame %s of %s: %s",
                        frame_number,
                        video_path.name,
                        exc,
                    )
                    writer.write(annotated)
                    frames_processed += 1
                    continue

                inference_times.append(inference_seconds)
                detections_without_id += missing_ids
                observations.extend(frame_tracks)
                writer.write(self._draw_tracks(annotated, frame_tracks))
                frames_processed += 1

                if frames_processed % 25 == 0:
                    LOGGER.info(
                        "Processed %s frames from %s",
                        frames_processed,
                        video_path.name,
                    )
        except Exception as exc:
            summary["status"] = "failed"
            summary["error"] = str(exc)
            LOGGER.exception("Tracking failed for %s: %s", video_path.name, exc)
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        elapsed = time.perf_counter() - started
        track_stats = self._compute_track_stats(
            observations,
            fps=float(summary["source_fps"] or 24.0),
        )

        summary["frames_processed"] = frames_processed
        summary["unreadable_frames"] = unreadable_frames
        summary["tracking_errors"] = tracking_errors
        summary["detections_without_id"] = detections_without_id
        summary["total_observations"] = len(observations)
        summary["unique_track_ids"] = track_stats["unique_track_ids"]
        summary["average_track_duration_seconds"] = track_stats[
            "average_track_duration_seconds"
        ]
        summary["max_track_duration_seconds"] = track_stats[
            "max_track_duration_seconds"
        ]
        summary["average_track_duration_frames"] = track_stats[
            "average_track_duration_frames"
        ]
        summary["max_track_duration_frames"] = track_stats["max_track_duration_frames"]
        summary["elapsed_seconds"] = round(elapsed, 3)
        summary["average_inference_time_ms"] = (
            round((sum(inference_times) / len(inference_times)) * 1000.0, 3)
            if inference_times
            else 0.0
        )
        summary["processing_fps"] = (
            round(frames_processed / elapsed, 3) if elapsed > 0 else 0.0
        )

        if summary["status"] != "failed":
            if frames_processed == 0:
                summary["status"] = "failed"
                summary["error"] = "No frames were processed from the source video."
            elif tracking_errors or unreadable_frames:
                summary["status"] = "completed_with_warnings"
            else:
                summary["status"] = "success"
        elif not summary.get("error"):
            summary["error"] = "Tracking ended without a successful status."

        self._write_tracking_csv(Path(summary["tracking_csv"]), observations)
        self._write_summary(summary)
        self._log_summary(summary)
        return summary

    def _track_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float,
    ) -> tuple[list[dict[str, Any]], int, float]:
        """Run YOLO11n + ByteTrack on one frame and return person tracks."""
        persist = self._tracker_initialized
        started = time.perf_counter()
        results = self.model.track(
            source=frame,
            persist=persist,
            tracker=self.tracker_config,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )
        inference_seconds = time.perf_counter() - started
        self._tracker_initialized = True

        tracks: list[dict[str, Any]] = []
        missing_ids = 0
        if not results:
            return tracks, missing_ids, inference_seconds

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return tracks, missing_ids, inference_seconds

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = None
        if boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)

        for index, (box, confidence, class_id) in enumerate(
            zip(xyxy, confidences, class_ids)
        ):
            if int(class_id) != PERSON_CLASS_ID:
                continue

            if track_ids is None:
                missing_ids += 1
                continue

            track_id = int(track_ids[index])
            if track_id < 0:
                missing_ids += 1
                continue

            x1, y1, x2, y2 = [float(value) for value in box]
            tracks.append(
                {
                    "frame_number": frame_number,
                    "timestamp": round(float(timestamp), 4),
                    "track_id": track_id,
                    "class_name": PERSON_CLASS_NAME,
                    "confidence": round(float(confidence), 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                }
            )

        return tracks, missing_ids, inference_seconds

    def _draw_tracks(
        self,
        frame: np.ndarray,
        tracks: list[dict[str, Any]],
    ) -> np.ndarray:
        """Draw person boxes with persistent IDs and confidence scores."""
        annotated = frame.copy()
        for track in tracks:
            x1 = int(round(track["x1"]))
            y1 = int(round(track["y1"]))
            x2 = int(round(track["x2"]))
            y2 = int(round(track["y2"]))
            label = (
                f"PERSON | ID: {track['track_id']} | "
                f"CONF: {track['confidence']:.2f}"
            )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, 2)
            text_size, baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                1,
            )
            text_top = max(y1 - text_size[1] - baseline - 4, 0)
            cv2.rectangle(
                annotated,
                (x1, text_top),
                (x1 + text_size[0] + 4, text_top + text_size[1] + baseline + 4),
                BOX_COLOR,
                thickness=-1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, text_top + text_size[1] + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def _compute_track_stats(
        self,
        observations: list[dict[str, Any]],
        fps: float,
    ) -> dict[str, Any]:
        """Compute unique ID counts and timestamp-based track durations."""
        if fps <= 0:
            fps = 24.0
        frame_duration = 1.0 / fps
        tracks: dict[int, dict[str, Any]] = defaultdict(
            lambda: {
                "first_frame": None,
                "last_frame": None,
                "first_timestamp": None,
                "last_timestamp": None,
                "observations": 0,
            }
        )

        for observation in observations:
            track_id = int(observation["track_id"])
            frame_number = int(observation["frame_number"])
            timestamp = float(observation["timestamp"])
            stats = tracks[track_id]
            stats["observations"] += 1
            if stats["first_frame"] is None or frame_number < stats["first_frame"]:
                stats["first_frame"] = frame_number
                stats["first_timestamp"] = timestamp
            if stats["last_frame"] is None or frame_number > stats["last_frame"]:
                stats["last_frame"] = frame_number
                stats["last_timestamp"] = timestamp

        durations_seconds: list[float] = []
        durations_frames: list[int] = []
        for stats in tracks.values():
            # Include the last observed frame and any missing frames between
            # the first and last timestamps so temporary losses still count.
            duration_seconds = (
                float(stats["last_timestamp"])
                - float(stats["first_timestamp"])
                + frame_duration
            )
            duration_frames = int(stats["last_frame"]) - int(stats["first_frame"]) + 1
            durations_seconds.append(duration_seconds)
            durations_frames.append(duration_frames)

        unique_ids = len(tracks)
        return {
            "unique_track_ids": unique_ids,
            "average_track_duration_seconds": (
                round(sum(durations_seconds) / unique_ids, 4) if unique_ids else 0.0
            ),
            "max_track_duration_seconds": (
                round(max(durations_seconds), 4) if durations_seconds else 0.0
            ),
            "average_track_duration_frames": (
                round(sum(durations_frames) / unique_ids, 3) if unique_ids else 0.0
            ),
            "max_track_duration_frames": max(durations_frames) if durations_frames else 0,
        }

    def _write_tracking_csv(
        self,
        tracking_csv: Path,
        observations: list[dict[str, Any]],
    ) -> None:
        """Write frame-level tracking observations to CSV."""
        tracking_csv.parent.mkdir(parents=True, exist_ok=True)
        with tracking_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRACKING_FIELDS)
            writer.writeheader()
            writer.writerows(observations)

    def _write_summary(self, summary: dict[str, Any]) -> None:
        """Write the tracking summary report to CSV."""
        summary_path = Path(
            summary.get("summary_csv")
            or (
                self.output_dir
                / f"{Path(summary['video_path']).stem}_tracking_summary.csv"
            )
        )
        summary["summary_csv"] = str(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        rows = [
            ("status", summary.get("status", "")),
            ("video_path", summary.get("video_path", "")),
            ("weights_path", str(self.weights_path)),
            ("device", self.device),
            ("tracker", self.tracker_config),
            ("conf_threshold", self.conf_threshold),
            ("iou_threshold", self.iou_threshold),
            ("max_frames", self.max_frames if self.max_frames is not None else "all"),
            ("frames_processed", summary.get("frames_processed", 0)),
            ("unreadable_frames", summary.get("unreadable_frames", 0)),
            ("tracking_errors", summary.get("tracking_errors", 0)),
            ("detections_without_id", summary.get("detections_without_id", 0)),
            ("total_observations", summary.get("total_observations", 0)),
            ("unique_track_ids", summary.get("unique_track_ids", 0)),
            (
                "average_track_duration_seconds",
                summary.get("average_track_duration_seconds", 0.0),
            ),
            (
                "max_track_duration_seconds",
                summary.get("max_track_duration_seconds", 0.0),
            ),
            (
                "average_track_duration_frames",
                summary.get("average_track_duration_frames", 0.0),
            ),
            ("max_track_duration_frames", summary.get("max_track_duration_frames", 0)),
            ("average_inference_time_ms", summary.get("average_inference_time_ms", 0.0)),
            ("processing_fps", summary.get("processing_fps", 0.0)),
            ("elapsed_seconds", summary.get("elapsed_seconds", 0.0)),
            ("source_fps", summary.get("source_fps", "")),
            ("source_width", summary.get("source_width", "")),
            ("source_height", summary.get("source_height", "")),
            ("output_width", summary.get("output_width", "")),
            ("output_height", summary.get("output_height", "")),
            ("annotated_video", summary.get("annotated_video", "")),
            ("tracking_csv", summary.get("tracking_csv", "")),
            (
                "id_note",
                "Unique track IDs are not equal to unique people; ByteTrack may assign a new ID after a lost track.",
            ),
            ("error", summary.get("error", "")),
        ]

        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(SUMMARY_FIELDS)
            writer.writerows(rows)

    def _empty_summary(self, video_path: Path) -> dict[str, Any]:
        """Create a default summary payload for one video."""
        stem = video_path.stem
        sample_tag = (
            f"sample{self.max_frames}" if self.max_frames is not None else "full"
        )
        return {
            "status": "running",
            "video_path": str(video_path),
            "frames_processed": 0,
            "unreadable_frames": 0,
            "tracking_errors": 0,
            "detections_without_id": 0,
            "total_observations": 0,
            "unique_track_ids": 0,
            "average_track_duration_seconds": 0.0,
            "max_track_duration_seconds": 0.0,
            "average_track_duration_frames": 0.0,
            "max_track_duration_frames": 0,
            "average_inference_time_ms": 0.0,
            "processing_fps": 0.0,
            "elapsed_seconds": 0.0,
            "source_fps": "",
            "source_width": "",
            "source_height": "",
            "output_width": "",
            "output_height": "",
            "annotated_video": str(
                self.output_dir / f"{stem}_{sample_tag}_tracking.mp4"
            ),
            "tracking_csv": str(self.output_dir / f"{stem}_tracking.csv"),
            "summary_csv": str(self.output_dir / f"{stem}_tracking_summary.csv"),
            "error": "",
        }

    def _reset_tracker_state(self) -> None:
        """Clear tracker state so ByteTrack is initialized once for the next video."""
        self._tracker_initialized = False
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    @staticmethod
    def _even_size(width: int, height: int) -> tuple[int, int]:
        """Return even output dimensions required by the MP4 codec."""
        even_width = width if width % 2 == 0 else width + 1
        even_height = height if height % 2 == 0 else height + 1
        return even_width, even_height

    @staticmethod
    def _pad_frame(
        frame: np.ndarray,
        output_width: int,
        output_height: int,
    ) -> np.ndarray:
        """Pad a frame on the bottom and right edges when needed."""
        height, width = frame.shape[:2]
        pad_bottom = output_height - height
        pad_right = output_width - width
        if pad_bottom == 0 and pad_right == 0:
            return frame
        if pad_bottom < 0 or pad_right < 0:
            raise ValueError("Frame is larger than the target output resolution.")
        return cv2.copyMakeBorder(
            frame,
            0,
            pad_bottom,
            0,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

    @staticmethod
    def _log_summary(summary: dict[str, Any]) -> None:
        """Log the completed tracking summary."""
        LOGGER.info("Tracking status: %s", summary.get("status"))
        LOGGER.info("Frames processed: %s", summary.get("frames_processed"))
        LOGGER.info("Total observations: %s", summary.get("total_observations"))
        LOGGER.info("Unique track IDs: %s", summary.get("unique_track_ids"))
        LOGGER.info(
            "Average track duration: %s s",
            summary.get("average_track_duration_seconds"),
        )
        LOGGER.info(
            "Maximum track duration: %s s",
            summary.get("max_track_duration_seconds"),
        )
        LOGGER.info(
            "Average inference time: %s ms",
            summary.get("average_inference_time_ms"),
        )
        LOGGER.info("Processing FPS: %s", summary.get("processing_fps"))
        LOGGER.info("Unreadable frames: %s", summary.get("unreadable_frames"))
        LOGGER.info("Tracking errors: %s", summary.get("tracking_errors"))
        if summary.get("error"):
            LOGGER.error("Tracking error: %s", summary["error"])


def _configure_logging() -> None:
    """Configure console logging for the tracking engine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the M3 benchmark run."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI YOLO11n + ByteTrack tracking engine",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        help="Clean reconstructed MP4 to process.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum frames to process. Use 0 to process the full video.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "tracking",
        help="Directory for tracking videos and CSV reports.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the default 100-frame tracking benchmark."""
    _configure_logging()
    args = _parse_args()
    max_frames = None if args.max_frames == 0 else args.max_frames

    engine = MultiObjectTrackingEngine(
        output_dir=args.output_dir,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device="cpu",
        max_frames=max_frames,
    )
    engine.process_video(args.video)


if __name__ == "__main__":
    main()
