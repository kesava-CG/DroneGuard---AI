"""YOLO11n object detection engine for reconstructed drone videos."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


LOGGER = logging.getLogger("droneguard.detection")

TARGET_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 220, 255),
    1: (255, 180, 0),
    2: (0, 200, 0),
    3: (255, 0, 180),
    5: (0, 128, 255),
    7: (180, 0, 255),
}

DETECTION_FIELDS = [
    "frame_number",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]

SUMMARY_FIELDS = ["metric", "value"]


class YOLODetectionEngine:
    """Run YOLO11n detection on reconstructed drone videos using CPU inference."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        max_frames: int | None = 100,
    ) -> None:
        """Initialize the detector and load pretrained YOLO11n weights.

        Args:
            weights_path: Optional path to YOLO11n weights. Missing files are
                downloaded automatically by Ultralytics.
            output_dir: Directory for annotated videos and CSV reports.
            conf_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            device: Inference device. CPU is required for this environment.
            max_frames: Optional frame limit. ``None`` processes the full video.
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
            output_dir or (self.project_root / "outputs" / "detections")
        )
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.max_frames = max_frames
        self.class_ids = list(TARGET_CLASSES.keys())

        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info("Loading YOLO11n weights from %s", self.weights_path)
        self.model = YOLO(str(self.weights_path))
        LOGGER.info("YOLO11n loaded on device '%s'", self.device)

    def process_video(self, video_path: str | Path) -> dict[str, Any]:
        """Detect target objects in a reconstructed MP4 and write M2 outputs.

        Args:
            video_path: Path to a reconstructed source video.

        Returns:
            Summary dictionary with processing metrics and output paths.
        """
        video_path = Path(video_path)
        summary = self._empty_summary(video_path)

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
        detections: list[dict[str, Any]] = []
        inference_times: list[float] = []
        class_counts: Counter[str] = Counter()
        frames_processed = 0
        unreadable_frames = 0
        inference_errors = 0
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
            annotated_path = self.output_dir / f"{stem}_{sample_tag}.mp4"
            detections_path = self.output_dir / f"{stem}_detections.csv"
            summary_path = self.output_dir / f"{stem}_summary.csv"

            summary["source_fps"] = round(source_fps, 3)
            summary["source_width"] = width
            summary["source_height"] = height
            summary["annotated_video"] = str(annotated_path)
            summary["detections_csv"] = str(detections_path)
            summary["summary_csv"] = str(summary_path)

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
                "Processing %s (max_frames=%s, conf=%.2f, iou=%.2f)",
                video_path.name,
                self.max_frames,
                self.conf_threshold,
                self.iou_threshold,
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
                annotated = self._pad_frame(frame, output_width, output_height)

                try:
                    frame_detections, inference_seconds = self._detect_frame(
                        annotated,
                        frame_number,
                    )
                except Exception as exc:
                    inference_errors += 1
                    LOGGER.exception(
                        "Inference failed on frame %s of %s: %s",
                        frame_number,
                        video_path.name,
                        exc,
                    )
                    writer.write(annotated)
                    frames_processed += 1
                    continue

                inference_times.append(inference_seconds)
                detections.extend(frame_detections)
                for detection in frame_detections:
                    class_counts[detection["class_name"]] += 1

                writer.write(self._draw_detections(annotated, frame_detections))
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
            LOGGER.exception("Detection failed for %s: %s", video_path.name, exc)
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        elapsed = time.perf_counter() - started
        summary["frames_processed"] = frames_processed
        summary["unreadable_frames"] = unreadable_frames
        summary["inference_errors"] = inference_errors
        summary["total_detections"] = len(detections)
        summary["elapsed_seconds"] = round(elapsed, 3)
        summary["average_inference_time_ms"] = (
            round((sum(inference_times) / len(inference_times)) * 1000.0, 3)
            if inference_times
            else 0.0
        )
        summary["processing_fps"] = (
            round(frames_processed / elapsed, 3) if elapsed > 0 else 0.0
        )
        summary["class_counts"] = {
            class_name: int(class_counts.get(class_name, 0))
            for class_name in TARGET_CLASSES.values()
        }

        if summary["status"] != "failed":
            if frames_processed == 0:
                summary["status"] = "failed"
                summary["error"] = "No frames were processed from the source video."
            elif inference_errors or unreadable_frames:
                summary["status"] = "completed_with_warnings"
            else:
                summary["status"] = "success"
        elif not summary.get("error"):
            summary["error"] = "Detection ended without a successful status."

        self._write_detections(Path(summary["detections_csv"]), detections)
        self._write_summary(summary)
        self._log_summary(summary)
        return summary

    def _detect_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run YOLO11n on a single frame and return filtered detections."""
        started = time.perf_counter()
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )
        inference_seconds = time.perf_counter() - started

        detections: list[dict[str, Any]] = []
        if not results:
            return detections, inference_seconds

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections, inference_seconds

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        for box, confidence, class_id in zip(xyxy, confidences, class_ids):
            if class_id not in TARGET_CLASSES:
                continue
            x1, y1, x2, y2 = [float(value) for value in box]
            detections.append(
                {
                    "frame_number": frame_number,
                    "class_id": int(class_id),
                    "class_name": TARGET_CLASSES[class_id],
                    "confidence": round(float(confidence), 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                }
            )

        return detections, inference_seconds

    def _draw_detections(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> np.ndarray:
        """Draw bounding boxes, class labels, and confidence scores."""
        annotated = frame.copy()
        for detection in detections:
            class_id = int(detection["class_id"])
            color = CLASS_COLORS.get(class_id, (255, 255, 255))
            x1 = int(round(detection["x1"]))
            y1 = int(round(detection["y1"]))
            x2 = int(round(detection["x2"]))
            y2 = int(round(detection["y2"]))
            label = f"{detection['class_name']} {detection['confidence']:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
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
                color,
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

    def _write_detections(
        self,
        detections_path: Path,
        detections: list[dict[str, Any]],
    ) -> None:
        """Write frame-level detections to CSV."""
        detections_path.parent.mkdir(parents=True, exist_ok=True)
        with detections_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=DETECTION_FIELDS)
            writer.writeheader()
            writer.writerows(detections)

    def _write_summary(self, summary: dict[str, Any]) -> None:
        """Write the detection summary report to CSV."""
        summary_path = Path(
            summary.get("summary_csv")
            or (self.output_dir / f"{Path(summary['video_path']).stem}_summary.csv")
        )
        summary["summary_csv"] = str(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        rows = [
            ("status", summary.get("status", "")),
            ("video_path", summary.get("video_path", "")),
            ("weights_path", str(self.weights_path)),
            ("device", self.device),
            ("conf_threshold", self.conf_threshold),
            ("iou_threshold", self.iou_threshold),
            ("max_frames", self.max_frames if self.max_frames is not None else "all"),
            ("frames_processed", summary.get("frames_processed", 0)),
            ("unreadable_frames", summary.get("unreadable_frames", 0)),
            ("inference_errors", summary.get("inference_errors", 0)),
            ("total_detections", summary.get("total_detections", 0)),
            ("average_inference_time_ms", summary.get("average_inference_time_ms", 0.0)),
            ("processing_fps", summary.get("processing_fps", 0.0)),
            ("elapsed_seconds", summary.get("elapsed_seconds", 0.0)),
            ("source_fps", summary.get("source_fps", "")),
            ("source_width", summary.get("source_width", "")),
            ("source_height", summary.get("source_height", "")),
            ("annotated_video", summary.get("annotated_video", "")),
            ("detections_csv", summary.get("detections_csv", "")),
            ("error", summary.get("error", "")),
        ]

        class_counts = summary.get("class_counts") or {}
        for class_name in TARGET_CLASSES.values():
            rows.append((f"count_{class_name}", class_counts.get(class_name, 0)))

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
            "inference_errors": 0,
            "total_detections": 0,
            "average_inference_time_ms": 0.0,
            "processing_fps": 0.0,
            "elapsed_seconds": 0.0,
            "source_fps": "",
            "source_width": "",
            "source_height": "",
            "annotated_video": str(self.output_dir / f"{stem}_{sample_tag}.mp4"),
            "detections_csv": str(self.output_dir / f"{stem}_detections.csv"),
            "summary_csv": str(self.output_dir / f"{stem}_summary.csv"),
            "class_counts": {name: 0 for name in TARGET_CLASSES.values()},
            "error": "",
        }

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
        """Log the completed detection summary."""
        LOGGER.info("Detection status: %s", summary.get("status"))
        LOGGER.info("Frames processed: %s", summary.get("frames_processed"))
        LOGGER.info("Total detections: %s", summary.get("total_detections"))
        LOGGER.info(
            "Average inference time: %s ms",
            summary.get("average_inference_time_ms"),
        )
        LOGGER.info("Processing FPS: %s", summary.get("processing_fps"))
        LOGGER.info("Class counts: %s", summary.get("class_counts"))
        if summary.get("error"):
            LOGGER.error("Detection error: %s", summary["error"])


def _configure_logging() -> None:
    """Configure console logging for the detection engine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the M2 benchmark run."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="DroneGuard AI YOLO11n detection engine",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root / "outputs" / "videos" / "uav0000086_00000_v.mp4",
        help="Reconstructed MP4 to process.",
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
        default=project_root / "outputs" / "detections",
        help="Directory for annotated videos and CSV reports.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the default 100-frame detection benchmark."""
    _configure_logging()
    args = _parse_args()
    max_frames = None if args.max_frames == 0 else args.max_frames

    engine = YOLODetectionEngine(
        output_dir=args.output_dir,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device="cpu",
        max_frames=max_frames,
    )
    engine.process_video(args.video)


if __name__ == "__main__":
    main()
