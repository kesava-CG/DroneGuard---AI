from pathlib import Path
import csv
import gc
import sys

import cv2


class VideoDatasetInspector:

    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

    def inspect(self):

        sequences = [
            folder for folder in self.dataset_path.iterdir()
            if folder.is_dir()
        ]

        print("\n========== DRONEGUARD AI ==========")
        print("       VISDRONE DATASET INSPECTOR")
        print("==================================")

        print(f"\nTotal sequences: {len(sequences)}")

        for sequence in sorted(sequences):

            frames = sorted(
                [
                    file for file in sequence.iterdir()
                    if file.suffix.lower() in
                    {".jpg", ".jpeg", ".png"}
                ],
                key=lambda file: file.name
            )

            print(f"\nSequence: {sequence.name}")
            print(f"Total frames: {len(frames)}")

            if not frames:
                print("WARNING: No image frames found.")
                continue

            first_frame = cv2.imread(str(frames[0]))

            if first_frame is None:
                print("ERROR: First frame is corrupted.")
                continue

            height, width = first_frame.shape[:2]

            print(f"Resolution: {width} x {height}")
            print(f"Image format: {frames[0].suffix}")

            corrupted = []

            for frame_path in frames:
                image = cv2.imread(str(frame_path))

                if image is None:
                    corrupted.append(frame_path.name)

            print(f"Corrupted frames: {len(corrupted)}")

            if corrupted:
                print(f"Corrupted files: {corrupted[:5]}")

        print("\n========== INSPECTION COMPLETE ==========")


class VideoReconstructor:

    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
    MANIFEST_NAME = "reconstruction_manifest.csv"
    MANIFEST_FIELDS = [
        "sequence",
        "status",
        "frames_found",
        "frames_written",
        "missing_frames",
        "missing_frame_ids",
        "corrupted_frames",
        "corrupted_files",
        "native_width",
        "native_height",
        "output_width",
        "output_height",
        "padded",
        "fps",
        "codec",
        "output_path",
        "verified",
        "verified_frames",
        "verified_width",
        "verified_height",
        "verified_fps",
        "error",
    ]

    def __init__(
        self,
        sequences_dir,
        output_dir,
        fps=24.0,
        codec="mp4v",
    ):
        self.sequences_dir = Path(sequences_dir)
        self.output_dir = Path(output_dir)
        self.fps = float(fps)
        self.codec = codec

        if not self.sequences_dir.exists():
            raise FileNotFoundError(
                f"Sequences directory not found: {self.sequences_dir}"
            )

        if self.fps <= 0:
            raise ValueError("FPS must be greater than 0.")

        if len(self.codec) != 4:
            raise ValueError("Codec must be a 4-character FOURCC code.")

    def list_sequences(self):
        return sorted(
            folder for folder in self.sequences_dir.iterdir()
            if folder.is_dir()
        )

    def collect_frames(self, sequence_dir):
        sequence_dir = Path(sequence_dir)
        frames = [
            file for file in sequence_dir.iterdir()
            if file.is_file() and file.suffix.lower() in self.IMAGE_SUFFIXES
        ]
        return sorted(frames, key=self._frame_sort_key)

    def reconstruct_sequence(self, sequence_dir):
        sequence_dir = Path(sequence_dir)
        result = self._empty_result(sequence_dir.name)

        try:
            frames = self.collect_frames(sequence_dir)
            result["frames_found"] = len(frames)

            if not frames:
                result["status"] = "failed"
                result["error"] = "No image frames found."
                return result

            missing_ids = self._missing_frame_ids(frames)
            result["missing_frames"] = len(missing_ids)
            result["missing_frame_ids"] = self._format_ids(missing_ids)

            if missing_ids:
                print(
                    f"WARNING: {sequence_dir.name} is missing "
                    f"{len(missing_ids)} frame(s): {result['missing_frame_ids']}"
                )

            first_valid = None
            native_width = None
            native_height = None

            for frame_path in frames:
                image = cv2.imread(str(frame_path))
                if image is None:
                    continue
                first_valid = image
                native_height, native_width = image.shape[:2]
                break

            if first_valid is None:
                result["status"] = "failed"
                result["corrupted_frames"] = len(frames)
                result["corrupted_files"] = self._format_names(
                    [frame.name for frame in frames]
                )
                result["error"] = "All frames are corrupted or unreadable."
                return result

            output_width, output_height = self._even_size(
                native_width,
                native_height,
            )
            padded = (
                output_width != native_width or output_height != native_height
            )

            result["native_width"] = native_width
            result["native_height"] = native_height
            result["output_width"] = output_width
            result["output_height"] = output_height
            result["padded"] = padded

            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.output_dir / f"{sequence_dir.name}.mp4"
            result["output_path"] = str(output_path)

            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*self.codec),
                self.fps,
                (output_width, output_height),
            )

            if not writer.isOpened():
                result["status"] = "failed"
                result["error"] = (
                    f"Failed to open VideoWriter for {output_path.name} "
                    f"with codec {self.codec}."
                )
                return result

            corrupted_files = []
            frames_written = 0

            try:
                for frame_path in frames:
                    image = cv2.imread(str(frame_path))

                    if image is None:
                        corrupted_files.append(frame_path.name)
                        continue

                    height, width = image.shape[:2]
                    if width != native_width or height != native_height:
                        corrupted_files.append(frame_path.name)
                        print(
                            f"WARNING: {frame_path.name} has unexpected "
                            f"resolution {width} x {height}; skipped."
                        )
                        continue

                    writer.write(
                        self._pad_frame(image, output_width, output_height)
                    )
                    frames_written += 1
            finally:
                writer.release()

            result["frames_written"] = frames_written
            result["corrupted_frames"] = len(corrupted_files)
            result["corrupted_files"] = self._format_names(corrupted_files)

            if corrupted_files:
                print(
                    f"WARNING: {sequence_dir.name} has "
                    f"{len(corrupted_files)} corrupted/invalid frame(s)."
                )

            if frames_written == 0:
                result["status"] = "failed"
                result["error"] = "No frames were written to the output video."
                return result

            gc.collect()

            verification = self.verify_video(
                output_path,
                expected_frames=frames_written,
                expected_size=(output_width, output_height),
            )

            result["verified"] = verification["verified"]
            result["verified_frames"] = verification["verified_frames"]
            result["verified_width"] = verification["verified_width"]
            result["verified_height"] = verification["verified_height"]
            result["verified_fps"] = verification["verified_fps"]

            if not verification["verified"]:
                result["status"] = "failed"
                result["error"] = verification["error"]
                return result

            if missing_ids or corrupted_files:
                result["status"] = "completed_with_warnings"
            else:
                result["status"] = "success"

            return result
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = str(exc)
            return result
        finally:
            gc.collect()

    def reconstruct_all(self):
        sequences = self.list_sequences()
        results = []

        print("\n========== DRONEGUARD AI ==========")
        print("     VIDEO RECONSTRUCTION ENGINE")
        print("==================================")
        print(f"\nSequences directory: {self.sequences_dir}")
        print(f"Output directory:    {self.output_dir}")
        print(f"FPS:                 {self.fps}")
        print(f"Codec:               {self.codec}")
        print(f"Total sequences:     {len(sequences)}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        for sequence in sequences:
            print(f"\nReconstructing: {sequence.name}")
            try:
                result = self.reconstruct_sequence(sequence)
            except Exception as exc:
                result = self._empty_result(sequence.name)
                result["status"] = "failed"
                result["error"] = str(exc)
                print(f"ERROR: {sequence.name} failed: {exc}")

            results.append(result)
            self._print_sequence_result(result)

        manifest_path = self.write_manifest(results)
        self._print_summary(results, manifest_path)
        return results

    def verify_video(self, video_path, expected_frames, expected_size):
        last_result = None

        for attempt in range(1, 3):
            try:
                last_result = self._verify_video_once(
                    video_path,
                    expected_frames,
                    expected_size,
                )
                if last_result["verified"]:
                    return last_result
            except Exception as exc:
                last_result = {
                    "verified": False,
                    "verified_frames": 0,
                    "verified_width": None,
                    "verified_height": None,
                    "verified_fps": None,
                    "error": (
                        f"OpenCV verification attempt {attempt} failed: {exc}"
                    ),
                }

            gc.collect()

        return last_result

    def _verify_video_once(self, video_path, expected_frames, expected_size):
        video_path = Path(video_path)
        expected_width, expected_height = expected_size
        verification = {
            "verified": False,
            "verified_frames": 0,
            "verified_width": None,
            "verified_height": None,
            "verified_fps": None,
            "error": "",
        }

        if not video_path.exists() or video_path.stat().st_size == 0:
            verification["error"] = "Output video is missing or empty."
            return verification

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            verification["error"] = "OpenCV could not open the generated video."
            return verification

        try:
            reported_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            reported_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            reported_fps = float(capture.get(cv2.CAP_PROP_FPS))

            decoded_frames = 0
            first_frame_ok = False
            last_frame_ok = False

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                decoded_frames += 1
                last_frame_ok = frame is not None and frame.size > 0

                if decoded_frames == 1:
                    first_frame_ok = last_frame_ok
                    if last_frame_ok:
                        frame_height, frame_width = frame.shape[:2]
                        reported_width = frame_width
                        reported_height = frame_height

                frame = None

            verification["verified_frames"] = decoded_frames
            verification["verified_width"] = reported_width
            verification["verified_height"] = reported_height
            verification["verified_fps"] = round(reported_fps, 3)

            errors = []

            if not first_frame_ok or not last_frame_ok:
                errors.append("Generated video contains unreadable frames.")

            if decoded_frames != expected_frames:
                errors.append(
                    f"Frame count mismatch: expected {expected_frames}, "
                    f"decoded {decoded_frames}."
                )

            if (
                reported_width != expected_width
                or reported_height != expected_height
            ):
                errors.append(
                    f"Resolution mismatch: expected "
                    f"{expected_width} x {expected_height}, "
                    f"got {reported_width} x {reported_height}."
                )

            if abs(reported_fps - self.fps) > 0.1:
                errors.append(
                    f"FPS mismatch: expected {self.fps}, got {reported_fps}."
                )

            if errors:
                verification["error"] = " ".join(errors)
                return verification

            verification["verified"] = True
            return verification
        finally:
            capture.release()

    def write_manifest(self, results):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.output_dir / self.MANIFEST_NAME

        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.MANIFEST_FIELDS)
            writer.writeheader()
            for result in results:
                writer.writerow(
                    {field: result.get(field, "") for field in self.MANIFEST_FIELDS}
                )

        return manifest_path

    def _empty_result(self, sequence_name):
        return {
            "sequence": sequence_name,
            "status": "failed",
            "frames_found": 0,
            "frames_written": 0,
            "missing_frames": 0,
            "missing_frame_ids": "",
            "corrupted_frames": 0,
            "corrupted_files": "",
            "native_width": "",
            "native_height": "",
            "output_width": "",
            "output_height": "",
            "padded": False,
            "fps": self.fps,
            "codec": self.codec,
            "output_path": "",
            "verified": False,
            "verified_frames": 0,
            "verified_width": "",
            "verified_height": "",
            "verified_fps": "",
            "error": "",
        }

    @staticmethod
    def _frame_sort_key(frame_path):
        stem = frame_path.stem
        if stem.isdigit():
            return (0, int(stem), frame_path.name)
        return (1, 0, frame_path.name)

    @staticmethod
    def _missing_frame_ids(frames):
        numeric_ids = [
            int(frame.stem) for frame in frames if frame.stem.isdigit()
        ]

        if not numeric_ids:
            return []

        expected = set(range(min(numeric_ids), max(numeric_ids) + 1))
        return sorted(expected - set(numeric_ids))

    @staticmethod
    def _even_size(width, height):
        even_width = width if width % 2 == 0 else width + 1
        even_height = height if height % 2 == 0 else height + 1
        return even_width, even_height

    @staticmethod
    def _pad_frame(frame, output_width, output_height):
        height, width = frame.shape[:2]
        pad_bottom = output_height - height
        pad_right = output_width - width

        if pad_bottom == 0 and pad_right == 0:
            return frame

        if pad_bottom < 0 or pad_right < 0:
            raise ValueError(
                "Frame is larger than the target output resolution."
            )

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
    def _format_ids(values, limit=20):
        if not values:
            return ""
        preview = [str(value) for value in values[:limit]]
        suffix = "" if len(values) <= limit else f" ... (+{len(values) - limit} more)"
        return ",".join(preview) + suffix

    @staticmethod
    def _format_names(values, limit=20):
        return VideoReconstructor._format_ids(values, limit=limit)

    @staticmethod
    def _print_sequence_result(result):
        print(f"Status: {result['status']}")
        print(
            f"Frames found/written: "
            f"{result['frames_found']}/{result['frames_written']}"
        )
        print(
            f"Missing frames: {result['missing_frames']} | "
            f"Corrupted frames: {result['corrupted_frames']}"
        )

        if result["native_width"] != "":
            print(
                f"Native resolution: "
                f"{result['native_width']} x {result['native_height']}"
            )
            print(
                f"Output resolution: "
                f"{result['output_width']} x {result['output_height']}"
            )

        if result["output_path"]:
            print(f"Output: {result['output_path']}")

        print(f"Verified: {result['verified']}")

        if result["error"]:
            print(f"Error: {result['error']}")

    @staticmethod
    def _print_summary(results, manifest_path):
        success = sum(1 for result in results if result["status"] == "success")
        warnings = sum(
            1 for result in results
            if result["status"] == "completed_with_warnings"
        )
        failed = sum(1 for result in results if result["status"] == "failed")

        print("\n========== RECONSTRUCTION COMPLETE ==========")
        print(f"Successful: {success}")
        print(f"Completed with warnings: {warnings}")
        print(f"Failed: {failed}")
        print(f"Manifest: {manifest_path}")


def _project_paths():
    project_root = Path(__file__).resolve().parents[2]
    sequences_dir = (
        project_root
        / "data"
        / "videos"
        / "VisDrone2019-VID-val"
        / "sequences"
    )
    output_dir = project_root / "outputs" / "videos"
    return sequences_dir, output_dir


if __name__ == "__main__":

    sequences_dir, output_dir = _project_paths()

    if "--inspect" in sys.argv:
        inspector = VideoDatasetInspector(sequences_dir)
        inspector.inspect()
    else:
        reconstructor = VideoReconstructor(
            sequences_dir=sequences_dir,
            output_dir=output_dir,
            fps=24.0,
            codec="mp4v",
        )
        reconstructor.reconstruct_all()