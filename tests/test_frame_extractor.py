import shutil
import subprocess

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from preprocessing.frame_extractor import (
    FrameExtractionError,
    IMAGE_SIZE,
    extract_upload_frames
)
from visual_model import visual_inference


def _read_video_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    assert capture.isOpened()

    frames = []
    timestamps = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frames.append(frame)
            timestamps.append(
                capture.get(cv2.CAP_PROP_POS_MSEC)
            )
    finally:
        capture.release()

    return frames, timestamps


def _sampled_indices(frame_count):
    frames_to_extract = min(frame_count, 5)
    if frames_to_extract == 1:
        return [0]

    return [
        round(
            index * (frame_count - 1)
            / (frames_to_extract - 1)
        )
        for index in range(frames_to_extract)
    ]


def _assert_extracted_frames_match(paths, source_frames):
    expected_indices = _sampled_indices(len(source_frames))
    assert len(paths) == len(expected_indices)

    for path, frame_index in zip(paths, expected_indices):
        assert path.suffix.lower() == ".jpg"
        with Image.open(path) as image:
            assert image.format == "JPEG"
            assert image.size == IMAGE_SIZE

        saved_frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert saved_frame is not None
        assert saved_frame.shape == (
            IMAGE_SIZE[1],
            IMAGE_SIZE[0],
            3
        )

        expected_resized = cv2.resize(
            source_frames[frame_index],
            IMAGE_SIZE
        )
        encoded, expected_jpeg = cv2.imencode(
            ".jpg",
            expected_resized
        )
        assert encoded
        expected_frame = cv2.imdecode(
            expected_jpeg,
            cv2.IMREAD_COLOR
        )
        np.testing.assert_array_equal(saved_frame, expected_frame)


def _write_cfr_video(video_path):
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (32, 24)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer is unavailable.")

    try:
        for index in range(11):
            frame = np.full(
                (24, 32, 3),
                (index * 17, index * 13, index * 9),
                dtype=np.uint8
            )
            writer.write(frame)
    finally:
        writer.release()


def test_upload_extraction_selects_exact_cfr_ordinals_and_runs_inference(
    monkeypatch,
    tmp_path
):
    video_path = tmp_path / "constant_rate.avi"
    _write_cfr_video(video_path)
    source_frames, timestamps = _read_video_frames(video_path)

    assert len(source_frames) == 11
    assert _sampled_indices(len(source_frames)) == [0, 2, 5, 8, 10]
    timestamp_steps = np.diff(timestamps)
    assert np.allclose(timestamp_steps, timestamp_steps[0])

    frame_paths = extract_upload_frames(
        video_path,
        tmp_path / "cfr_frames"
    )
    _assert_extracted_frames_match(
        frame_paths,
        source_frames
    )

    class FixedLogitModel:
        def eval(self):
            return self

        def __call__(self, batch):
            return torch.zeros((len(batch), 2))

    monkeypatch.setattr(
        visual_inference,
        "get_visual_model",
        lambda: FixedLogitModel()
    )
    result = visual_inference.predict_visual(frame_paths)

    assert result["frames_analyzed"] == 5
    assert result["frame_fake_probabilities"] == pytest.approx(
        [0.5] * 5
    )


def _write_vfr_video(video_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to generate the VFR test video.")

    image_paths = []
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255)
    ]
    for index, color in enumerate(colors):
        image_path = video_path.parent / f"vfr_source_{index}.png"
        Image.new("RGB", (64, 48), color).save(image_path)
        image_paths.append(image_path)

    durations = [0.08, 0.12, 0.48, 0.08, 0.8, 0.2]
    concat_path = video_path.parent / "vfr_concat.txt"
    with concat_path.open("w", encoding="utf-8") as manifest:
        for image_path, duration in zip(image_paths, durations):
            escaped_path = str(image_path).replace("\\", "/")
            escaped_path = escaped_path.replace("'", r"'\''")
            manifest.write(f"file '{escaped_path}'\n")
            manifest.write(f"duration {duration}\n")

        escaped_path = str(image_paths[-1]).replace("\\", "/")
        escaped_path = escaped_path.replace("'", r"'\''")
        manifest.write(f"file '{escaped_path}'\n")

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            str(video_path)
        ],
        check=True,
        capture_output=True,
        text=True
    )


def test_upload_extraction_selects_exact_ordinals_from_irregular_timestamps(
    tmp_path
):
    video_path = tmp_path / "variable_rate.mkv"
    _write_vfr_video(video_path)
    source_frames, timestamps = _read_video_frames(video_path)

    assert len(source_frames) >= 5
    timestamp_steps = np.diff(timestamps)
    assert len(set(np.round(timestamp_steps, 3))) > 1

    expected_indices = _sampled_indices(len(source_frames))
    assert expected_indices[0] == 0
    assert expected_indices[-1] == len(source_frames) - 1

    frame_paths = extract_upload_frames(
        video_path,
        tmp_path / "vfr_frames"
    )
    _assert_extracted_frames_match(
        frame_paths,
        source_frames
    )


def test_upload_extraction_reports_short_second_decode(monkeypatch, tmp_path):
    video_path = tmp_path / "changing_decode.mp4"
    video_path.touch()

    class FakeCapture:
        def __init__(self, frame_count):
            self.frame_count = frame_count
            self.frame_index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.frame_index >= self.frame_count:
                return False, None

            frame = np.full(
                (2, 2, 3),
                self.frame_index,
                dtype=np.uint8
            )
            self.frame_index += 1
            return True, frame

        def release(self):
            pass

    captures = iter([FakeCapture(10), FakeCapture(9)])

    def create_capture(path):
        assert path == str(video_path)
        return next(captures)

    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        create_capture
    )

    with pytest.raises(
        FrameExtractionError,
        match="Video decoding changed between passes"
    ):
        extract_upload_frames(video_path, tmp_path / "changing_frames")


def test_upload_extraction_reports_jpeg_write_failure(monkeypatch, tmp_path):
    video_path = tmp_path / "write_failure.mp4"
    video_path.touch()

    class FakeCapture:
        def __init__(self):
            self.frame_index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.frame_index == 2:
                return False, None

            frame = np.full(
                (2, 2, 3),
                self.frame_index,
                dtype=np.uint8
            )
            self.frame_index += 1
            return True, frame

        def release(self):
            pass

    def create_capture(path):
        assert path == str(video_path)
        return FakeCapture()

    def fail_jpeg_write(path, frame):
        assert path.endswith(".jpg")
        assert frame.shape == (224, 224, 3)
        return False

    monkeypatch.setattr(cv2, "VideoCapture", create_capture)
    monkeypatch.setattr(cv2, "imwrite", fail_jpeg_write)

    with pytest.raises(
        FrameExtractionError,
        match="Could not save extracted frame"
    ):
        extract_upload_frames(video_path, tmp_path / "write_failure_frames")
