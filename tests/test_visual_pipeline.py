import math

import numpy as np
import pytest
import torch
from PIL import Image

from multimodal_fusion.fusion_engine import TruthLensFusionEngine
from preprocessing import frame_extractor
from visual_model import model_utils, visual_inference


def test_visual_transform_converts_rgb_and_normalizes_imagenet():
    image = Image.new("RGB", (224, 224), (255, 0, 0))

    tensor = visual_inference.IMAGE_TRANSFORM(image)

    expected = torch.tensor([
        (1 - 0.485) / 0.229,
        (0 - 0.456) / 0.224,
        (0 - 0.406) / 0.225
    ])

    assert tensor.shape == (3, 224, 224)
    torch.testing.assert_close(tensor[:, 0, 0], expected)


def test_visual_prediction_maps_classes_and_averages_frame_probabilities(
    monkeypatch,
    tmp_path
):
    class FixedLogitModel:
        def eval(self):
            return self

        def __call__(self, batch):
            return torch.tensor([
                [0.0, math.log(4)],
                [0.0, math.log(1.5)]
            ])

    frames = []
    for index in range(2):
        frame_path = tmp_path / f"frame_{index}.jpg"
        Image.new("RGB", (224, 224), (10, 20, 30)).save(frame_path)
        frames.append(frame_path)

    monkeypatch.setattr(
        visual_inference,
        "get_visual_model",
        lambda: FixedLogitModel()
    )

    result = visual_inference.predict_visual(frames)

    assert result["prediction"] == 1
    assert result["label"] == "Fake"
    assert result["real_probability"] == pytest.approx(0.3)
    assert result["fake_probability"] == pytest.approx(0.7)
    assert result["confidence"] == pytest.approx(0.7)
    assert result["frames_analyzed"] == 2
    assert result["frame_fake_probabilities"] == pytest.approx([0.8, 0.6])
    assert result["checkpoint_name"] == visual_inference.MODEL_PATH.name
    assert result["checkpoint_version"] == "v3_b"


def test_load_model_rejects_incorrect_class_mapping(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    checkpoint_path.touch()
    monkeypatch.setattr(
        model_utils.torch,
        "load",
        lambda *args, **kwargs: {
            "model_state_dict": {},
            "num_classes": 2,
            "architecture": "ResNet18",
            "class_names": ["Fake", "Real"]
        }
    )

    with pytest.raises(ValueError, match="class mapping"):
        model_utils.load_model(checkpoint_path)


def test_loads_configured_v3_b_checkpoint():
    model = model_utils.load_model(
        visual_inference.MODEL_PATH,
        device="cpu"
    )

    assert visual_inference.MODEL_PATH.name == (
        "pretrained_visual_model_stratified_v3_b.pth"
    )
    assert model.training is False
    assert model.model.fc.out_features == 2


def test_upload_frame_sampling_matches_five_training_frames(
    monkeypatch,
    tmp_path
):
    video_path = tmp_path / "clip.mp4"
    video_path.touch()

    class FakeCapture:
        def __init__(self):
            self.frame_index = 0
            self.read_count = 0

        def isOpened(self):
            return True

        def read(self):
            self.read_count += 1
            if self.frame_index == 10:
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

    captures = []

    def create_capture(path):
        assert path == str(video_path)
        capture = FakeCapture()
        captures.append(capture)
        return capture

    saved_ordinals = []

    def resize_frame(frame, size):
        assert size == frame_extractor.IMAGE_SIZE
        return frame

    def write_frame(path, frame):
        assert path.endswith(".jpg")
        saved_ordinals.append(int(frame[0, 0, 0]))
        return True

    monkeypatch.setattr(
        frame_extractor.cv2,
        "VideoCapture",
        create_capture
    )
    monkeypatch.setattr(
        frame_extractor.cv2,
        "resize",
        resize_frame
    )
    monkeypatch.setattr(
        frame_extractor.cv2,
        "imwrite",
        write_frame
    )

    extracted = frame_extractor.extract_upload_frames(
        video_path,
        tmp_path / "frames"
    )

    assert len(extracted) == 5
    assert saved_ordinals == [0, 2, 4, 7, 9]
    assert len(captures) == 2
    assert [capture.read_count for capture in captures] == [11, 11]


def test_fusion_excludes_unavailable_audio_and_identifies_visual_only_basis():
    result = TruthLensFusionEngine().fuse_predictions(
        {"prediction": 1, "confidence": 0.72},
        None,
        None
    )

    assert result["fake_score"] == pytest.approx(0.72)
    assert result["modalities_used"] == ["visual"]
    assert result["skipped_modalities"] == ["audio", "text"]
    assert result["assessment_basis"] == (
        "Single-modality assessment based on visual."
    )
    assert result["effective_weights"] == {"visual": 1.0}
    assert result["decision_threshold"] == 0.5


def test_fusion_reports_normalized_weights_without_changing_score():
    result = TruthLensFusionEngine().fuse_predictions(
        {"prediction": 1, "confidence": 0.7},
        {"prediction": 0, "confidence": 0.6},
        None
    )

    assert result["fake_score"] == pytest.approx(0.56)
    assert result["effective_weights"]["visual"] == pytest.approx(0.4 / 0.75)
    assert result["effective_weights"]["audio"] == pytest.approx(0.35 / 0.75)
