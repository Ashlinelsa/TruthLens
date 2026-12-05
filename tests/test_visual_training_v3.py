import csv

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from visual_model import v3_training


def test_split_loader_uses_train_and_validation_only(tmp_path):
    split_path = tmp_path / "split.csv"
    rows = [
        {
            "video_id": "train_real",
            "label": "0",
            "split": "train",
            "frame_folder": str(tmp_path / "train_real")
        },
        {
            "video_id": "validation_fake",
            "label": "1",
            "split": "val",
            "frame_folder": str(tmp_path / "validation_fake")
        },
        {
            "video_id": "test_with_invalid_label",
            "label": "not-read",
            "split": "test",
            "frame_folder": str(tmp_path / "must_not_be_loaded")
        }
    ]

    with split_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["video_id", "label", "split", "frame_folder"]
        )
        writer.writeheader()
        writer.writerows(rows)

    groups = v3_training.load_video_groups(split_path)

    assert [row["video_id"] for row in groups["train"]] == ["train_real"]
    assert [row["video_id"] for row in groups["validation"]] == [
        "validation_fake"
    ]
    assert "test" not in groups


def test_split_loader_rejects_train_validation_video_overlap(tmp_path):
    split_path = tmp_path / "split.csv"
    rows = [
        {
            "video_id": "same_video",
            "label": "0",
            "split": "train",
            "frame_folder": str(tmp_path / "train_frames")
        },
        {
            "video_id": "same_video",
            "label": "0",
            "split": "validation",
            "frame_folder": str(tmp_path / "validation_frames")
        }
    ]

    with split_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["video_id", "label", "split", "frame_folder"]
        )
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(RuntimeError, match="overlap"):
        v3_training.load_video_groups(split_path)


def test_training_augmentation_is_separate_from_deterministic_evaluation():
    training_transform, evaluation_transform = v3_training.build_transforms()
    training_types = [
        type(transform)
        for transform in training_transform.transforms
    ]
    evaluation_types = [
        type(transform)
        for transform in evaluation_transform.transforms
    ]

    assert transforms.RandomHorizontalFlip in training_types
    assert transforms.ColorJitter in training_types
    assert transforms.RandomHorizontalFlip not in evaluation_types
    assert transforms.ColorJitter not in evaluation_types

    image = Image.new("RGB", (240, 180), (120, 80, 40))
    first = evaluation_transform(image)
    second = evaluation_transform(image)
    torch.testing.assert_close(first, second)


def test_video_aggregation_averages_exactly_five_frame_probabilities():
    records = [
        ("video_b", 1, 0.4),
        ("video_a", 0, 0.1),
        ("video_b", 1, 0.6),
        ("video_a", 0, 0.2),
        ("video_b", 1, 0.8),
        ("video_a", 0, 0.3),
        ("video_b", 1, 0.5),
        ("video_a", 0, 0.4),
        ("video_b", 1, 0.7),
        ("video_a", 0, 0.5)
    ]

    videos = v3_training.aggregate_video_predictions(records)

    assert [video["video_id"] for video in videos] == ["video_a", "video_b"]
    assert videos[0]["fake_probability"] == pytest.approx(0.3)
    assert videos[0]["prediction"] == 0
    assert videos[1]["fake_probability"] == pytest.approx(0.6)
    assert videos[1]["prediction"] == 1


def test_video_aggregation_rejects_incomplete_video():
    with pytest.raises(ValueError, match="exactly 5"):
        v3_training.aggregate_video_predictions([
            ("video_a", 0, 0.1),
            ("video_a", 0, 0.2)
        ])


def test_validation_metrics_reports_real_false_positives():
    metrics = v3_training.calculate_video_metrics([
        {"label": 0, "fake_probability": 0.2, "prediction": 0},
        {"label": 0, "fake_probability": 0.8, "prediction": 1},
        {"label": 1, "fake_probability": 0.7, "prediction": 1},
        {"label": 1, "fake_probability": 0.4, "prediction": 0}
    ])

    assert metrics["confusion_matrix_real_fake"] == [[1, 1], [1, 1]]
    assert metrics["false_positives_on_real"] == 1
    assert metrics["real_video_count"] == 2
    assert metrics["false_positive_rate_on_real"] == pytest.approx(0.5)


def test_v3_arms_have_expected_freezing_and_optimizer_learning_rates(
    monkeypatch
):
    class TinyClassifier(nn.Module):
        def __init__(self, num_classes, pretrained):
            super().__init__()
            self.model = nn.Module()
            self.model.early = nn.Linear(2, 2)
            self.model.layer4 = nn.Linear(2, 2)
            self.model.fc = nn.Linear(2, num_classes)

        def to(self, device):
            return self

    monkeypatch.setattr(
        v3_training,
        "TruthLensVisualClassifier",
        TinyClassifier
    )

    frozen_model = v3_training.build_model("v3_a", pretrained=False)
    partial_model = v3_training.build_model("v3_b", pretrained=False)

    assert all(
        not parameter.requires_grad
        for parameter in frozen_model.model.early.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in frozen_model.model.layer4.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in frozen_model.model.fc.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in partial_model.model.layer4.parameters()
    )

    optimizer = v3_training.build_optimizer(partial_model, "v3_b")
    assert [group["lr"] for group in optimizer.param_groups] == [
        v3_training.BACKBONE_LEARNING_RATE,
        v3_training.HEAD_LEARNING_RATE
    ]
