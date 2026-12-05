
import torch
import torch.nn as nn
from torchvision import models


class TruthLensVisualClassifier(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        # Use ImageNet weights for new training.
        # Skip the download when restoring a trained checkpoint.
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.model = models.resnet18(weights=weights)

        # Freeze pretrained feature extraction layers.
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        # Replace the final classification layer.
        input_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, images):
        return self.model(images)


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Pretrained Visual Classifier")
    print("=" * 50)

    device = torch.device("cpu")

    model = TruthLensVisualClassifier(pretrained=True)
    model.to(device)

    sample_input = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        output = model(sample_input)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Architecture: ResNet18")
    print("Weights: ImageNet pretrained")
    print("Device:", device)
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Classes: Real (0), Fake (1)")
    print("Trainable parameters:", trainable_parameters)
    print("Total parameters:", total_parameters)

    print("\nPretrained visual classifier initialized successfully!")
