
import torch
import torch.nn as nn


class TruthLensAudioClassifier(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(64, num_classes)

    def forward(self, audio_features):

        x = self.features(audio_features)
        x = torch.flatten(x, start_dim=1)

        return self.classifier(x)


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Audio Classifier")
    print("=" * 50)

    device = torch.device("cpu")

    model = TruthLensAudioClassifier().to(device)

    # Sample Mel spectrogram input
    sample_input = torch.randn(1, 1, 128, 128)

    with torch.no_grad():
        output = model(sample_input)

    print("Model: CNN")
    print("Device:", device)
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Classes: Real (0), Fake (1)")
    print("\nAudio classifier initialized successfully!")
