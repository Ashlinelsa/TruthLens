# TruthLens AI – Audio Analysis Module Documentation

## 1. Introduction

The Audio Analysis Module is a component of TruthLens AI, an explainable multimodal machine learning system for social media video verification.

Its purpose is to analyze the audio track of a video and identify patterns that may indicate synthetic, manipulated or suspicious audio.

The module operates independently before its results are combined with visual and textual analysis.

## 2. Technologies Used

- Python
- PyTorch
- Librosa
- SoundFile
- FFmpeg
- NumPy
- Scikit-learn

## 3. Audio Preprocessing

The audio preprocessing pipeline performs the following operations:

1. Extracts audio from video files using FFmpeg.
2. Converts audio to mono format.
3. Resamples audio to 16,000 Hz.
4. Limits the initial processing segment to five seconds.
5. Generates Mel spectrogram features using Librosa.
6. Converts spectrogram values into a normalized representation.
7. Resizes features to 128 × 128 dimensions.
8. Saves the processed features as PyTorch tensor files.

## 4. Audio Feature Extraction

The module uses Mel spectrograms to represent audio signals.

Mel spectrograms provide a time-frequency representation that helps a neural network learn patterns related to speech and audio characteristics.

Configuration:

- Sample rate: 16,000 Hz
- Mel frequency bins: 128
- FFT size: 1,024
- Hop length: 256
- Feature dimensions: 128 × 128

## 5. Audio Classification Model

A Convolutional Neural Network (CNN) is implemented using PyTorch.

The architecture includes:

- Convolutional layers
- ReLU activation functions
- Max pooling layers
- Adaptive average pooling
- Fully connected classification layer

The model is designed for binary classification:

- Class 0: Real audio
- Class 1: Fake audio

## 6. Model Training

The training pipeline includes:

- Loading processed audio features.
- Assigning real and fake class labels.
- Splitting the available data into training and validation subsets.
- Training using the Adam optimizer.
- Using cross-entropy loss.
- Monitoring validation accuracy.
- Saving the best-performing model.

Initial configuration:

| Parameter | Value |
|---|---|
| Batch size | 8 |
| Epochs | 5 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Device | CPU |

The current implementation is a baseline. The data splitting strategy will be improved to prevent videos from the same source appearing in both training and validation sets.

## 7. Model Evaluation

The evaluation module is designed to calculate:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

A separate held-out test dataset will be introduced before final experimental evaluation.

## 8. Current Implementation Status

The following components have been implemented:

- Audio extraction pipeline.
- Mel spectrogram feature extraction.
- CNN audio classifier.
- Audio model training script.
- Audio model evaluation script.

The scripts have been executed and their basic initialization and error-handling behavior verified.

Actual preprocessing, model training and evaluation have not yet been completed because the dataset is still being downloaded.

## 9. Future Improvements

- Train using a verified real/fake audio dataset.
- Investigate synthetic speech detection techniques.
- Improve generalization across different languages and recording conditions.
- Use video-level data splitting.
- Add explainability for suspicious audio segments.
- Integrate audio predictions with visual and textual analysis.

## 10. Conclusion

The Audio Analysis Module establishes the audio-processing and classification foundation of TruthLens AI.

Once trained and evaluated on suitable data, it will contribute audio authenticity indicators to the overall multimodal verification system.

Its output will be treated as an AI assessment rather than definitive proof that a recording is authentic or manipulated.