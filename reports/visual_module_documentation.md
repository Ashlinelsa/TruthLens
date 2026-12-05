# TruthLens AI – Visual Deepfake Detection Module

## 1. Introduction

The Visual Detection Module is a component of TruthLens AI, an explainable multimodal machine learning system designed to identify potentially manipulated social media videos.

This module analyzes video frames and classifies facial or visual content into two categories:

- **Real (0):** Images from authentic video sources.
- **Fake (1):** Images from manipulated or deepfake video sources.

The module uses a Convolutional Neural Network (CNN) architecture called ResNet-18.

## 2. Technology Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Scikit-learn

## 3. Model Architecture – ResNet-18

ResNet-18 is a convolutional neural network that uses residual connections to improve deep learning performance.

In TruthLens AI, ResNet-18 is adapted for binary image classification.

The original final classification layer is replaced with a new fully connected layer containing two output classes:

- Class 0 – Real
- Class 1 – Fake

The current implementation initializes the architecture without pretrained weights. Training will be performed using the selected deepfake video dataset.

## 4. Image Preprocessing

Video frames are extracted using OpenCV.

The preprocessing pipeline includes:

1. Reading video frames.
2. Resizing images to 224 × 224 pixels.
3. Converting images from BGR to RGB.
4. Scaling pixel values to the range 0–1.
5. Converting images into PyTorch tensors.
6. Assigning labels to real and fake images.

The processed images are loaded in batches using PyTorch DataLoader.

## 5. Model Training

The training module uses the following initial configuration:

| Parameter | Value |
|---|---|
| Model | ResNet-18 |
| Input size | 224 × 224 |
| Number of classes | 2 |
| Training split | 80% |
| Validation split | 20% |
| Batch size | 8 |
| Epochs | 5 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Cross-Entropy Loss |
| Device | CPU |

The model is trained to distinguish real images from manipulated images.

The best validation checkpoint is intended to be saved as `best_visual_model.pth`.

## 6. Model Evaluation

The evaluation module is designed to measure classification performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

These metrics help assess the model's ability to distinguish real and fake images.

A separate video-level test set will be established before final evaluation to prevent data leakage between training and testing.

## 7. Current Implementation Status

| Component | Status |
|---|---|
| Image preprocessing module | Implemented |
| ResNet-18 classifier | Implemented and tested |
| Training module | Implemented and tested for execution |
| Evaluation module | Implemented and tested for execution |
| Dataset download | In progress |
| Dataset extraction | Pending |
| Actual model training | Pending |
| Performance evaluation | Pending |

## 8. Future Improvements

- Implement video-level dataset splitting.
- Add data augmentation.
- Experiment with pretrained ResNet-18 weights.
- Improve model generalization.
- Add Grad-CAM visual explanations.
- Identify suspicious frames and timestamps.
- Integrate visual predictions with audio and text analysis.

## 9. Conclusion

The Visual Detection Module establishes the image-based deepfake detection component of TruthLens AI. It provides the foundation for identifying potentially manipulated visual content and will later contribute to the system's multimodal analysis.

**Note:** The model has been initialized and the supporting scripts have been tested, but actual training and performance results are not yet available.