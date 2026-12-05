
# TruthLens AI
### Explainable Multimodal Machine Learning System for Social Media Video Verification

TruthLens AI is a research-oriented application that analyzes uploaded videos using visual, audio, and speech-text machine learning components. It combines their assessments to help identify potentially manipulated or suspicious videos.

## 1. Project Objectives

- Analyze video frames for patterns associated with real or manipulated videos.
- Analyze audio features using a trained neural network.
- Transcribe speech and examine linguistic patterns.
- Combine available modality assessments through multimodal fusion.
- Present results and explanations through a Streamlit interface.

## 2. System Architecture

1. **Visual Analysis:** ImageNet-pretrained ResNet18 classifies extracted frames as Real or Fake. Frame scores are aggregated into a video-level assessment.
2. **Audio Analysis:** Uses Mel spectrogram features and a trained neural network classifier.
3. **Speech and Text Analysis:** Uses Faster-Whisper for transcription and a separate text classification pipeline for linguistic analysis.
4. **Multimodal Fusion:** Combines available visual, audio, and text assessments and checks for inconsistencies.
5. **Explainable Results:** Generates human-readable explanations and assessment summaries.

## 3. Technologies Used

- Python
- PyTorch and Torchvision
- OpenCV
- Librosa
- Faster-Whisper
- Scikit-learn
- NumPy and Pandas
- Streamlit
- Matplotlib
- Joblib

## 4. Project Structure

```text
TruthLens_AI/
+-- application/
+-- audio_model/
+-- visual_model/
+-- text_model/
+-- multimodal_fusion/
+-- explainable_ai/
+-- preprocessing/
+-- experiments/
+-- reports/
+-- tests/
+-- requirements.txt
+-- package_truthlens_colab.py
+-- README.md
+-- .gitignore
```

## 5. Setup and Installation

### Prerequisites

- Python 3.10 or later.
- Git.
- FFmpeg support for audio/video processing.

### Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/TruthLens_AI.git
cd TruthLens_AI
```

### Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation may need to be selected according to your operating system and hardware. For CPU-only installation, use the appropriate command from the official PyTorch installation guide.

## 6. Running the Application

From the project root, activate the virtual environment and run:

```powershell
python -m streamlit run application\app.py
```

Open the local URL displayed in the terminal and upload a supported video.

## 7. Dataset and Model Files

The original video dataset and extracted frames are excluded from this Git repository because of their size. Obtain the dataset separately and follow the preprocessing scripts and expected folder structure when preparing training data.

The repository includes selected trained model checkpoints required by the current inference pipeline. Check that the model files are present before running the application.

## 8. Important Notes and Limitations

- The visual classifier predicts Real or Fake based on learned visual patterns. Its output is not a guarantee that a video is authentic or manipulated.
- The audio classifier evaluates learned audio features; it does not establish speaker identity.
- The text component analyzes speech transcripts for linguistic patterns. It does not verify whether spoken claims are factually true.
- Multimodal fusion combines available modality assessments. Its scores are experimental assessment scores, not calibrated probabilities.
- Missing modalities may affect the final assessment.
- Model performance depends on dataset quality, language distribution, video quality, and training data.
- This project is a research and educational prototype, not a definitive forensic verification tool.

## 9. Testing

Run the project tests from the root directory:

```powershell
python -m pytest tests
```

## 10. Team Collaboration

Use Git branches to work on separate components. Coordinate changes before merging into the main branch. Avoid committing raw datasets, uploaded videos, private transcripts, virtual environments, or secrets.

## 11. Future Improvements

- Expand and diversify the training dataset.
- Improve model generalization and evaluation.
- Calibrate modality scores and evaluate fusion performance.
- Add stronger visual and multimodal explainability.
- Improve robustness across languages and video formats.

## 12. Project Status

TruthLens AI is an ongoing academic research project. Model performance and features may change as training, evaluation, and development continue.
