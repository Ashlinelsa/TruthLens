
import streamlit as st
from pathlib import Path
import cv2
import subprocess
import sys

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = PROJECT_DIR / "application" / "uploads"
FRAME_OUTPUT_DIR = UPLOAD_DIR / "extracted_frames"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.frame_extractor import (
    FrameExtractionError,
    extract_upload_frames
)
from visual_model.visual_inference import (
    get_visual_checkpoint_name,
    predict_visual
)
from audio_model.audio_inference import predict_audio
from text_model.text_inference import predict_text
from multimodal_fusion.fusion_engine import TruthLensFusionEngine


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🔍 TruthLens AI")

st.subheader(
    "Explainable Multimodal Machine Learning "
    "System for Social Media Video Verification"
)

st.write(
    """
    TruthLens AI analyzes uploaded videos using visual,
    audio and speech-based machine learning models.

    It presents experimental manipulation indicators,
    linguistic-risk signals and modality disagreements.
    """
)

st.info(
    "This application provides experimental AI assessments. "
    "Its predictions are not proof of authenticity, manipulation "
    "or misinformation."
)

st.divider()


# --------------------------------------------------
# VIDEO INSPECTION
# --------------------------------------------------

def inspect_video(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = (
        frame_count / fps
        if fps and fps > 0
        else 0
    )

    success, frame = capture.read()

    preview_frame = None

    if success:
        preview_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

    capture.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
        "preview_frame": preview_frame
    }


# --------------------------------------------------
# AUDIO STREAM DETECTION
# --------------------------------------------------

def detect_audio_stream(video_path):

    try:
        import imageio_ffmpeg

        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg_path,
            "-i", str(video_path),
            "-map", "0:a:0",
            "-frames:a", "1",
            "-f", "null",
            "-"
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60
        )

        return result.returncode == 0

    except Exception:
        return None


# --------------------------------------------------
# DISPLAY MODEL RESULTS
# --------------------------------------------------

def display_model_result(
    title,
    result,
    *,
    fake_score_label="Fake score",
    show_real_score=True
):

    st.subheader(title)

    if result is None:
        st.warning("This analysis could not be completed.")
        return

    st.write("**Prediction:**", result.get("label", "Unavailable"))

    confidence = result.get("confidence")

    if confidence is not None:
        st.metric(
            "Model confidence",
            f"{confidence * 100:.2f}%"
        )

    if show_real_score and result.get("real_probability") is not None:
        st.write(
            f"Real score: "
            f"{result['real_probability'] * 100:.2f}%"
        )

    if result.get("fake_probability") is not None:
        st.write(
            f"{fake_score_label}: "
            f"{result['fake_probability'] * 100:.2f}%"
        )


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

st.header("📁 Upload a Video")

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
    help="Maximum file size: 200 MB."
)

if uploaded_file is None:

    st.info("Upload a video to begin analysis.")

else:

    st.success("Video uploaded successfully!")

    st.video(uploaded_file)

    file_size = uploaded_file.size / (1024 * 1024)

    st.write("**File name:**", uploaded_file.name)
    st.write("**File size:**", f"{file_size:.2f} MB")

    if file_size > 200:

        st.error("The uploaded video exceeds the 200 MB limit.")

    elif st.button("Analyze Uploaded Video", type="primary"):

        safe_filename = Path(uploaded_file.name).name
        video_path = UPLOAD_DIR / safe_filename

        try:

            # ------------------------------------------
            # SAVE VIDEO
            # ------------------------------------------

            with open(video_path, "wb") as file:
                file.write(uploaded_file.getvalue())

            # ------------------------------------------
            # VIDEO METADATA
            # ------------------------------------------

            st.divider()
            st.header("⚙️ Video Inspection")

            with st.spinner("Inspecting video metadata..."):
                metadata = inspect_video(video_path)

            if metadata is None:
                st.error("Unable to inspect this video.")
                st.stop()

            st.success("Video inspection completed.")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Duration",
                f"{metadata['duration']:.2f} sec"
            )

            col2.metric(
                "Frame Count",
                metadata["frame_count"]
            )

            col3.metric(
                "Frame Rate",
                f"{metadata['fps']:.2f} FPS"
            )

            col4, col5 = st.columns(2)

            col4.metric("Width", metadata["width"])
            col5.metric("Height", metadata["height"])

            if metadata["preview_frame"] is not None:

                st.subheader("First Frame Preview")

                st.image(
                    metadata["preview_frame"],
                    use_container_width=True
                )

            # ------------------------------------------
            # FRAME EXTRACTION
            # ------------------------------------------

            st.divider()
            st.header("🎞️ Frame Extraction")

            video_frame_dir = (
                FRAME_OUTPUT_DIR / video_path.stem
            )

            video_frame_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Remove old extracted frames to prevent
            # accidentally analyzing stale frames.
            for old_frame in video_frame_dir.glob("*.jpg"):
                old_frame.unlink()

            try:
                with st.spinner("Extracting video frames..."):
                    extracted_frames = extract_upload_frames(
                        video_path,
                        video_frame_dir
                    )
            except (
                FrameExtractionError,
                FileNotFoundError,
                OSError,
                ValueError
            ) as error:
                st.error(f"Could not extract video frames: {error}")
                st.stop()

            if not extracted_frames:

                st.error("No video frames could be extracted.")
                st.stop()

            st.success(
                f"{len(extracted_frames)} frames extracted."
            )

            frame_columns = st.columns(5)

            for index, frame_path in enumerate(extracted_frames):

                with frame_columns[index % 5]:

                    st.image(
                        str(frame_path),
                        caption=f"Frame {index + 1}",
                        use_container_width=True
                    )

            # ------------------------------------------
            # AUDIO STREAM DETECTION
            # ------------------------------------------

            st.divider()
            st.header("🎵 Audio Stream")

            with st.spinner("Checking audio stream..."):
                audio_status = detect_audio_stream(video_path)

            if audio_status is True:

                st.success("An audio stream was detected.")

            elif audio_status is False:

                st.warning("No audio stream was detected.")

            else:

                st.warning(
                    "Audio stream detection could not be completed."
                )

            # ------------------------------------------
            # VISUAL MODEL
            # ------------------------------------------

            st.divider()
            st.header("🧑‍💻 Visual Analysis")

            visual_result = None

            try:

                with st.spinner(
                    "Analyzing extracted frames with the visual model..."
                ):

                    visual_result = predict_visual(extracted_frames)

                display_model_result(
                    "Visual Model Prediction",
                    visual_result
                )

                st.caption(
                    f"Frames analyzed: "
                    f"{visual_result['frames_analyzed']}"
                )

            except Exception as error:

                st.error(f"Visual analysis failed: {error}")

            # ------------------------------------------
            # AUDIO MODEL
            # ------------------------------------------

            st.divider()
            st.header("🎵 Audio Analysis")

            audio_result = None

            if audio_status is False:

                st.warning(
                    "Audio analysis skipped because no audio stream "
                    "was detected."
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing audio with the audio classification model..."
                    ):

                        audio_result = predict_audio(video_path)

                    display_model_result(
                        "Audio Model Prediction",
                        audio_result
                    )

                except Exception as error:

                    st.warning(
                        f"Audio analysis unavailable: {error}"
                    )

            # ------------------------------------------
            # TEXT MODEL AND WHISPER
            # ------------------------------------------

            st.divider()
            st.header("📝 Speech and Text Analysis")

            text_result = None

            if audio_status is False:

                st.warning(
                    "Speech analysis skipped because no audio stream "
                    "was detected."
                )

            else:

                try:

                    with st.spinner(
                        "Transcribing speech and analyzing language patterns. "
                        "This may take some time on CPU..."
                    ):

                        text_result = predict_text(video_path)

                    display_model_result(
                        "Text Model Prediction",
                        text_result,
                        fake_score_label="Linguistic Risk Score",
                        show_real_score=False
                    )

                    st.caption(
                        "Linguistic risk reflects transcript patterns only; "
                        "it does not establish whether the video is authentic "
                        "or manipulated."
                    )

                    if text_result.get("language"):
                        st.write(
                            "**Detected language:**",
                            text_result["language"]
                        )

                    transcript = text_result.get("transcript", "")

                    if transcript:

                        with st.expander("View extracted transcript"):

                            st.write(transcript)

                    else:

                        st.warning(
                            "Insufficient speech was available for "
                            "text classification."
                        )

                except Exception as error:

                    st.warning(
                        f"Text analysis unavailable: {error}"
                    )

            # ------------------------------------------
            # MULTIMODAL FUSION
            # ------------------------------------------

            st.divider()
            st.header("🔀 Multimodal Fusion")

            # Only visual and audio predictions are used
            # for the experimental Real/Fake fusion.
            # Text is a linguistic-risk signal and is
            # deliberately excluded from this score.

            visual_fusion_input = None
            audio_fusion_input = None

            if visual_result is not None:

                visual_fusion_input = {
                    "prediction": visual_result["prediction"],
                    "confidence": visual_result["confidence"]
                }

            if audio_result is not None:

                audio_fusion_input = {
                    "prediction": audio_result["prediction"],
                    "confidence": audio_result["confidence"]
                }

            fusion_report = None

            if (
                visual_fusion_input is not None
                or audio_fusion_input is not None
            ):

                try:

                    engine = TruthLensFusionEngine()

                    fusion_report = engine.generate_report(
                        visual_fusion_input,
                        audio_fusion_input,
                        None,
                        consistency_text=text_result
                    )

                    fusion = fusion_report["fusion"]

                    st.subheader("Overall Experimental Assessment")

                    if len(fusion["modalities_used"]) == 1:
                        st.warning(
                            f"{fusion['assessment_basis']} "
                            "Unavailable modalities are excluded; their "
                            "absence is not evidence of manipulation."
                        )

                    st.metric(
                        "Assessment",
                        fusion["assessment"]
                    )

                    st.metric(
                        "Experimental suspiciousness score",
                        f"{fusion['fake_score'] * 100:.2f}%"
                    )

                    st.caption(
                        fusion["score_description"]
                    )

                    st.write(
                        "**Indication:**",
                        fusion["confidence_level"]
                    )

                    st.write(
                        "**Modalities used:**",
                        ", ".join(fusion["modalities_used"])
                    )

                    st.write(
                        "**Calculation:** normalized weighted mean of "
                        "available modality Fake scores."
                    )

                    calculation_terms = [
                        (
                            f"({component['effective_weight']:.6f} × "
                            f"{component['fake_score']:.6f})"
                        )
                        for component in fusion["score_calculation"][
                            "components"
                        ]
                    ]
                    st.code(
                        " + ".join(calculation_terms)
                        + f" = {fusion['fake_score']:.4f}"
                    )

                    if fusion["skipped_modalities"]:

                        st.write(
                            "**Skipped modalities:**",
                            ", ".join(fusion["skipped_modalities"])
                        )

                    if "text" in fusion["skipped_modalities"]:
                        st.caption(
                            "The text branch is displayed separately as "
                            "linguistic risk. It is excluded from this "
                            "visual/audio manipulation score because it "
                            "does not estimate deepfake probability."
                        )

                    st.info(
                        "The score is an experimental weighted assessment "
                        "from available visual/audio predictions. It is "
                        "not a calibrated probability of manipulation."
                    )

                    # ----------------------------------
                    # CONSISTENCY ANALYSIS
                    # ----------------------------------

                    st.subheader("Modality Consistency Analysis")

                    consistency = fusion_report[
                        "consistency_analysis"
                    ]
                    if consistency["categorical_status"] == "disagreement":
                        st.warning(
                            consistency["summary"]
                        )
                    elif consistency["strong_agreement"]:
                        st.success(consistency["summary"])
                    elif consistency["categorical_status"] == "agreement":
                        st.info(consistency["summary"])
                    else:
                        st.info(consistency["summary"])

                    st.write(
                        "**Categorical comparison:**",
                        consistency["categorical_status"].replace(
                            "_",
                            " "
                        ).capitalize()
                    )
                    st.write(
                        "**Agreement strength:**",
                        consistency["agreement_strength"].replace(
                            "_",
                            " "
                        ).capitalize()
                    )

                    for detail in consistency["details"][1:]:
                        st.caption(detail)

                except Exception as error:

                    st.warning(
                        f"Fusion analysis could not be completed: {error}"
                    )

            else:

                st.warning(
                    "Fusion could not run because no valid visual or "
                    "audio prediction was available."
                )

            # ------------------------------------------
            # PREDICTION DIAGNOSTICS
            # ------------------------------------------

            with st.expander("Prediction diagnostics"):

                checkpoint_name = (
                    visual_result.get("checkpoint_name")
                    if visual_result is not None
                    else get_visual_checkpoint_name()
                )
                checkpoint_label = (
                    "Active visual checkpoint"
                    if visual_result is not None
                    else "Configured visual checkpoint"
                )
                st.write(f"**{checkpoint_label}:**", checkpoint_name)

                if visual_result is not None:
                    frame_scores = visual_result["frame_fake_probabilities"]
                    st.write(
                        "**Frames analyzed:**",
                        visual_result["frames_analyzed"]
                    )
                    st.write(
                        "**Individual frame Fake scores:**",
                        ", ".join(
                            f"{score * 100:.2f}%"
                            for score in frame_scores
                        )
                    )
                    st.write(
                        "**Mean visual Fake score:**",
                        f"{visual_result['fake_probability'] * 100:.2f}%"
                    )
                else:
                    st.write("**Visual score:** Unavailable")

                audio_availability = {
                    True: "Audio stream detected",
                    False: "No audio stream detected",
                    None: "Audio stream detection unavailable"
                }[audio_status]
                st.write("**Audio availability:**", audio_availability)
                st.write(
                    "**Audio Fake score:**",
                    (
                        f"{audio_result['fake_probability'] * 100:.2f}%"
                        if (
                            audio_result is not None
                            and audio_result.get("fake_probability") is not None
                        )
                        else "Unavailable"
                    )
                )

                if audio_status is False:
                    text_availability = "Skipped: no audio stream detected"
                elif text_result is None:
                    text_availability = "Unavailable"
                elif text_result.get("fake_probability") is None:
                    text_availability = "No classifiable speech"
                else:
                    text_availability = "Available"

                st.write("**Text availability:**", text_availability)
                st.write(
                    "**Linguistic Risk Score:**",
                    (
                        f"{text_result['fake_probability'] * 100:.2f}%"
                        if (
                            text_result is not None
                            and text_result.get("fake_probability") is not None
                        )
                        else "Unavailable"
                    )
                )
                st.caption(
                    "Linguistic risk is based on transcript patterns and "
                    "does not establish video authenticity or manipulation."
                )

                if fusion_report is not None:
                    fusion = fusion_report["fusion"]
                    effective_weights = fusion["effective_weights"]
                    st.write(
                        "**Modalities included in fusion:**",
                        ", ".join(fusion["modalities_used"])
                    )
                    st.write(
                        "**Effective fusion weights:**",
                        ", ".join(
                            f"{name}: {weight * 100:.2f}%"
                            for name, weight in effective_weights.items()
                        )
                    )
                    st.write(
                        "**Final fusion score:**",
                        f"{fusion['fake_score'] * 100:.2f}%"
                    )
                    st.write(
                        "**Fusion decision threshold:**",
                        f"{fusion['decision_threshold'] * 100:.2f}%"
                    )
                    st.write(
                        "**Final assessment:**",
                        fusion["assessment"]
                    )
                else:
                    st.write("**Fusion diagnostics:** Unavailable")

            # ------------------------------------------
            # EXPLAINABLE AI
            # ------------------------------------------

            st.divider()
            st.header("🧠 Explainable AI")

            st.write(
                "The following evidence summary explains the model "
                "outputs and how the experimental assessment was formed."
            )

            explanation_items = []

            if visual_result is not None:
                visual_score = visual_result.get("fake_probability")
                if visual_score is not None:
                    explanation_items.append(
                        "Visual model predicted "
                        f"{visual_result['label']} with a raw Fake score of "
                        f"{visual_score * 100:.2f}% using "
                        f"{visual_result['frames_analyzed']} frames."
                    )
                else:
                    explanation_items.append(
                        "Visual analysis completed, but its Fake score "
                        "was unavailable."
                    )

            else:

                explanation_items.append(
                    "Visual analysis was unavailable."
                )

            if audio_result is not None:
                audio_score = audio_result.get("fake_probability")
                if audio_score is not None:
                    audio_evidence = (
                        fusion_report["consistency_analysis"][
                            "modality_evidence"
                        ].get("audio", {})
                        if fusion_report is not None
                        else {}
                    )
                    near_neutral_note = (
                        " Its score is near-neutral, not strong audio "
                        "evidence."
                        if audio_evidence.get("evidence_strength")
                        == "near-neutral"
                        else ""
                    )
                    explanation_items.append(
                        "Audio model predicted "
                        f"{audio_result['label']} with a raw Fake score of "
                        f"{audio_score * 100:.2f}%."
                        f"{near_neutral_note}"
                    )
                else:
                    explanation_items.append(
                        "Audio analysis completed, but its Fake score "
                        "was unavailable."
                    )

            else:

                explanation_items.append(
                    "Audio analysis was unavailable or skipped."
                )

            if text_result is not None:
                linguistic_risk = text_result.get("fake_probability")
                if linguistic_risk is not None:
                    explanation_items.append(
                        "Text branch reported a Linguistic Risk Score of "
                        f"{linguistic_risk * 100:.2f}% "
                        f"({text_result.get('label', 'result available')}). "
                        "This measures transcript patterns, not deepfake "
                        "probability, and is excluded from fusion."
                    )
                else:
                    explanation_items.append(
                        "Text analysis did not produce a classifiable "
                        "linguistic-risk score and is excluded from fusion."
                    )

            else:

                explanation_items.append(
                    "Text analysis was unavailable or skipped."
                )

            if fusion_report is not None:
                fusion = fusion_report["fusion"]
                components = fusion["score_calculation"]["components"]
                formula = " + ".join(
                    (
                        f"({component['effective_weight']:.6f} × "
                        f"{component['fake_score']:.6f})"
                    )
                    for component in components
                )
                explanation_items.append(
                    "The experimental fusion score is the normalized "
                    "weighted mean of the available modality Fake scores: "
                    f"{formula} = {fusion['fake_score']:.4f} "
                    f"({fusion['fake_score'] * 100:.2f}%). It is not a "
                    "calibrated probability."
                )
                explanation_items.append(
                    f"Assessment: {fusion['assessment']}; indication: "
                    f"{fusion['confidence_level']}; decision threshold: "
                    f"{fusion['decision_threshold'] * 100:.2f}%."
                )

                consistency = fusion_report[
                    "consistency_analysis"
                ]
                explanation_items.append(consistency["summary"])

            for item in explanation_items:
                st.write(f"- {item}")

            st.caption(
                "This is a human-readable evidence summary. "
                "It is not a pixel-level explanation such as Grad-CAM "
                "or a proof of the underlying cause of a prediction."
            )

            # ------------------------------------------
            # FINAL LIMITATION NOTICE
            # ------------------------------------------

            st.divider()

            st.warning(
                "Research limitation: TruthLens AI uses experimental "
                "models trained on a limited dataset. Individual model "
                "predictions can be incorrect. A suspicious assessment "
                "must not be treated as definitive proof of a deepfake "
                "or misinformation."
            )

        except Exception as error:

            st.error(
                f"Video analysis failed: {error}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "TruthLens AI | Applied Machine Learning Project | "
    "Experimental AI assessments are not definitive proof "
    "of authenticity or misinformation."
)
