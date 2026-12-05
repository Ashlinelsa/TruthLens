
import cv2
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("datasets/deepfake-video-9.6k")

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

OUTPUT_REAL = DATASET_DIR / "extracted_frames" / "real"
OUTPUT_FAKE = DATASET_DIR / "extracted_frames" / "fake"

FRAME_INTERVAL = 1
IMAGE_SIZE = (224, 224)

# Keep upload sampling aligned with the five frames used per training video.
UPLOAD_MAX_FRAMES = 5

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


class FrameExtractionError(RuntimeError):
    """Raised when an uploaded video's frames cannot be extracted reliably."""


# ==========================================
# DATASET FRAME EXTRACTION
# ==========================================

def extract_frames(video_path, output_folder):

    video_path = Path(video_path)
    output_folder = Path(output_folder)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path.name}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        print(f"[ERROR] Invalid FPS: {video_path.name}")
        cap.release()
        return 0

    frame_interval = max(1, round(fps * FRAME_INTERVAL))

    output_folder.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    saved_count = 0

    video_name = video_path.stem

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_count % frame_interval == 0:

            resized_frame = cv2.resize(
                frame,
                IMAGE_SIZE
            )

            frame_filename = (
                f"{video_name}_frame_{saved_count:04d}.jpg"
            )

            output_path = output_folder / frame_filename

            if cv2.imwrite(str(output_path), resized_frame):
                saved_count += 1

        frame_count += 1

    cap.release()

    return saved_count


# ==========================================
# UPLOADED VIDEO FRAME EXTRACTION
# ==========================================

def extract_upload_frames(
    video_path,
    output_folder,
    max_frames=UPLOAD_MAX_FRAMES
):
    """
    Extract evenly spaced frames from an uploaded video.

    Returns:
        List of successfully saved frame paths.
    """

    video_path = Path(video_path)
    output_folder = Path(output_folder)

    if max_frames < 1:
        raise ValueError("max_frames must be at least 1.")

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    total_frames = _count_decoded_frames(video_path)

    frames_to_extract = min(
        total_frames,
        max_frames
    )

    if frames_to_extract == 1:
        frame_indices = [0]
    else:
        frame_indices = [
            round(
                index * (total_frames - 1)
                / (frames_to_extract - 1)
            )
            for index in range(frames_to_extract)
        ]

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_indices = set(frame_indices)
    selected_frames = {}
    cap = _open_video_capture(video_path)
    decoded_count = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if decoded_count >= total_frames:
                raise FrameExtractionError(
                    "The video yielded more frames on the extraction pass "
                    "than on the counting pass."
                )

            if frame is None or frame.size == 0:
                raise FrameExtractionError(
                    f"Decoder returned an empty frame at ordinal "
                    f"{decoded_count}."
                )

            if decoded_count in selected_indices:
                selected_frames[decoded_count] = frame

            decoded_count += 1
    except cv2.error as error:
        raise FrameExtractionError(
            f"Could not decode video frames: {video_path.name}"
        ) from error
    finally:
        cap.release()

    if decoded_count != total_frames:
        raise FrameExtractionError(
            f"Video decoding changed between passes: counted "
            f"{total_frames} frames but decoded {decoded_count}."
        )

    if len(selected_frames) != len(frame_indices):
        raise FrameExtractionError(
            "The decoder did not return every selected frame."
        )

    saved_paths = []

    for index, frame_number in enumerate(frame_indices, start=1):
        try:
            resized_frame = cv2.resize(
                selected_frames[frame_number],
                IMAGE_SIZE
            )
        except cv2.error as error:
            raise FrameExtractionError(
                f"Could not resize decoded frame {frame_number}."
            ) from error

        frame_path = (
            output_folder
            / f"upload_frame_{index:02d}.jpg"
        )

        try:
            saved = cv2.imwrite(str(frame_path), resized_frame)
        except cv2.error as error:
            raise FrameExtractionError(
                f"Could not save extracted frame: {frame_path.name}"
            ) from error

        if not saved:
            raise FrameExtractionError(
                f"Could not save extracted frame: {frame_path.name}"
            )

        saved_paths.append(frame_path)

    return saved_paths


def _open_video_capture(video_path):
    try:
        cap = cv2.VideoCapture(str(video_path))
    except cv2.error as error:
        raise FrameExtractionError(
            f"Could not open video: {video_path.name}"
        ) from error

    if not cap.isOpened():
        cap.release()
        raise FrameExtractionError(
            f"Could not open video: {video_path.name}"
        )

    return cap


def _count_decoded_frames(video_path):
    cap = _open_video_capture(video_path)
    total_frames = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame is None or frame.size == 0:
                raise FrameExtractionError(
                    f"Decoder returned an empty frame at ordinal "
                    f"{total_frames}."
                )

            total_frames += 1
    except cv2.error as error:
        raise FrameExtractionError(
            f"Could not count decoded frames: {video_path.name}"
        ) from error
    finally:
        cap.release()

    if total_frames == 0:
        raise FrameExtractionError(
            f"No decodable frames were found in {video_path.name}."
        )

    return total_frames


# ==========================================
# PROCESS DATASET CATEGORY
# ==========================================

def process_category(input_folder, output_folder):

    if not input_folder.exists():
        print(
            f"[WARNING] Folder not found: {input_folder}"
        )
        return

    videos = [
        file for file in input_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if not videos:
        print(
            f"[INFO] No videos found in {input_folder}"
        )
        return

    total_frames = 0

    print(f"\nProcessing: {input_folder.name}")
    print(f"Videos found: {len(videos)}")

    for index, video in enumerate(videos, start=1):

        output_folder_for_video = (
            output_folder / video.stem
        )

        extracted = extract_frames(
            video,
            output_folder_for_video
        )

        total_frames += extracted

        print(
            f"[{index}/{len(videos)}] "
            f"{video.name}: {extracted} frames"
        )

    print(
        f"Total frames extracted: {total_frames}"
    )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("       TruthLens AI - Frame Extraction")
    print("=" * 50)

    process_category(
        REAL_DIR,
        OUTPUT_REAL
    )

    process_category(
        FAKE_DIR,
        OUTPUT_FAKE
    )

    print(
        "\nFrame extraction process completed."
    )


if __name__ == "__main__":
    main()
