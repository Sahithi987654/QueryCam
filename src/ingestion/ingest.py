import os
import cv2
from datetime import timedelta
from src.ingestion.database import init_db, insert_video, insert_frame

SUPPORTED_EXTENSIONS = (".mp4", ".webm", ".avi", ".mkv", ".mov")


def extract_frames(video_path: str, camera_id: str = "cam_01", sample_rate_sec: int = 1):
    """
    Reads a video, saves 1 frame every `sample_rate_sec` seconds,
    and logs metadata into SQLite.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        return

    init_db()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(round(fps * sample_rate_sec)))

    video_id = insert_video(camera_id, video_path, fps, total_frames)

    output_dir = os.path.join("data", "frames", camera_id)
    os.makedirs(output_dir, exist_ok=True)

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            seconds = int(frame_count / fps)
            timestamp = str(timedelta(seconds=seconds))  # e.g., 0:00:05
            filename = f"v{video_id}_f{frame_count:06d}.jpg"
            frame_path = os.path.join(output_dir, filename)

            cv2.imwrite(frame_path, frame)
            insert_frame(video_id, camera_id, timestamp, frame_path)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Done! Extracted {saved_count} frames from '{video_path}' into '{output_dir}' and logged to metadata.db.")


def ingest_folder(videos_dir: str = "data/videos", camera_id: str = "cam_01", sample_rate_sec: int = 1):
    """Automatically processes all supported video files in a folder."""
    if not os.path.exists(videos_dir):
        print(f"Error: Folder not found at {videos_dir}")
        return

    video_files = [
        f for f in os.listdir(videos_dir)
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]

    if not video_files:
        print(f"No supported videos found in {videos_dir}.")
        return

    for filename in video_files:
        video_path = os.path.join(videos_dir, filename)
        extract_frames(video_path, camera_id=camera_id, sample_rate_sec=sample_rate_sec)


if __name__ == "__main__":
    ingest_folder("data/videos", camera_id="cam_01", sample_rate_sec=1)