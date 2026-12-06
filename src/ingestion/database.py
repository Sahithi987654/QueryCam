import sqlite3

DB_PATH = "metadata.db"


def init_db(db_path: str = DB_PATH):
    """Creates the videos and frames tables in SQLite if they don't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            video_id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            fps REAL,
            total_frames INTEGER
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS frames (
            frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            camera_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            frame_path TEXT NOT NULL,
            FOREIGN KEY (video_id) REFERENCES videos (video_id)
        )
    """)

    conn.commit()
    conn.close()


def insert_video(camera_id: str, file_path: str, fps: float, total_frames: int, db_path: str = DB_PATH) -> int:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO videos (camera_id, file_path, fps, total_frames) VALUES (?, ?, ?, ?)",
        (camera_id, file_path, fps, total_frames),
    )
    video_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return video_id


def insert_frame(video_id: int, camera_id: str, timestamp: str, frame_path: str, db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO frames (video_id, camera_id, timestamp, frame_path) VALUES (?, ?, ?, ?)",
        (video_id, camera_id, timestamp, frame_path),
    )
    conn.commit()
    conn.close()