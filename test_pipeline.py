import os
from src.detection.tracker import ObjectTracker
from src.retrieval.vector_store import VideoVectorStore

FRAMES_DIR = "data/frames"

def main():
    print("Loading YOLO and CLIP models...")
    tracker = ObjectTracker(model_name="yolov8s.pt", conf_threshold=0.25)
    vector_store = VideoVectorStore(db_path="./qdrant_data")

    image_files = [
        f for f in os.listdir(FRAMES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    if not image_files:
        print(f"No images found in {FRAMES_DIR}. Add 2-3 test images first.")
        return

    indexed_count = 0
    for idx, filename in enumerate(image_files):
        frame_path = os.path.join(FRAMES_DIR, filename)
        res = tracker.process_frame(frame_path)
        print(f"[{filename}] Objects found: {res['detected_labels']}")

        if res["has_objects"]:
            vector_store.index_frame(
                frame_path=frame_path,
                camera_id="cam_01",
                timestamp=f"14:00:{idx * 10:02d}",
                detected_labels=res["detected_labels"],
            )
            indexed_count += 1

    print(f"\nIndexed {indexed_count}/{len(image_files)} frames into Qdrant.")

    # Test semantic search
    query = "person carrying a backpack"
    print(f"\nSearching for: '{query}'")
    hits = vector_store.search(query_text=query, top_k=3)
    for hit in hits:
        print(f"  Score: {hit['score']} | Frame: {hit['frame_path']} | Time: {hit['timestamp']} | Labels: {hit['detected_labels']}")

if __name__ == "__main__":
    main()
