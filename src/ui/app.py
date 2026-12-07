from pathlib import Path
import sys
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.retrieval.vector_store import VideoVectorStore

st.set_page_config(page_title="QueryCam Search", layout="wide")
st.title("QueryCam CCTV Frame Search")

query = st.text_input("Search CCTV frames", placeholder="e.g., person near gate or red car")
top_k = st.slider("Number of results", min_value=1, max_value=20, value=6)


@st.cache_resource
def load_store() -> VideoVectorStore:
    return VideoVectorStore()


def run_search(store: VideoVectorStore, query_text: str, limit: int):
    # Try common parameter names first, then fall back to positional arguments
    for kwargs in (
        {"query_text": query_text, "top_k": limit},
        {"query_text": query_text, "limit": limit},
        {"text": query_text, "top_k": limit},
        {"text": query_text, "limit": limit},
        {"q": query_text, "top_k": limit},
        {"q": query_text, "limit": limit},
    ):
        try:
            return store.search(**kwargs)
        except TypeError:
            continue

    try:
        return store.search(query_text, limit)
    except TypeError:
        return store.search(query_text)


if st.button("Search") or query:
    if not query.strip():
        st.warning("Enter a search query first.")
    else:
        store = load_store()
        try:
            results = run_search(store, query.strip(), top_k)
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            st.stop()

        if not results:
            st.info("No matching frames found.")
        else:
            cols = st.columns(3)
            for idx, item in enumerate(results):
                payload = getattr(item, "payload", None)
                if payload is None and isinstance(item, dict):
                    payload = item.get("payload", item)
                if not isinstance(payload, dict):
                    payload = {}

                score = getattr(item, "score", None)
                if score is None and isinstance(item, dict):
                    score = item.get("score", payload.get("score"))
                elif score is None:
                    score = payload.get("score")

                frame_path = payload.get("frame_path") or payload.get("image_path")
                camera_id = payload.get("camera_id", "unknown")
                timestamp = payload.get("timestamp", "n/a")
                labels = payload.get("labels", [])

                with cols[idx % 3]:
                    if frame_path and Path(frame_path).exists():
                        st.image(str(frame_path), use_container_width=True)
                    else:
                        st.caption(f"Frame not found: {frame_path}")

                    meta_line = f"**Cam:** {camera_id} | **Time:** {timestamp}"
                    if isinstance(score, (int, float)):
                        meta_line += f" | **Score:** {score:.3f}"
                    elif score is not None:
                        meta_line += f" | **Score:** {score}"
                    st.markdown(meta_line)

                    if labels:
                        if isinstance(labels, (list, tuple)):
                            st.caption("Labels: " + ", ".join(map(str, labels)))
                        else:
                            st.caption(f"Labels: {labels}")