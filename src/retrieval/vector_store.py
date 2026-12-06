import uuid
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


class VideoVectorStore:
    def __init__(self, db_path: str = "./qdrant_data", collection_name: str = "cctv_frames"):
        self.collection_name = collection_name
        self.client = QdrantClient(path=db_path)
        self.model = SentenceTransformer("clip-ViT-B-32")
        self._init_collection()

    def _init_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )

    def index_frame(
        self,
        frame_path: str,
        camera_id: str,
        timestamp: str,
        detected_labels: list[str],
    ) -> str:
        """Encodes a frame image with CLIP and upserts it into Qdrant."""
        image = Image.open(frame_path).convert("RGB")
        embedding = self.model.encode(image).tolist()
        point_id = str(uuid.uuid4())

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "frame_path": frame_path,
                        "camera_id": camera_id,
                        "timestamp": timestamp,
                        "detected_labels": detected_labels,
                    },
                )
            ],
        )
        return point_id

    def search(self, query_text: str, top_k: int = 5):
        """Converts a natural-language query to a CLIP vector and retrieves matching frames."""
        query_vector = self.model.encode(query_text).tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        )
        return [
            {
                "score": round(hit.score, 4),
                **hit.payload,
            }
            for hit in response.points
        ]
