import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import json
import os
print("Loading artifacts...")

# ---------------------------------------------------
# Resolve project root ( /app inside Docker )
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts_model")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ---------------------------------------------------
# Load manifest
# ---------------------------------------------------
manifest_path = os.path.join(ARTIFACTS_DIR, "manifest.json")
with open(manifest_path, "r") as f:
    manifest = json.load(f)

movies_path = os.path.join(ARTIFACTS_DIR, manifest["movies"])
ratings_path = os.path.join(ARTIFACTS_DIR, manifest["ratings"])
embeddings_path = os.path.join(ARTIFACTS_DIR, manifest["embeddings"])
index_path = os.path.join(ARTIFACTS_DIR, manifest["faiss_index"])
model_name = os.path.join(MODELS_DIR, manifest["embedding_model"])

# ---------------------------------------------------
# Load artifacts
# ---------------------------------------------------
movies = pd.read_csv(movies_path)
ratings = pd.read_csv(ratings_path)
embeddings = np.load(embeddings_path)
index = faiss.read_index(index_path)

# Load embedding model
model = SentenceTransformer(model_name)

# Normalize for FAISS
faiss.normalize_L2(embeddings)


def recommend_for_text(text: str, top_k=10):
    vec = model.encode([text], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vec)

    scores, ids = index.search(vec, top_k)
    recs = movies.iloc[ids[0]].copy()
    recs["score"] = scores[0]
    return recs.to_dict(orient="records")


def recommend_for_user(user_id: int, top_k=10):
    user_ratings = ratings[ratings["userId"] == user_id]
    if user_ratings.empty:
        return None

    vectors = []
    weights = []

    for _, row in user_ratings.iterrows():
        movie_id = row["movieId"]
        rating = row["rating"]

        idx = movies.index[movies["movieId"] == movie_id]
        if len(idx) == 0:
            continue

        vectors.append(embeddings[idx[0]])
        weights.append(rating)

    if not vectors:
        return None

    vectors = np.vstack(vectors)
    weights = np.array(weights).reshape(-1, 1)

    user_vec = (vectors * weights).sum(axis=0)
    user_vec = user_vec / np.linalg.norm(user_vec)
    user_vec = user_vec.reshape(1, -1).astype("float32")

    scores, ids = index.search(user_vec, top_k)
    recs = movies.iloc[ids[0]].copy()
    recs["score"] = scores[0]
    return recs.to_dict(orient="records")
