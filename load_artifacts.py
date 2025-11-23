import json
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import os

# ==============================
# LOAD PACKAGED ARTIFACTS
# ==============================
def load_artifacts(path="artifacts_model"):
    # Load manifest
    with open(f"{path}/manifest.json", "r") as f:
        manifest = json.load(f)

    print("Loading movies...")
    movies = pd.read_csv(f"{path}/{manifest['movies']}")

    print("Loading ratings...")
    ratings = pd.read_csv(f"{path}/{manifest['ratings']}")

    print("Loading embeddings...")
    movie_embeddings = np.load(f"{path}/{manifest['embeddings']}")

    print("Loading FAISS index...")
    index = faiss.read_index(f"{path}/{manifest['faiss_index']}")

    print("Loading embedding model...")
    # model = SentenceTransformer(manifest['embedding_model'])
    model = SentenceTransformer(f"models/{manifest['embedding_model']}")
    print("\n===== MODEL FILE LOCATIONS =====")
    for name, module in model._modules.items():
        try:
            print(name, "->", os.path.dirname(module.auto_model.config.name_or_path))
        except:
            pass
    

    return movies, ratings, movie_embeddings, index, model


# ==============================
# BUILD USER PROFILE
# ==============================
def build_user_profile(user_id, ratings, movies, movie_embeddings):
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

        vectors.append(movie_embeddings[idx[0]])
        weights.append(rating)

    if not vectors:
        return None

    vectors = np.vstack(vectors)
    weights = np.array(weights).reshape(-1, 1)

    user_vec = (vectors * weights).sum(axis=0)
    user_vec = user_vec / np.linalg.norm(user_vec)

    return user_vec.reshape(1, -1)


# ==============================
# HYBRID RECOMMENDER
# ==============================
def hybrid_recommend(user_id, movies, ratings, movie_embeddings, index, top_n=10):
    user_vec = build_user_profile(user_id, ratings, movies, movie_embeddings)

    if user_vec is None:
        return {"error": "User has no ratings"}

    distances, idxs = index.search(user_vec, top_n)

    recs = movies.iloc[idxs[0]].copy()
    recs["score"] = distances[0]

    return recs

# ==============================
# TEXT → MOVIE RECOMMENDER
# ==============================
def recommend_from_text(user_text, model, index, movies, top_n=10):
    """
    Takes a free-text description from user:
    'I like movies like Star Wars'
    and returns similar movies.
    """

    # Embed query
    text_embedding = model.encode([user_text], convert_to_numpy=True)

    text_embedding = text_embedding.astype("float32")
    faiss.normalize_L2(text_embedding)

    # Search FAISS index
    distances, idxs = index.search(text_embedding, top_n)

    # Retrieve movie rows
    recs = movies.iloc[idxs[0]].copy()
    recs["score"] = distances[0]

    return recs
