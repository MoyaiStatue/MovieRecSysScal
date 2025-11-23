import os
import json
import argparse
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
model_path = "models/all-MiniLM-L6-v2"
model = SentenceTransformer(model_path)

# =====================================
# 1. LOAD MOVIELENS DATA (CSV Version)
# =====================================
def load_movielens(path="data"):
    ratings = pd.read_csv(f"{path}/ratings.csv")
    movies = pd.read_csv(f"{path}/movies.csv")

    # Clean genres
    movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

    return ratings, movies


# =====================================
# 2. BUILD CONTENT EMBEDDINGS
# =====================================
def build_movie_embeddings(movies):
    print("Loading embedding model...")
    # model = SentenceTransformer("all-MiniLM-L6-v2")

    # Text input = title + genres
    movies["text"] = movies["title"] + " " + movies["genres"]

    print("Embedding movies...")
    embeddings = model.encode(
        movies["text"].tolist(),
        batch_size=128,
        show_progress_bar=True
    )

    embeddings = np.array(embeddings).astype("float32")
    return embeddings


# =====================================
# 3. BUILD FAISS INDEX
# =====================================
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    return index


# =====================================
# 4. USER PROFILE FROM RATINGS
# =====================================
def build_user_profile(user_id, ratings, movie_embeddings, movies):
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

    user_vector = (vectors * weights).sum(axis=0)
    user_vector = user_vector / np.linalg.norm(user_vector)

    return user_vector.reshape(1, -1)


# =====================================
# 5. HYBRID RECOMMENDATION
# =====================================
def hybrid_recommend(user_id, index, ratings, movies, movie_embeddings, top_n=10):
    user_vec = build_user_profile(user_id, ratings, movie_embeddings, movies)

    if user_vec is None:
        return {"error": "User has no rating history"}

    distances, indices = index.search(user_vec, top_n)
    recs = movies.iloc[indices[0]].copy()
    recs["score"] = distances[0]

    return recs[["movieId", "title", "genres", "score"]]

# =====================================
# RECOMMENDATION FROM FREE TEXT (NEW)
# =====================================
def recommend_from_text(user_text, model, index, movies, top_n=10):
    """
    Takes a text description like:
    'I like movies like Star Wars'
    and returns top-N similar movies.
    """

    # Embed the text
    text_embedding = model.encode([user_text], convert_to_numpy=True)

    # Normalize (for cosine similarity)
    text_embedding = text_embedding.astype("float32")
    faiss.normalize_L2(text_embedding)

    # Search FAISS index
    distances, indices = index.search(text_embedding, top_n)

    # Get movie rows
    recs = movies.iloc[indices[0]].copy()
    recs["score"] = distances[0]

    return recs[["movieId", "title", "genres", "score"]]

# =====================================
# 6. PACKAGER (NEW)
# =====================================
def package_artifacts(movie_embeddings, index, movies, ratings, out_dir="artifacts_model"):

    print("\n📦 Packaging model artifacts...")
    os.makedirs(out_dir, exist_ok=True)

    # --- Save embeddings ---
    np.save(f"{out_dir}/movie_embeddings.npy", movie_embeddings)

    # --- Save FAISS index ---
    faiss.write_index(index, f"{out_dir}/faiss_index.bin")

    # --- Save metadata ---
    movies.to_csv(f"{out_dir}/movies.csv", index=False)
    ratings.to_csv(f"{out_dir}/ratings.csv", index=False)

    # --- Create manifest ---
    manifest = {
        "embeddings": "movie_embeddings.npy",
        "faiss_index": "faiss_index.bin",
        "movies": "movies.csv",
        "ratings": "ratings.csv",
        "embedding_model": "all-MiniLM-L6-v2"
    }

    with open(f"{out_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)

    print("🎯 Packaging complete! Files saved under ./artifacts/")
    return True


# =====================================
# 7. MAIN SCRIPT
# =====================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true",
                        help="Package the model artifacts into /artifacts")
    args = parser.parse_args()

    print("Loading MovieLens data...")
    ratings, movies = load_movielens("data")

    print("Building movie embeddings...")
    movie_embeddings = build_movie_embeddings(movies)

    print("Creating FAISS index...")
    index = build_faiss_index(movie_embeddings)

    if args.pack:
        package_artifacts(movie_embeddings, index, movies, ratings)
        exit()

    # Default: demonstrate usage
    print("Running example recommendations...")
    user_id = 10
    recs = hybrid_recommend(user_id, index, ratings, movies, movie_embeddings)
    print(recs)
