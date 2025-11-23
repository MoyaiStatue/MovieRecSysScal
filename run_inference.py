from load_artifacts import load_artifacts, hybrid_recommend, recommend_from_text

movies, ratings, movie_embeddings, index, model = load_artifacts("artifacts_model")

user = 10
print(f"Recommendations for user {user}:")
recs = hybrid_recommend(user, movies, ratings, movie_embeddings, index, top_n=10)

print(recs)

query = "A mind-bending sci-fi thriller about a computer hacker who learns about the true nature of reality and his role in the war against its controllers."
recs = recommend_from_text(query, model, index, movies, top_n=10)
print(f"\nRecommendations for text query:\n{query}\n")
print(recs)

emb = model.encode(["The Matrix"])
print(emb.shape)

vec = model.encode("hello world")
print(len(vec), vec[:5])