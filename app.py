from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)


def init_model():
    movies = pd.read_csv("movies.csv")
    movies["title"] = movies["title"].str.replace(
        r"^(.*),\s*(The|A|An)\s*(\(\d{4}\))$", r"\2 \1 \3", regex=True
    )

    ratings = pd.read_csv("ratings.csv")
    rating_stats = (
        ratings.groupby("movieId")
        .agg(avg_rating=("rating", "mean"), num_ratings=("rating", "count"))
        .reset_index()
    )

    movies = movies.merge(rating_stats, on="movieId", how="left")
    movies["avg_rating"] = movies["avg_rating"].fillna(0).round(2)
    movies["num_ratings"] = movies["num_ratings"].fillna(0).astype(int)

    # Păstrăm filmele cu cel puțin 10 evaluări și eliminăm titlurile duplicate
    popular_movies = movies[movies["num_ratings"] >= 10].copy()
    popular_movies = popular_movies.drop_duplicates(subset=["title"])

    # 1. Matricea de rating-uri centrate pe utilizator (Adjusted Cosine)
    filtered_ratings = ratings[ratings["movieId"].isin(popular_movies["movieId"])].copy()
    user_means = filtered_ratings.groupby("userId")["rating"].transform("mean")
    filtered_ratings["rating_centered"] = filtered_ratings["rating"] - user_means

    movie_user_matrix = filtered_ratings.pivot(
        index="movieId", columns="userId", values="rating_centered"
    ).fillna(0)

    # Aliniem filmele exact în ordinea rândurilor din matrice
    movies_aligned = (
        popular_movies.set_index("movieId")
        .loc[movie_user_matrix.index]
        .reset_index()
    )

    sparse_matrix = csr_matrix(movie_user_matrix.values)
    binary_matrix = (movie_user_matrix.values != 0).astype(np.float32)

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
    knn.fit(sparse_matrix)

    # 2. Matricea TF-IDF pe genuri (Content-Based)
    genres_clean = movies_aligned["genres"].fillna("").str.replace("|", " ", regex=False)
    tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+(?:-\w+)?\b")
    genre_matrix = tfidf.fit_transform(genres_clean)

    title_to_idx = pd.Series(movies_aligned.index, index=movies_aligned["title"])
    return movies_aligned, sparse_matrix, binary_matrix, genre_matrix, knn, title_to_idx


(
    movies_aligned,
    sparse_matrix,
    binary_matrix,
    genre_matrix,
    knn,
    title_to_idx,
) = init_model()


def get_recommendations(title, min_votes=20, top_n=6, cf_weight=0.65, genre_weight=0.35):
    if title not in title_to_idx:
        return []

    movie_idx = int(title_to_idx[title])

    # Luăm mai mulți candidați din kNN și îi reordonăm după scorul hibrid
    n_candidates = min(len(movies_aligned), 150)
    distances, neighbor_indices = knn.kneighbors(
        sparse_matrix[movie_idx], n_neighbors=n_candidates
    )

    genre_sims = cosine_similarity(genre_matrix[movie_idx], genre_matrix).flatten()
    common_users = binary_matrix @ binary_matrix[movie_idx]

    candidates = []
    for dist, idx in zip(distances.flatten()[1:], neighbor_indices.flatten()[1:]):
        movie_info = movies_aligned.iloc[idx]

        if movie_info["num_ratings"] < min_votes:
            continue

        raw_cf_sim = max(0.0, 1.0 - float(dist))
        shrinkage = float(common_users[idx]) / (float(common_users[idx]) + 15.0)
        cf_sim = raw_cf_sim * shrinkage

        genre_sim = float(genre_sims[idx])
        hybrid_score = cf_weight * cf_sim + genre_weight * genre_sim

        candidates.append({
            "title": movie_info["title"],
            "genres": movie_info["genres"],
            "avg_rating": movie_info["avg_rating"],
            "num_ratings": int(movie_info["num_ratings"]),
            "similarity": round(hybrid_score * 100, 1),
        })

    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    return candidates[:top_n]


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    selected_movie = ""
    min_votes = 20
    error = None

    if request.method == "POST":
        selected_movie = request.form.get("movie_title", "").strip()
        min_votes = int(request.form.get("min_votes", 20))

        if selected_movie in title_to_idx:
            recommendations = get_recommendations(selected_movie, min_votes=min_votes)
            if not recommendations:
                error = "Nu s-au găsit recomandări cu acest număr minim de voturi. Scade pragul!"
        else:
            error = "Filmul nu a fost găsit (sau are sub 10 voturi). Alege unul din lista sugerată."

    all_titles = sorted(title_to_idx.index.tolist())
    return render_template(
        "index.html",
        titles=all_titles,
        recommendations=recommendations,
        selected_movie=selected_movie,
        min_votes=min_votes,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)