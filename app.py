from flask import Flask, render_template, request
import pandas as pd
from scipy.sparse import csr_matrix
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

    # Filtrăm filmele populare și eliminăm eventualele titluri duplicate pentru a evita erorile de indexare
    popular_movies = movies[movies["num_ratings"] >= 10].copy()
    popular_movies = popular_movies.drop_duplicates(subset=["title"])
    
    filtered_ratings = ratings[ratings["movieId"].isin(popular_movies["movieId"])].copy()
    user_means = filtered_ratings.groupby("userId")["rating"].transform("mean")
    filtered_ratings["rating_centered"] = (filtered_ratings["rating"] - user_means)

    movie_user_matrix = filtered_ratings.pivot(index="movieId", columns="userId", values="rating_centered").fillna(0)

    sparse_matrix = csr_matrix(movie_user_matrix.values)

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=15, n_jobs=-1)
    knn.fit(sparse_matrix)

    movie_ids = movie_user_matrix.index.tolist()
    movies_indexed = popular_movies.set_index("movieId")
    
    # Acum indexul este unic garantat
    title_to_id = pd.Series(popular_movies["movieId"].values, index=popular_movies["title"])

    return movies_indexed, movie_user_matrix, sparse_matrix, knn, movie_ids, title_to_id

(
    movies_indexed,
    movie_user_matrix,
    sparse_matrix,
    knn,
    movie_ids,
    title_to_id,
) = init_model()

def get_recommendations(title, min_votes=20, top_n=6):
    if title not in title_to_id:
        return []

    movie_id = title_to_id[title]
    
    # Verificăm dacă movieId-ul există în matricea curentă (în caz că a fost eliminat la duplicate)
    if movie_id not in movie_ids:
        return []

    matrix_idx = movie_ids.index(movie_id)

    distances, neighbor_indices = knn.kneighbors(sparse_matrix[matrix_idx], n_neighbors=50)

    results = []

    for dist, idx in zip(distances.flatten()[1:], neighbor_indices.flatten()[1:]):
        rec_movie_id = movie_ids[idx]
        if rec_movie_id not in movies_indexed.index:
            continue
            
        movie_info = movies_indexed.loc[rec_movie_id]

        if movie_info["num_ratings"] >= min_votes:
            similarity_pct = max(0.0, round((1 - dist) * 100, 1))
            results.append({
                "title": movie_info["title"],
                "genres": movie_info["genres"],
                "avg_rating": movie_info["avg_rating"],
                "num_ratings": movie_info["num_ratings"],
                "similarity": similarity_pct,
            })
        if len(results) >= top_n:
            break
    return results

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    selected_movie = ""
    min_votes = 20
    error = None

    if request.method == "POST":
        selected_movie = request.form.get("movie_title", "").strip()
        min_votes = int(request.form.get("min_votes", 20))

        if selected_movie in title_to_id:
            recommendations = get_recommendations(selected_movie, min_votes=min_votes)
            if not recommendations:
                error = "Nu s-au găsit recomandări cu acest număr minim de voturi. Scade pragul!"
        else:
            error = "Filmul nu a fost găsit (sau are sub 10 voturi). Alege unul din lista sugerată."

    all_titles = sorted(title_to_id.index.tolist())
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