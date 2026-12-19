import json
import os

import altair as alt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

# artifacts/ is always looked up next to this file, so the app can be started from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MIN_SUPPORT = 50  # same candidate rule as in the notebook: at least 50 ratings
BEST_STYLE = "background-color: #2e7d32; color: white; font-weight: bold;"

# number formats of the tables (columns that are not in a table are ignored)
COLUMN_FORMATS = {
    "Year": st.column_config.NumberColumn(format="%d"),
    "Avg rating": st.column_config.NumberColumn(format="%.2f"),
    "Predicted rating": st.column_config.NumberColumn(format="%.2f"),
    "ALS predicted rating": st.column_config.NumberColumn(format="%.2f"),
    "Weighted rating": st.column_config.NumberColumn(format="%.2f"),
    "CF score": st.column_config.NumberColumn(format="%.3f"),
    "Content score": st.column_config.NumberColumn(format="%.3f"),
    "Similarity": st.column_config.NumberColumn(format="%.3f"),
}
MODELS = ["Popularity Baseline", "Item-Based CF", "ALS (Matrix Factorization)",
          "Content-Based (TF-IDF)", "Hybrid (Bonus)"]
# every file the app needs, with the columns it reads from it
REQUIRED_COLUMNS = {
    "rating_distribution.csv": ["rating", "count"],
    "genre_counts.csv": ["genre", "count"],
    "most_rated_movies.csv": ["display_title", "genres", "num_ratings", "avg_rating"],
    "ratings_over_time.csv": ["month", "count"],
    "model_comparison.csv": ["Model", "RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10", "Train time (s)"],
    "scalability.csv": ["fraction", "rows", "preprocessing_sec", "popularity_sec", "item_cf_sec", "als_sec", "total_sec"],
    "format_comparison.csv": ["format", "size_mb", "query_time_sec"],
    "popular_movies.csv": ["movieId", "score"],
    "movies.parquet": ["movieId", "display_title", "genres", "year", "avg_rating", "num_ratings"],
    "user_ratings.parquet": ["userId", "movieId", "rating"],
    "user_recs.parquet": ["model", "userId", "rank", "movieId", "score"],
    "cf_neighbors.parquet": ["movieId", "neighborId", "similarity"],
    "content_neighbors.parquet": ["movieId", "neighborId", "similarity"],
    "als_user_factors.parquet": ["id", "features"],
    "als_item_factors.parquet": ["id", "features"],
}
REQUIRED_FILES = ["kpis.json", "takeaway.json"] + list(REQUIRED_COLUMNS)

st.set_page_config(page_title="MovieLens 1M Recommender", page_icon="🎬", layout="wide")

missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(ARTIFACTS_DIR, f))]
if missing:
    st.title("🎬 MovieLens 1M Recommender")
    st.warning("The `artifacts/` folder is missing or incomplete, so there is nothing to show yet.\n\n"
               "Run `RECOMMENDATION_SYSTEM_PROJECT.ipynb` from top to bottom first (it creates `artifacts/`), "
               "put the folder next to `app.py`, then start this app again.")
    st.caption("Missing files: " + ", ".join(missing))
    st.stop()


# ------------------------------------------------------------------ loading
def path(name):
    return os.path.join(ARTIFACTS_DIR, name)


@st.cache_data
def find_missing_columns():
    # reads only the headers, not the data
    problems = []
    for name, columns in REQUIRED_COLUMNS.items():
        found = pq.read_schema(path(name)).names if name.endswith(".parquet") else pd.read_csv(path(name), nrows=0).columns
        problems += [f"{name}: {c}" for c in columns if c not in found]
    return problems


missing_columns = find_missing_columns()
if missing_columns:
    st.error("Some files in `artifacts/` are from an older run. Run the notebook again and replace the whole folder.\n\n"
             "Missing columns: " + ", ".join(missing_columns))
    st.stop()


@st.cache_data
def load_csv(name):
    return pd.read_csv(path(name))


@st.cache_data
def load_parquet(name):
    return pd.read_parquet(path(name))


@st.cache_data
def load_json(name):
    with open(path(name), encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_als_factors():
    users = load_parquet("als_user_factors.parquet")
    items = load_parquet("als_item_factors.parquet")
    user_vectors = dict(zip(users["id"], users["features"].map(np.array)))
    item_vectors = dict(zip(items["id"], items["features"].map(np.array)))
    return user_vectors, item_vectors


@st.cache_resource
def load_user_ratings():
    ratings = load_parquet("user_ratings.parquet")
    return {user: group for user, group in ratings.groupby("userId")}


kpis = load_json("kpis.json")
takeaway = load_json("takeaway.json")
movies = load_parquet("movies.parquet").set_index("movieId")
popular = load_csv("popular_movies.csv")
user_recs = load_parquet("user_recs.parquet")
cf_neighbors = load_parquet("cf_neighbors.parquet")
content_neighbors = load_parquet("content_neighbors.parquet")
ratings_by_user = load_user_ratings()
user_vectors, item_vectors = load_als_factors()

known_users = sorted(ratings_by_user.keys())
most_active_user = max(ratings_by_user, key=lambda u: len(ratings_by_user[u]))
new_user_id = max(known_users) + 1


# ------------------------------------------------------------------ helpers
def show_table(df):
    st.dataframe(df, hide_index=True, width="stretch", column_config=COLUMN_FORMATS)


def add_movie_info(df, score_name):
    out = df.join(movies[["display_title", "genres", "year", "avg_rating", "num_ratings"]], on="movieId")
    out = out.rename(columns={"display_title": "Movie", "genres": "Genres", "year": "Year",
                              "avg_rating": "Avg rating", "num_ratings": "# ratings", "score": score_name})
    out.insert(0, "#", range(1, len(out) + 1))
    return out[["#", "Movie", "Genres", "Year", "Avg rating", "# ratings", score_name]]


def popularity_list(watched, top_n):
    recs = popular[~popular["movieId"].isin(watched)].head(top_n)
    return add_movie_info(recs[["movieId", "score"]], "Weighted rating")


def precomputed_list(model, user_id, watched, top_n):
    recs = user_recs[(user_recs["model"] == model) & (user_recs["userId"] == user_id)]
    recs = recs.sort_values("rank").head(top_n)
    if recs.empty:
        # e.g. all ratings are equal, or the liked movies have no similar unseen movies
        st.info(f"{model} has no personal recommendations for this user (not enough liked movies "
                "with similar unseen ones), so the **Popularity Baseline** is shown instead.")
        return popularity_list(watched, top_n)
    score_names = {"Item-Based CF": "CF score", "ALS (Matrix Factorization)": "Predicted rating",
                   "Content-Based (TF-IDF)": "Content score", "Popularity Baseline": "Weighted rating"}
    return add_movie_info(recs[["movieId", "score"]], score_names[model])


def hybrid_list(user_id, seed_id, watched, top_n):
    # stage 1: content-based candidates of the seed movie, minus watched movies
    candidates = content_neighbors[content_neighbors["movieId"] == seed_id]["neighborId"]
    candidates = [m for m in candidates
                  if m not in watched and m in item_vectors and movies.at[m, "num_ratings"] >= MIN_SUPPORT]
    # stage 2: re-rank by the ALS predicted rating of this user
    user_vec = user_vectors.get(user_id)
    if user_vec is None or not candidates:
        return None
    scores = [(m, float(np.dot(user_vec, item_vectors[m]))) for m in candidates]
    scores.sort(key=lambda x: x[1], reverse=True)
    recs = pd.DataFrame(scores[:top_n], columns=["movieId", "score"])
    recs["score"] = recs["score"].clip(1, 5)
    return add_movie_info(recs, "ALS predicted rating")


def similar_movies(neighbors, seed_id, top_n=10):
    sims = neighbors[neighbors["movieId"] == seed_id].sort_values("similarity", ascending=False, kind="stable").head(top_n)
    out = sims[["neighborId", "similarity"]].rename(columns={"neighborId": "movieId"})
    out = out.join(movies[["display_title", "genres"]], on="movieId")
    return out.rename(columns={"display_title": "Movie", "genres": "Genres", "similarity": "Similarity"})[
        ["Movie", "Genres", "Similarity"]]


def set_user(value):
    st.session_state["user_id"] = value


# ------------------------------------------------------------------ sidebar
st.sidebar.header("🎛️ Recommender settings")
if "user_id" not in st.session_state:
    st.session_state["user_id"] = int(most_active_user)

user_id = st.sidebar.number_input("User ID", min_value=1, step=1, key="user_id",
                                  help=f"Known users: {known_users[0]} – {known_users[-1]}. Any other ID is a new user.")
col_a, col_b = st.sidebar.columns(2)
col_a.button("Active user", on_click=set_user, args=(int(most_active_user),), width="stretch",
             help="The user with the most ratings")
col_b.button("New user", on_click=set_user, args=(int(new_user_id),), width="stretch",
             help="An ID with no ratings (cold start)")

model_name = st.sidebar.selectbox("Model", MODELS, index=2)
movie_options = movies.sort_values("display_title")
seed_titles = movie_options["display_title"].tolist()
default_seed = seed_titles.index("Toy Story (1995)") if "Toy Story (1995)" in seed_titles else 0
seed_title = st.sidebar.selectbox("Seed movie", seed_titles, index=default_seed)
seed_id = int(movie_options.index[movie_options["display_title"] == seed_title][0])
if model_name == "Hybrid (Bonus)":
    st.sidebar.caption("The Hybrid model starts from this movie. It also controls the “Movies similar to…” section.")
else:
    st.sidebar.caption(f"Not used by {model_name}. It only controls the “Movies similar to…” section.")
top_n = st.sidebar.slider("Top-N", min_value=5, max_value=20, value=10)
st.sidebar.divider()
st.sidebar.caption("All results are precomputed with PySpark in the notebook, so the app answers instantly.")

# ------------------------------------------------------------------ header
st.title("🎬 Movie Recommendation System with Apache Spark")
st.caption("MovieLens 1M · PySpark DataFrames · Spark MLlib · Parquet · Streamlit")

tab_overview, tab_recs, tab_compare, tab_perf = st.tabs(
    ["📊 Overview & Insights", "🍿 Movie Recommender", "🏆 Model Comparison", "⚡ Performance & Scalability"])

# ------------------------------------------------------------------ tab 1: overview
with tab_overview:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ratings", f"{kpis['num_ratings'] / 1e6:.2f}M", border=True,
              help=f"Exactly {kpis['num_ratings']:,} ratings")
    c2.metric("Users", f"{kpis['num_users']:,}", border=True)
    c3.metric("Movies", f"{kpis['num_movies']:,}", border=True,
              help=f"{kpis['num_movies_rated']:,} of them have at least one rating")
    c4.metric("Avg rating", f"{kpis['avg_rating']:.2f}", border=True, help="Average of all ratings (1–5 stars)")
    c5.metric("Sparsity", f"{kpis['sparsity_pct']:.1f}%", border=True,
              help="Share of the user × movie matrix that is empty")

    left, right = st.columns(2)
    with left:
        st.subheader("Rating distribution")
        dist = load_csv("rating_distribution.csv")
        chart = alt.Chart(dist).mark_bar(color="#4C72B0").encode(
            x=alt.X("rating:O", title="Stars", axis=alt.Axis(labelAngle=0)), y=alt.Y("count:Q", title="Number of ratings"),
            tooltip=["rating", "count"])
        st.altair_chart(chart)
    with right:
        st.subheader("Movies per genre")
        genres = load_csv("genre_counts.csv")
        chart = alt.Chart(genres).mark_bar(color="#2A9D8F").encode(
            x=alt.X("count:Q", title="Number of movies"), y=alt.Y("genre:N", sort="-x", title=None),
            tooltip=["genre", "count"])
        st.altair_chart(chart)

    st.subheader("Ratings over time")
    over_time = load_csv("ratings_over_time.csv")
    chart = alt.Chart(over_time).mark_area(line=True, opacity=0.3).encode(
        x=alt.X("month:T", title="Month"), y=alt.Y("count:Q", title="Ratings"), tooltip=["month", "count"])
    st.altair_chart(chart)
    st.caption("Most ratings were given in 2000, when MovieLens 1M users joined the site.")

    st.subheader("Most-rated movies")
    most_rated = load_csv("most_rated_movies.csv").rename(columns={
        "display_title": "Movie", "genres": "Genres", "num_ratings": "# ratings", "avg_rating": "Avg rating"})
    show_table(most_rated[["Movie", "Genres", "# ratings", "Avg rating"]])

# ------------------------------------------------------------------ tab 2: recommender
with tab_recs:
    user_id = int(user_id)
    is_new_user = user_id not in ratings_by_user

    if is_new_user:
        st.info(f"User {user_id} has no ratings (cold start), so every model falls back to the "
                "**Popularity Baseline**: the best-rated popular movies.")
        st.subheader(f"Top {top_n} for a new user")
        show_table(popularity_list(set(), top_n))
    else:
        history = ratings_by_user[user_id]
        watched = set(history["movieId"])
        fav = (history[history["rating"] >= 4].join(movies["genres"], on="movieId")["genres"]
               .str.split("|").explode().value_counts())

        m1, m2, m3 = st.columns(3)
        m1.metric("Movies rated", len(history), border=True)
        m2.metric("Avg rating given", f"{history['rating'].mean():.2f}", border=True)
        m3.metric("Favourite genre", fav.index[0] if len(fav) else "–", border=True)

        st.subheader(f"{model_name}: top {top_n} for user {user_id}")
        if model_name == "Hybrid (Bonus)":
            st.caption(f"Stage 1: 50 movies most similar to **{seed_title}** (content-based) → remove watched and rarely rated → "
                       "Stage 2: re-rank by the user's ALS predicted rating.")
            result = hybrid_list(user_id, seed_id, watched, top_n)
            if result is None or result.empty:
                st.warning("No candidates left for this seed movie (already watched, or fewer than "
                           f"{MIN_SUPPORT} ratings). Try another seed.")
            else:
                show_table(result)
        elif model_name == "Popularity Baseline":
            show_table(popularity_list(watched, top_n))
        else:
            show_table(precomputed_list(model_name, user_id, watched, top_n))
        st.caption("Movies the user has already rated are never recommended.")

        with st.expander(f"Movies user {user_id} rated highest"):
            top_hist = history.sort_values("rating", ascending=False).head(15)
            top_hist = top_hist.join(movies[["display_title", "genres"]], on="movieId")
            show_table(top_hist.rename(columns={"display_title": "Movie", "genres": "Genres", "rating": "Rating"})[
                ["Movie", "Genres", "Rating"]])

    st.divider()
    st.subheader(f"Movies similar to “{seed_title}”")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Content-based** (TF-IDF on title, genres, decade)")
        show_table(similar_movies(content_neighbors, seed_id))
    with s2:
        st.markdown("**Item-based CF** (users who liked it also liked)")
        cf_table = similar_movies(cf_neighbors, seed_id)
        if cf_table.empty:
            st.info("Not enough co-ratings for this movie.")
        else:
            show_table(cf_table)

# ------------------------------------------------------------------ tab 3: comparison
with tab_compare:
    comparison = load_csv("model_comparison.csv")
    st.subheader("Same 80/20 split · same metrics · K = 10")
    st.caption(f"A test movie is relevant if the user rated it ≥ {takeaway['relevance_threshold']:.0f} stars. "
               "RMSE/MAE: lower is better. Precision/Recall/NDCG@10: higher is better.")
    styled = (comparison.style
              .highlight_min(subset=["RMSE", "MAE"], props=BEST_STYLE)
              .highlight_max(subset=["Precision@10", "Recall@10", "NDCG@10"], props=BEST_STYLE)
              .format({"RMSE": "{:.4f}", "MAE": "{:.4f}", "Precision@10": "{:.4f}", "Recall@10": "{:.4f}",
                       "NDCG@10": "{:.4f}", "Train time (s)": "{:.1f}"}))
    st.dataframe(styled, hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Ranking quality @10**")
        ranking = comparison.melt(id_vars="Model", value_vars=["Precision@10", "Recall@10", "NDCG@10"],
                                  var_name="Metric", value_name="Value")
        chart = alt.Chart(ranking).mark_bar().encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N", y=alt.Y("Value:Q"),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".4f")])
        st.altair_chart(chart)
    with right:
        st.markdown("**Rating error**")
        errors = comparison.melt(id_vars="Model", value_vars=["RMSE", "MAE"], var_name="Metric", value_name="Value")
        chart = alt.Chart(errors).mark_bar().encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N", y=alt.Y("Value:Q"),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".4f")])
        st.altair_chart(chart)

    st.success(f"**Best ranking model (NDCG@10): {takeaway['best_ranking_model']}**\n\n{takeaway['reason']}")
    st.info(f"**Best rating prediction (RMSE): {takeaway['best_rating_model']}**\n\n"
            f"{takeaway.get('rating_reason', '')} {takeaway.get('note', '')}")

    with st.expander("How the models and metrics work"):
        st.markdown("""
- **Popularity Baseline** – same list for everyone, sorted by a weighted rating (needs ≥ 50 ratings). The reference point.
- **Item-Based CF** – cosine similarity between movies from users' mean-centered ratings (Spark self-join, ≥ 20 common raters, top-40 neighbours).
- **ALS** – Spark MLlib matrix factorization; predicts a rating from user and movie latent factors.
- **Content-Based** – TF-IDF vectors of title + genres + decade (Spark ML pipeline with CountVectorizer + IDF), cosine similarity between movies, then movies similar to what the user liked.
- **Precision@10** – share of the 10 recommendations that are relevant. **Recall@10** – share of the user's relevant test movies found in the top 10. **NDCG@10** – like precision but rewards hits at the top of the list.
""")
    if os.path.exists(path("als_tuning.csv")):
        with st.expander("ALS tuning (validation split of the training data)"):
            st.dataframe(load_csv("als_tuning.csv"), hide_index=True, width="stretch")

# ------------------------------------------------------------------ tab 4: performance
with tab_perf:
    scal = load_csv("scalability.csv")
    st.subheader("Processing time vs data size")
    steps = {"preprocessing_sec": "Preprocessing", "popularity_sec": "Popularity", "item_cf_sec": "Item-CF similarity",
             "als_sec": "ALS training", "total_sec": "Total"}
    long_scal = scal.melt(id_vars=["fraction", "rows"], value_vars=list(steps), var_name="Step", value_name="Seconds")
    long_scal["Step"] = long_scal["Step"].map(steps)
    chart = alt.Chart(long_scal).mark_line(point=True).encode(
        x=alt.X("rows:Q", title="Number of ratings"), y=alt.Y("Seconds:Q"), color="Step:N",
        tooltip=["fraction", "rows", "Step", "Seconds"])
    st.altair_chart(chart)
    st.dataframe(scal.rename(columns={"fraction": "Sample", "rows": "Rows", **steps}),
                 hide_index=True, width="stretch")

    st.caption("Content-Based is not in this test: its TF-IDF step depends on the size of the movie catalog, "
               "which is fixed, not on the number of ratings.")

    st.subheader("Raw text vs Parquet")
    fmt = load_csv("format_comparison.csv")
    f1, f2 = st.columns(2)
    with f1:
        chart = alt.Chart(fmt).mark_bar().encode(
            x=alt.X("format:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("size_mb:Q", title="Size on disk (MB)"),
            color=alt.Color("format:N", legend=None), tooltip=["format", "size_mb"])
        st.altair_chart(chart)
    with f2:
        chart = alt.Chart(fmt).mark_bar().encode(
            x=alt.X("format:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("query_time_sec:Q", title="Read + aggregate time (s)"),
            color=alt.Color("format:N", legend=None), tooltip=["format", "query_time_sec"])
        st.altair_chart(chart)
    st.caption("Parquet is columnar and compressed: smaller on disk, typed schema, and Spark reads only needed columns.")
