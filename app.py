from flask import Flask, render_template, request
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import ast

# flask app
app = Flask(__name__)

# Load your dataset
df = pd.read_csv('clustered_df.csv')

# Clean up artists: convert "['Artist1', 'Artist2']" -> "Artist1, Artist2"
def parse_artists(artists_str):
    try:
        artists_list = ast.literal_eval(artists_str)
        return ", ".join(artists_list)
    except Exception:
        return str(artists_str)

df['artists'] = df['artists'].apply(parse_artists)

numerical_features = [
    "valence", "danceability", "energy", "tempo",
    "acousticness", "liveness", "speechiness", "instrumentalness"
]

# Normalize features (MinMaxScaler) for fair mood-based comparison
# (tempo is 0-220, others are 0-1, so we must normalize before cosine similarity for mood matching)
scaler = MinMaxScaler()
df_scaled = df.copy()
df_scaled[numerical_features] = scaler.fit_transform(df[numerical_features])

# ─────────────────────────────────────────────
# MOOD PROFILES (all values in normalized 0-1 scale)
# Features: valence, danceability, energy, tempo,
#           acousticness, liveness, speechiness, instrumentalness
# ─────────────────────────────────────────────
MOOD_PROFILES = {
    "romantic":     [0.75, 0.50, 0.35, 0.30, 0.65, 0.10, 0.05, 0.10],
    "sad":          [0.15, 0.30, 0.25, 0.25, 0.65, 0.10, 0.05, 0.15],
    "happy":        [0.85, 0.80, 0.80, 0.65, 0.15, 0.20, 0.10, 0.05],
    "energetic":    [0.70, 0.75, 0.95, 0.85, 0.05, 0.30, 0.12, 0.08],
    "chill":        [0.55, 0.50, 0.30, 0.30, 0.65, 0.10, 0.04, 0.25],
    "dance":        [0.70, 0.92, 0.82, 0.72, 0.10, 0.20, 0.10, 0.05],
    "party":        [0.78, 0.88, 0.88, 0.72, 0.08, 0.30, 0.15, 0.04],
    "acoustic":     [0.55, 0.42, 0.28, 0.30, 0.92, 0.12, 0.05, 0.20],
    "instrumental": [0.50, 0.50, 0.50, 0.50, 0.45, 0.15, 0.03, 0.88],
    "rap":          [0.55, 0.78, 0.75, 0.62, 0.10, 0.15, 0.28, 0.02],
    "workout":      [0.68, 0.78, 0.95, 0.88, 0.05, 0.22, 0.10, 0.08],
    "relaxing":     [0.52, 0.42, 0.22, 0.28, 0.72, 0.08, 0.04, 0.32],
    "melancholy":   [0.22, 0.35, 0.32, 0.32, 0.58, 0.12, 0.05, 0.18],
    "love":         [0.78, 0.55, 0.45, 0.38, 0.52, 0.10, 0.06, 0.08],
    "upbeat":       [0.82, 0.78, 0.82, 0.68, 0.15, 0.22, 0.10, 0.05],
    "classical":    [0.42, 0.32, 0.28, 0.35, 0.88, 0.10, 0.03, 0.78],
    "jazz":         [0.55, 0.55, 0.40, 0.42, 0.70, 0.18, 0.05, 0.45],
    "blues":        [0.35, 0.45, 0.45, 0.40, 0.60, 0.18, 0.05, 0.15],
    "focus":        [0.48, 0.42, 0.35, 0.38, 0.62, 0.08, 0.03, 0.55],
    "meditation":   [0.45, 0.32, 0.18, 0.22, 0.78, 0.06, 0.03, 0.48],
}

# Aliases map common terms to the canonical mood key
MOOD_ALIASES = {
    "romance": "romantic",
    "love songs": "romantic",
    "slow songs": "romantic",
    "heartbreak": "sad",
    "emotional": "sad",
    "depressing": "sad",
    "cheerful": "happy",
    "joyful": "happy",
    "fun": "happy",
    "exercise": "workout",
    "gym": "workout",
    "running": "workout",
    "sleep": "relaxing",
    "lofi": "chill",
    "lo-fi": "chill",
    "study": "focus",
    "concentration": "focus",
    "hip hop": "rap",
    "hiphop": "rap",
    "hip-hop": "rap",
    "dancing": "dance",
    "club": "party",
    "piano": "classical",
    "orchestra": "classical",
    "guitar": "acoustic",
}

def get_mood_key(query):
    """Return canonical mood key if query matches any mood or alias, else None."""
    q = query.strip().lower()
    if q in MOOD_PROFILES:
        return q
    if q in MOOD_ALIASES:
        return MOOD_ALIASES[q]
    return None

def get_artist_matches(query, df):
    """Return rows where the artist column contains the query string (case-insensitive)."""
    return df[df['artists'].str.lower().str.contains(query.strip().lower(), na=False, regex=False)]

# ─────────────────────────────────────────────
# RECOMMENDATION FUNCTIONS
# ─────────────────────────────────────────────

def recommend_by_mood(mood_key, df_scaled, df_original, num_recommendations=10):
    """Recommend songs by matching a mood profile using cosine similarity on scaled features."""
    profile = np.array(MOOD_PROFILES[mood_key]).reshape(1, -1)
    features_matrix = df_scaled[numerical_features].values
    similarities = cosine_similarity(profile, features_matrix)[0]
    top_indices = np.argsort(similarities)[::-1][:num_recommendations]
    results = df_original.iloc[top_indices][["name", "year", "artists", "popularity"]].copy()
    results["match_score"] = (similarities[top_indices] * 100).astype(int)
    return results

def recommend_by_artist(artist_query, df_original, num_recommendations=10):
    """Recommend songs by a given artist, sorted by popularity."""
    matches = get_artist_matches(artist_query, df_original)
    if matches.empty:
        return matches
    results = matches.sort_values("popularity", ascending=False).head(num_recommendations)
    return results[["name", "year", "artists", "popularity"]]

def recommend_by_song(song_name, df_original, df_scaled, num_recommendations=10):
    """Recommend songs similar to a given song using cosine similarity."""
    matched = df_original[df_original["name"].str.lower() == song_name.strip().lower()]
    if matched.empty:
        raise ValueError(f"Song '{song_name}' not found in dataset.")

    song_cluster = matched["Cluster"].values[0]
    same_cluster_orig = df_original[df_original["Cluster"] == song_cluster].reset_index(drop=True)
    same_cluster_scaled = df_scaled[df_original["Cluster"] == song_cluster].reset_index(drop=True)

    song_pos = same_cluster_orig[
        same_cluster_orig["name"].str.lower() == song_name.strip().lower()
    ].index[0]

    cluster_features = same_cluster_scaled[numerical_features].values
    similarity = cosine_similarity(cluster_features, cluster_features)
    similar_indices = np.argsort(similarity[song_pos])[::-1]
    similar_indices = [i for i in similar_indices if i != song_pos][:num_recommendations]

    recommendations = same_cluster_orig.iloc[similar_indices][["name", "year", "artists", "popularity"]]
    return recommendations

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    songs = sorted(df["name"].dropna().unique().tolist())
    moods = sorted(MOOD_PROFILES.keys())
    return render_template('index.html', songs=songs, moods=moods)

@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    recommendations = []
    error = None
    query = ""
    search_type = None
    songs = sorted(df["name"].dropna().unique().tolist())
    moods = sorted(MOOD_PROFILES.keys())

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        try:
            mood_key = get_mood_key(query)
            artist_matches = get_artist_matches(query, df)

            if mood_key:
                # ── MOOD SEARCH ──
                search_type = "mood"
                results = recommend_by_mood(mood_key, df_scaled, df, num_recommendations=10)
                recommendations = results.to_dict(orient="records")

            elif not artist_matches.empty and len(artist_matches) >= 2:
                # ── ARTIST SEARCH ── (only if multiple songs found, to avoid false positives)
                search_type = "artist"
                results = recommend_by_artist(query, df, num_recommendations=10)
                recommendations = results.to_dict(orient="records")

            else:
                # ── SONG NAME SEARCH ──
                search_type = "song"
                results = recommend_by_song(query, df, df_scaled, num_recommendations=10)
                recommendations = results.to_dict(orient="records")

        except ValueError as e:
            error = str(e)
        except Exception as e:
            error = f"An unexpected error occurred: {str(e)}"

    return render_template(
        "index.html",
        recommendations=recommendations,
        error=error,
        query=query,
        search_type=search_type,
        songs=songs,
        moods=moods,
    )

if __name__ == "__main__":
    app.run(debug=True)
