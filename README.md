

# 🎵 Music Recommendation System

**A smart, mood-aware music recommendation web app powered by a Spotify dataset and machine learning.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)



---

## 📖 Overview

The **Music Recommendation System** is a Flask-based web application that delivers personalized song suggestions using a pre-clustered Spotify dataset. It supports three intelligent search modes:

| Search Mode | How it Works |
|---|---|
| 🎭 **Mood-based** | Matches a mood (e.g. *"chill"*, *"energetic"*) to a hand-crafted audio feature profile using **cosine similarity** |
| 🎤 **Artist-based** | Retrieves the most popular tracks by any artist in the dataset |
| 🎵 **Song-based** | Finds songs acoustically similar to a given track within the same **K-Means cluster** |

Users simply type a song name, an artist, or a mood into the search bar — the system automatically detects the intent and returns the 10 best matches.

---

## ✨ Features

- 🔍 **Intelligent Search** — Auto-detects whether you typed a mood, artist, or song name
- 🎭 **20+ Mood Profiles** — Romantic, sad, happy, energetic, chill, dance, party, acoustic, instrumental, rap, workout, relaxing, melancholy, love, upbeat, classical, jazz, blues, focus, meditation
- 🤖 **Cosine Similarity Engine** — All audio feature matching uses normalized cosine similarity for accurate results
- 🗂️ **Cluster-Aware Recommendations** — Song-to-song search operates within K-Means clusters for better precision
- 🏷️ **Mood Quick-Tags** — One-click mood buttons for instant exploration
- 🔤 **Autocomplete** — Search input autocompletes from the full song catalog
- 🌗 **Dark Mode UI** — Sleek, responsive dark-theme interface built with Bootstrap 5

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.8+, Flask 3.x |
| **ML / Data** | scikit-learn (K-Means, cosine similarity, MinMaxScaler), NumPy, Pandas |
| **Dataset** | Spotify audio features dataset (pre-clustered, ~170k tracks) |
| **Frontend** | Jinja2 templates, Bootstrap 5, Vanilla CSS, Inter (Google Fonts) |

---

## 📁 Folder Structure

```
music-recommendation-system/
│
├── app.py                               # Flask application — routes, ML logic, mood profiles
├── clustered_df.csv                     # Pre-clustered Spotify dataset with audio features
├── requirements.txt                     # Python dependencies (pinned versions)
├── music_recommendation_analysis.ipynb  # EDA & K-Means clustering notebook
│
└── templates/
    └── index.html                       # Jinja2 HTML template (search UI + results)
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.8 or higher**
- `pip` package manager

### 1. Clone the repository

```bash
git clone https://github.com/your-username/music-recommendation-system.git
cd music-recommendation-system
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Open your browser and navigate to **[http://127.0.0.1:5000](http://127.0.0.1:5000)**.

---

## 🎮 Usage

| Action | Example Input |
|---|---|
| Search by **mood** | `romantic`, `chill`, `energetic`, `sad` |
| Search by **mood alias** | `lofi`, `gym`, `heartbreak`, `study` |
| Search by **artist** | `Drake`, `Ed Sheeran`, `Coldplay` |
| Search by **song name** | `Shape of You`, `Blinding Lights` |

> **Tip:** Click any mood tag below the search bar to explore moods instantly without typing.

---

## 🧠 How the Recommendation Engine Works

### 1. Mood Matching
Each of the 20 supported moods maps to a carefully tuned **8-dimensional audio feature vector**:

```
[valence, danceability, energy, tempo, acousticness, liveness, speechiness, instrumentalness]
```

All features are normalized with `MinMaxScaler` to `[0, 1]` before computing **cosine similarity** against every track in the dataset.

### 2. Artist Matching
A case-insensitive substring search finds all tracks by an artist, then returns the top results sorted by **Spotify popularity score**.

### 3. Song Matching
The target song's **K-Means cluster** is identified first. Cosine similarity is then computed only within that cluster — reducing the search space and improving the relevance of results.

---

## 📊 Dataset

The dataset (`clustered_df.csv`) is derived from the [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) on Kaggle. It contains approximately **170,000 tracks** enriched with:

- **Audio features:** `valence`, `danceability`, `energy`, `tempo`, `acousticness`, `liveness`, `speechiness`, `instrumentalness`
- **Metadata:** `name`, `artists`, `year`, `popularity`
- **Pre-computed labels:** `Cluster` (K-Means)

> **Note:** The dataset file (`clustered_df.csv`, ~900 KB) is included in this repository as it is required to run the application.

---

## 🌐 Environment Variables

This project runs **entirely offline** — no API keys or external services are required.

If you extend the project to integrate the live Spotify API, create a `.env` file in the project root with the following variables (already excluded via `.gitignore`):

```env
SPOTIFY_CLIENT_ID=your_client_id_here
SPOTIFY_CLIENT_SECRET=your_client_secret_here
```

---

## 🔮 Potential Improvements

- [ ] Integrate the Spotify API to fetch real album art and 30-second audio previews
- [ ] Deploy to a cloud platform (Render, Railway, or Fly.io)
- [ ] Add user session history and persistent favorites
- [ ] Implement collaborative filtering for user-based recommendations
- [ ] Add genre-based filtering on top of mood matching
- [ ] Paginate results beyond the top 10

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---



Built with ❤️ using Python, Flask & scikit-learn &nbsp;·&nbsp; Powered by the Spotify Dataset


