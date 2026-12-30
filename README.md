# Spotify Vibe Finder

A Streamlit app that finds the "vibe" of a sound and recommends similar songs. Set five audio features
(or pick a preset) and a K-Means model assigns your settings to one of three vibes, then the closest songs
from about 90,000 Spotify tracks are recommended.

**Live app:** _(add your Streamlit link here after deploying)_

## What it does
- **Presets and sliders** for danceability, energy, valence, tempo and acousticness. The page updates as you move them.
- **Vibe card** naming the cluster your settings land in:
  - Dance Floor Groove: upbeat and danceable (salsa, dancehall, disco, house)
  - Cozy & Calm: soft and acoustic (ambient, new-age, classical)
  - Loud & Fast: high energy, low valence (metal, hardstyle, drum and bass)
- **Recommendation table** with popularity, a match score and a link to each song on Spotify. You can limit it
  to genres and exclude explicit songs.
- **Radar chart** comparing your settings with the vibe average, and a **2D map** (PCA) showing where you and the
  recommendations sit among the songs.

## How it works
1. The five features are standardized with the scaler saved during training.
2. A K-Means model (k = 3) assigns your settings to the nearest cluster center.
3. Songs in that cluster are ranked by Euclidean distance to your settings. Match = 100 / (1 + distance).

This is content-based filtering: it uses audio features only, not listening history, lyrics or language.
The full analysis is in [`Spotify.ipynb`](Spotify.ipynb) (also as [`Spotify.pdf`](Spotify.pdf)).

## Data
[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) by maharshipandya on Kaggle
(collected from Spotify's Web API). Licence: _(check the dataset page and add it here)_.
114,000 rows were reduced to 89,740 unique tracks by keeping the first row for each `track_id` and dropping one row with no name.

## Limitations
- There are no true "vibe" labels, so the cluster names are my interpretation. The elbow plot has no sharp bend, so k = 3 is a judgment call.
- Each song keeps only one genre label, so genre counts are uneven.
- 157 tracks have failed Spotify measurements (tempo, danceability and valence of 0). They are kept, and have a very small effect.
- Recommendations are restricted to the predicted cluster, so a song that is nearest in feature space but sits in a neighboring cluster is not shown.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The saved model was trained with scikit-learn 1.4.2, which needs Python 3.9 to 3.12.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `Spotify.ipynb` | Data cleaning, EDA, scaling, K-Means and the elbow method |
| `spotify_kmeans_model.pkl`, `spotify_scaler.pkl` | Saved model and scaler |
| `spotify.csv` | Dataset used by the app at runtime |
| `requirements.txt` | Dependencies (use Python 3.12 when deploying) |
