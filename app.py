import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# 1. Page configuration and styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Spotify Vibe Finder", page_icon="🎵", layout="wide")

st.markdown(
    """
    <style>
    html, body, .stMarkdown, h1, h2, h3 { font-family: 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif; }
    .stApp { background: linear-gradient(180deg, #1d3b2a 0%, #121212 420px); }
    section[data-testid="stSidebar"] { background: #000000; }
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .hero h1 { font-size: 3rem; font-weight: 800; margin-bottom: 0; letter-spacing: -1px; }
    .hero p { color: #b3b3b3; font-size: 1.05rem; margin-top: .3rem; }
    .vibe-card { border-radius: 18px; padding: 26px 30px; margin: 10px 0 18px 0; }
    .vibe-card .label { text-transform: uppercase; font-size: .75rem; letter-spacing: 2px; color: #d0d0d0; }
    .vibe-card h2 { font-size: 2rem; font-weight: 800; margin: 4px 0 8px 0; }
    .vibe-card p { color: #e0e0e0; margin: 0; }
    .stat { background: #181818; border-radius: 14px; padding: 16px; text-align: center; }
    .stat .num { font-size: 1.7rem; font-weight: 800; color: #1DB954; }
    .stat .cap { font-size: .8rem; color: #b3b3b3; text-transform: uppercase; letter-spacing: 1px; }
    .section-title { font-size: 1.4rem; font-weight: 800; margin: 28px 0 6px 0; }
    .stButton > button { border-radius: 500px; background: #1DB954; color: #000; font-weight: 700;
                         border: none; width: 100%; transition: transform .1s; }
    .stButton > button:hover { background: #1ed760; color: #000; transform: scale(1.03); }
    .mobile-hint { display: none; color: #b3b3b3; font-size: .9rem; margin-bottom: 8px; }
    @media (max-width: 640px) { .mobile-hint { display: block; } }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. Model, data and constants
# ---------------------------------------------------------------------------
# Full width: Streamlit >= 1.50 uses width="stretch"; older versions use use_container_width.
_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH = {"width": "stretch"} if _VERSION >= (1, 50) else {"use_container_width": True}

FEATURES = ["danceability", "energy", "valence", "tempo", "acousticness"]
LABELS = ["Danceability", "Energy", "Valence", "Tempo", "Acousticness"]

VIBES = {
    0: ("🪩", "Dance Floor Groove",
        "Upbeat, bouncy and easy to move to. Think salsa, dancehall, disco, funk and house: music for parties and good moods.",
        "#1DB954"),
    1: ("🌙", "Cozy & Calm",
        "Soft, quiet and acoustic. Think classical, ambient, jazz and lullaby-style songs: music for studying, winding down and sleep.",
        "#4FC3F7"),
    2: ("⚡", "Loud & Fast",
        "Big, fast and full of energy. Think metal, hardstyle, drum and bass and grunge: music for workouts and getting hyped.",
        "#FF6B35"),
}

# The app opens (and Reset returns) on the Party preset: its settings sit well inside one cluster,
# so the first screen shows a clear vibe with matching songs.
DEFAULTS = dict(danceability=0.80, energy=0.85, valence=0.80, tempo=124.0, acousticness=0.05)
PRESETS = {
    "🎉 Party": dict(danceability=0.80, energy=0.85, valence=0.80, tempo=124.0, acousticness=0.05),
    "📚 Study": dict(danceability=0.40, energy=0.25, valence=0.35, tempo=85.0, acousticness=0.80),
    "🏋️ Workout": dict(danceability=0.65, energy=0.95, valence=0.55, tempo=150.0, acousticness=0.02),
    "🌙 Chill": dict(danceability=0.55, energy=0.35, valence=0.45, tempo=95.0, acousticness=0.55),
}


@st.cache_resource
def load_assets():
    model = joblib.load("spotify_kmeans_model.pkl")
    scaler = joblib.load("spotify_scaler.pkl")
    return model, scaler


model, scaler = load_assets()


def scale(frame):
    """Scale a DataFrame holding the 5 features exactly as during training."""
    if hasattr(scaler, "feature_names_in_"):
        return scaler.transform(frame[FEATURES])
    return scaler.transform(frame[FEATURES].values)


@st.cache_resource
def load_catalog():
    """Load songs, de-duplicate like the notebook, scale them and tag each with its cluster."""
    df = pd.read_csv(
        "spotify.csv",
        usecols=["track_id", "artists", "track_name", "popularity", "explicit", "track_genre"] + FEATURES,
    )
    df = df.drop_duplicates(subset=["track_id"], keep="first").dropna().reset_index(drop=True)
    scaled = scale(df)
    df["cluster"] = model.predict(scaled)
    return df, scaled


catalog, scaled_catalog = load_catalog()


@st.cache_resource
def fit_pca():
    return PCA(n_components=2, random_state=42).fit(scaled_catalog)


pca = fit_pca()


@st.cache_data
def map_sample(n=4000):
    """A random sample of songs projected to 2D for the cluster map."""
    sample = catalog.sample(n, random_state=42)
    xy = pca.transform(scaled_catalog[sample.index])
    return pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1], "cluster": sample["cluster"].values,
        "text": (sample["track_name"] + " - " + sample["artists"]).values,
    })


def recommend(user_scaled, cluster_id, n, genres, allow_explicit):
    """Nearest songs (Euclidean distance on scaled features) inside the predicted cluster."""
    mask = catalog["cluster"] == cluster_id
    if genres:
        mask &= catalog["track_genre"].isin(genres)
    if not allow_explicit:
        mask &= ~catalog["explicit"].astype(bool)
    idx = np.flatnonzero(mask.values)
    if idx.size == 0:
        return None
    dist = np.linalg.norm(scaled_catalog[idx] - user_scaled, axis=1)
    # Take extra candidates, then drop repeats: the dataset lists some songs under several
    # track IDs (different albums or genres), which would otherwise appear twice.
    order = np.argsort(dist)[: n * 10]
    out = catalog.iloc[idx[order]].copy()
    out["dist"] = dist[order]
    out = out.drop_duplicates(subset=["track_name", "artists"]).head(n)
    out["match"] = (100 / (1 + out["dist"])).round(1)
    out["spotify"] = "https://open.spotify.com/track/" + out["track_id"]
    return out


def to_unit(values):
    """Put the 5 features on a 0-1 scale for the radar chart (tempo mapped from 50-200 BPM)."""
    v = dict(zip(FEATURES, values))
    v["tempo"] = float(np.clip((v["tempo"] - 50) / 150, 0, 1))
    return [v[f] for f in FEATURES]


# ---------------------------------------------------------------------------
# 3. Sidebar: presets, sliders and options
# ---------------------------------------------------------------------------
for key, val in DEFAULTS.items():
    st.session_state.setdefault(key, val)


def apply_values(values):
    st.session_state.update(values)


st.sidebar.markdown("## ⚡ Quick Start")
cols = st.sidebar.columns(2)
for i, (name, values) in enumerate(PRESETS.items()):
    cols[i % 2].button(name, on_click=apply_values, args=(values,), **STRETCH)
st.sidebar.button("↺ Reset", on_click=apply_values, args=(DEFAULTS,), **STRETCH)

st.sidebar.markdown("## 🎛️ Audio Features")
st.sidebar.slider("Danceability", 0.0, 1.0, key="danceability", help="How suitable a track is for dancing")
st.sidebar.slider("Energy", 0.0, 1.0, key="energy", help="Perceptual measure of intensity and activity")
st.sidebar.slider("Valence", 0.0, 1.0, key="valence", help="Musical positiveness (cheerful vs. sad)")
st.sidebar.slider("Tempo (BPM)", 50.0, 200.0, key="tempo", help="Estimated beats per minute")
st.sidebar.slider("Acousticness", 0.0, 1.0, key="acousticness", help="Confidence the track is acoustic")

st.sidebar.markdown("## 🎧 Recommendation Options")
n_recs = st.sidebar.slider("Number of songs", 5, 25, 10)
genres = st.sidebar.multiselect("Limit to genres (optional)", sorted(catalog["track_genre"].unique()))
allow_explicit = st.sidebar.toggle("Include explicit songs", value=True)

# ---------------------------------------------------------------------------
# 4. Prediction and recommendations (update live as sliders move)
# ---------------------------------------------------------------------------
user_values = [st.session_state[f] for f in FEATURES]
user_scaled = scale(pd.DataFrame([user_values], columns=FEATURES))
cluster_id = int(model.predict(user_scaled)[0])
emoji, vibe_name, vibe_desc, color = VIBES[cluster_id]
recs = recommend(user_scaled[0], cluster_id, n_recs, genres, allow_explicit)

# ---------------------------------------------------------------------------
# 5. Page content
# ---------------------------------------------------------------------------
st.markdown(
    """<div class="hero"><h1>🎵 Spotify Vibe Finder</h1>
    <p>Shape a sound with the sliders or pick a preset. A K-Means model finds its vibe, then the closest songs
    from about 90,000 Spotify tracks are recommended.</p>
    <p class="mobile-hint">👈 On a phone, tap the » arrow at the top left to open the presets and sliders.</p></div>""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""<div class="vibe-card" style="background: linear-gradient(135deg, {color}55 0%, #181818 75%);
    border-left: 6px solid {color};">
    <div class="label">Your vibe</div><h2>{emoji} {vibe_name}</h2><p>{vibe_desc}</p></div>""",
    unsafe_allow_html=True,
)

cluster_size = int((catalog["cluster"] == cluster_id).sum())
stats = [
    (f"{cluster_size:,}", "songs with this vibe"),
    (f"{recs['match'].max():.0f}%" if recs is not None else "-", "best match"),
    (f"{recs['popularity'].mean():.0f}" if recs is not None else "-", "avg popularity"),
    (f"{st.session_state['tempo']:.0f}", "your tempo (BPM)"),
]
for col, (num, cap) in zip(st.columns(4), stats):
    col.markdown(f'<div class="stat"><div class="num">{num}</div><div class="cap">{cap}</div></div>',
                 unsafe_allow_html=True)

# Recommendations table
st.markdown('<div class="section-title">🎶 Recommended Songs</div>', unsafe_allow_html=True)
if recs is None:
    st.info("No songs match those filters for this vibe. Try removing a genre or allowing explicit songs.")
else:
    st.dataframe(
        recs[["track_name", "artists", "track_genre", "popularity", "match", "spotify"]],
        hide_index=True,
        **STRETCH,
        height=min(35 * (len(recs) + 1) + 3, 600),
        column_config={
            "track_name": st.column_config.TextColumn("Track", width=230),
            "artists": st.column_config.TextColumn("Artist(s)", width=150),
            "track_genre": st.column_config.TextColumn("Genre", width=100),
            "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d", width=110),
            "match": st.column_config.ProgressColumn("Match (%)", min_value=0, max_value=100, format="%.0f", width=100),
            "spotify": st.column_config.LinkColumn("Listen", display_text="▶ Open", width=90),
        },
    )

# Charts
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(color="#FFFFFF", family="Segoe UI, system-ui, sans-serif"), margin=dict(l=30, r=30, t=40, b=30),
                   legend=dict(orientation="h", y=-0.12))

left, right = st.columns(2)

with left:
    st.markdown('<div class="section-title">🕸️ Your Profile vs. the Vibe</div>', unsafe_allow_html=True)
    cluster_avg = catalog.loc[catalog["cluster"] == cluster_id, FEATURES].mean().values
    radar = go.Figure()
    for name, vals, line, fill in [
        ("Vibe average", to_unit(cluster_avg), color,
         "rgba({},{},{},0.25)".format(*(int(color[i:i + 2], 16) for i in (1, 3, 5)))),
        ("Your settings", to_unit(user_values), "#FFFFFF", "rgba(255,255,255,0.15)"),
    ]:
        radar.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=LABELS + LABELS[:1], name=name,
                                        fill="toself", line=dict(color=line, width=2), fillcolor=fill))
    radar.update_layout(**PLOT_LAYOUT, height=420,
                        polar=dict(bgcolor="#181818",
                                   radialaxis=dict(range=[0, 1], showticklabels=False, gridcolor="#333"),
                                   angularaxis=dict(gridcolor="#333")))
    st.plotly_chart(radar, **STRETCH)
    st.caption("Tempo is shown on a 50-200 BPM scale so it fits alongside the other features.")

with right:
    st.markdown('<div class="section-title">🗺️ Where You Land</div>', unsafe_allow_html=True)
    zoom = st.session_state.get("zoom_map", True)  # the toggle sits under the chart
    pts = map_sample()
    uxy = pca.transform(user_scaled)
    cmap = go.Figure()
    for cid, (em, nm, _, c) in VIBES.items():
        sub = pts[pts["cluster"] == cid]
        cmap.add_trace(go.Scattergl(x=sub["x"], y=sub["y"], mode="markers", name=f"{em} {nm}",
                                    text=sub["text"], hovertemplate="%{text}<extra></extra>",
                                    marker=dict(size=4, color=c, opacity=0.35)))
    x_range = y_range = None
    if recs is not None:
        rxy = pca.transform(scaled_catalog[recs.index])
        cmap.add_trace(go.Scatter(x=rxy[:, 0], y=rxy[:, 1], mode="markers", name="Recommended",
                                  text=recs["track_name"] + " - " + recs["artists"],
                                  hovertemplate="%{text}<extra></extra>",
                                  marker=dict(size=11, color="#FFFFFF", line=dict(color="#000000", width=1.5))))
        if zoom:
            # Recommendations are the songs nearest to you, so they sit in a tiny spot: zoom around them.
            pad = max(1.6 * float(np.abs(rxy - uxy).max()), 0.35)
            x_range = [uxy[0, 0] - pad, uxy[0, 0] + pad]
            y_range = [uxy[0, 1] - pad, uxy[0, 1] + pad]
    cmap.add_trace(go.Scatter(x=uxy[:, 0], y=uxy[:, 1], mode="markers", name="You",
                              hovertemplate="Your settings<extra></extra>",
                              marker=dict(size=18, symbol="star", color="#FFD700", line=dict(color="#000", width=1))))
    cmap.update_layout(**PLOT_LAYOUT, height=420,
                       xaxis=dict(title="PCA 1", showgrid=False, zeroline=False, showticklabels=False, range=x_range),
                       yaxis=dict(title="PCA 2", showgrid=False, zeroline=False, showticklabels=False, range=y_range))
    st.plotly_chart(cmap, **STRETCH)
    st.toggle("🔍 Zoom in on my recommendations", value=True, key="zoom_map",
              help="Your recommendations are the songs closest to you, so on the full map they sit in a tiny spot. "
                   "Turn this off to see the whole map.")
    st.caption("A 2D projection (PCA) of 4,000 sampled songs. The star is you and the white dots are your "
               "recommendations (hover for names). Turn zoom off to see where they sit among all songs.")

# How it works
st.markdown('<div class="section-title">🧠 How It Works</div>', unsafe_allow_html=True)
with st.expander("The algorithm behind the recommendations"):
    st.markdown(
        """
1. **Scale.** The five features are standardized with the scaler from training, so tempo (~50-200)
   doesn't outweigh features on a 0-1 scale.
2. **Classify the vibe.** A **K-Means model (k = 3)** assigns your settings to the nearest of three cluster centers.
3. **Recommend.** Every song in the dataset is scaled and clustered the same way. Songs in your cluster
   (after the genre and explicit filters) are ranked by **Euclidean distance** to your settings, and the closest
   are shown. Match = 100 / (1 + distance).

This is *content-based filtering*: songs are matched on audio features only, not on listening history,
lyrics, language or release year.
"""
    )

st.markdown("<br><center style='color:#6a6a6a;font-size:.8rem'>Built with Streamlit · K-Means clustering · "
            "<a href='https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset' target='_blank' "
            "style='color:#6a6a6a'>Spotify Tracks Dataset (Kaggle)</a></center>", unsafe_allow_html=True)
