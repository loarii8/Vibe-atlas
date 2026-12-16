

from __future__ import annotations



import html
import base64

import random
import re

import time
from pathlib import Path



import gradio as gr

import numpy as np

import pandas as pd

import plotly.express as px
import plotly.graph_objects as go



from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity



from vibe_atlas.config import ATLAS_DIR

from vibe_atlas.data.load_text import load_processed_movies

from vibe_atlas.embeddings.cache import load_embedding_cache

from vibe_atlas.embeddings.text import BGEEmbedder

from vibe_atlas.search.text_search import search_movies





# ============================================================

# 1. INITIALIZE THE DATA AND ML ENGINE

# ============================================================



print("Loading Vibe Atlas...")



movies = load_processed_movies()

embeddings = load_embedding_cache(movies)

embedder = BGEEmbedder()



atlas_frame = pd.read_parquet(ATLAS_DIR / "atlas_map.parquet")



atlas_frame["cluster_name"] = atlas_frame["cluster"].apply(

    lambda value: f"Cluster {int(value) + 1:02d}"

)



TOTAL_MOVIES = len(movies)

TOTAL_CLUSTERS = atlas_frame["cluster"].nunique()



# Preserve the original dataframe order because the embedding

# matrix uses the same movie ordering.



embedding_matrix = np.asarray(embeddings, dtype=np.float32)



if embedding_matrix.shape[0] != TOTAL_MOVIES:

    raise ValueError(

        "Movie and embedding counts do not match. "

        "Rebuild or verify the embedding cache."

    )



# Map movie titles to their positions in the embedding matrix.



movie_positions = {}



for position, title in enumerate(movies["title"].astype(str)):

    movie_positions.setdefault(title, position)





# ============================================================

# 2. BUILD THE KEYWORD SEARCH BASELINE

# ============================================================



print("Preparing TF-IDF comparison engine...")



if "search_text" in movies.columns:

    documents = movies["search_text"].fillna("").astype(str)

else:

    documents = movies["overview"].fillna("").astype(str)



tfidf_vectorizer = TfidfVectorizer(

    stop_words="english",

    max_features=50000,

    ngram_range=(1, 2),

    min_df=1,

)



tfidf_matrix = tfidf_vectorizer.fit_transform(documents)



print("TF-IDF engine ready.")

print(f"Ready! {TOTAL_MOVIES:,} movies loaded.")

print(f"Loaded {len(atlas_frame):,} Atlas coordinates.")





# ============================================================

# 3. MOOD PRESETS

# ============================================================



MOODS = {

    "Melancholic": (

        "A deeply emotional story about loneliness, loss, "

        "memories and the beauty of sadness."

    ),

    "Dreamlike": (

        "A surreal, beautiful and mysterious journey "

        "through an imaginative world."

    ),

    "Mysterious": (

        "A suspenseful mystery filled with secrets, "

        "strange discoveries and unexpected revelations."

    ),

    "Nostalgic": (

        "A warm story about childhood, memories, "

        "friendship and the passage of time."

    ),

    "Hopeful": (

        "An inspiring story about overcoming difficulties, "

        "finding purpose and discovering hope."

    ),

    "Dark": (

        "A psychological thriller with a dark atmosphere, "

        "complex characters and moral ambiguity."

    ),

}



SURPRISE_PROMPTS = [

    "A lonely person searching for meaning in a vast and beautiful world.",

    "A mysterious town where nothing is quite what it seems.",

    "A beautiful story about friendship, memories and growing up.",

    "A futuristic world where technology changes what it means to be human.",

    "A tense psychological mystery with unexpected twists.",

    "An emotional journey about love, loss and second chances.",

    "A strange dreamlike adventure that challenges reality.",

    "A quiet film about ordinary people experiencing extraordinary moments.",

]





# ============================================================

# 4. MOVIE HELPERS

# ============================================================



def get_year(movie):



    release_date = str(movie.get("release_date", ""))



    if len(release_date) >= 4:

        return release_date[:4]



    return "Unknown"





def get_genres(movie):



    genres = movie.get("genres", "")



    if isinstance(genres, (list, tuple)):

        return ", ".join(str(item) for item in genres)



    if pd.isna(genres):

        return "Not available"



    return str(genres)





def movie_record(movie, score=None):



    return {

        "id": movie.get("id"),

        "title": str(movie.get("title", "Unknown")),

        "overview": str(movie.get("overview", "")),

        "year": get_year(movie),

        "genres": get_genres(movie),

        "score": float(score) if score is not None else 0.0,

    }





# ============================================================
# LOCAL MOVIE POSTERS
# ============================================================

# Add licensed/permission-cleared poster files to:
#   <project root>/assets/posters/
# Name each file after the movie title, for example:
#   The Grand Budapest Hotel.jpg
#   Spirited Away.webp
# A file named id-<movie-id>.jpg also works.

PROJECT_ROOT = Path(__file__).resolve().parents[3]
POSTER_DIR = PROJECT_ROOT / "assets" / "posters"
POSTER_DIR.mkdir(parents=True, exist_ok=True)
POSTER_EXTENSIONS = (".webp", ".jpg", ".jpeg", ".png")
_POSTER_CACHE = {}


def poster_slug(value):
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value


def poster_data_uri(movie):
    title = str(movie.get("title", "Unknown"))
    movie_id = movie.get("id")
    safe_title = re.sub(r'[\\/:*?"<>|]+', "-", title).strip()
    candidates = [poster_slug(title), safe_title]
    if movie_id is not None and not pd.isna(movie_id):
        candidates.insert(0, f"id-{movie_id}")
        candidates.append(str(movie_id))

    for stem in candidates:
        for extension in POSTER_EXTENSIONS:
            path = POSTER_DIR / f"{stem}{extension}"
            if path.is_file():
                cache_key = str(path.resolve())
                if cache_key not in _POSTER_CACHE:
                    mime = {
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".png": "image/png",
                        ".webp": "image/webp",
                    }[extension]
                    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                    _POSTER_CACHE[cache_key] = f"data:{mime};base64,{encoded}"
                return _POSTER_CACHE[cache_key]
    return None


def poster_markup(movie, rank=0, extra_class=""):
    title = html.escape(str(movie.get("title", "Untitled")))
    year = html.escape(str(movie.get("year") or get_year(movie)))
    image_uri = poster_data_uri(movie)
    classes = f"poster-art poster-{int(rank) % 5} {extra_class}".strip()
    if image_uri:
        return (
            f'<div class="{classes} has-real-poster">'
            f'<img src="{image_uri}" alt="Poster for {title}" loading="lazy">'
            f'<span class="poster-image-shade"></span>'
            f'<span class="poster-image-caption">{title}</span>'
            f'</div>'
        )

    initials = "".join(word[0].upper() for word in str(movie.get("title", "")).split() if word)[:3]
    return f"""
    <div class="{classes} poster-placeholder">
        <div class="poster-grain"></div>
        <div class="poster-orbit orbit-one"></div>
        <div class="poster-orbit orbit-two"></div>
        <div class="poster-number">VIBE ATLAS / {int(rank) + 1:02d}</div>
        <div class="poster-initials">{html.escape(initials or 'VA')}</div>
        <div class="poster-title">{title}</div>
        <div class="poster-year">{year}</div>
    </div>
    """



# ============================================================

# 5. SEMANTIC SEARCH

# ============================================================



def semantic_search(query, number_of_results=10):



    if not query or not query.strip():

        return []



    results = search_movies(

        query=query,

        frame=movies,

        embeddings=embeddings,

        embedder=embedder,

        top_k=int(number_of_results),

    )



    found = []



    for _, movie in results.iterrows():



        found.append(

            movie_record(

                movie,

                movie.get("score", 0),

            )

        )



    return found





# ============================================================

# 6. KEYWORD SEARCH

# ============================================================



def keyword_search(query, number_of_results=10):



    if not query or not query.strip():

        return []



    query_vector = tfidf_vectorizer.transform([query])



    scores = cosine_similarity(

        query_vector,

        tfidf_matrix,

    ).ravel()



    top_positions = np.argsort(scores)[::-1][

        :int(number_of_results)

    ]



    found = []



    for position in top_positions:



        movie = movies.iloc[int(position)]



        found.append(

            movie_record(

                movie,

                scores[position],

            )

        )



    return found





# ============================================================

# 7. CINEMATIC MOVIE CARDS

# ============================================================



def render_movie_cards(results):



    if not results:

        return """

        <div class="empty-state">

            <div class="empty-symbol">✦</div>

            <h2>Your next discovery starts here.</h2>

            <p>Describe a feeling, atmosphere or story above.</p>

        </div>

        """



    cards = []



    for rank, movie in enumerate(results, start=1):



        title = html.escape(movie["title"])

        overview = html.escape(movie["overview"])

        year = html.escape(movie["year"])

        genres = html.escape(movie["genres"])



        initials = "".join(

            word[0].upper()

            for word in movie["title"].split()

            if word

        )[:3]



        score = movie["score"]



        cards.append(f"""

        <article class="movie-card">



            {poster_markup(movie, rank)}



            <div class="movie-information">



                <div class="card-top">

                    <span class="rank">MATCH {rank:02}</span>

                    <span class="score">{score:.3f}</span>

                </div>



                <h3>{title}</h3>



                <div class="movie-meta">{year} · {genres}</div>



                <p>{overview}</p>



                <div class="card-footer">

                    SEMANTIC MATCH

                </div>



            </div>

        </article>

        """)



    return f"""

    <div class="results-heading">

        <div>

            <h2>Your discoveries</h2>

            <p>Ranked by semantic similarity.</p>

        </div>

        <span class="results-count">{len(results)} RESULTS</span>

    </div>



    <div class="movie-grid">

        {"".join(cards)}

    </div>

    """





# ============================================================

# 8. MOVIE DETAILS AND NEAREST NEIGHBORS

# ============================================================



def find_movie(title):



    matches = movies[

        movies["title"].astype(str) == str(title)

    ]



    if matches.empty:

        return None



    return matches.iloc[0]





def render_movie_details(title):



    movie = find_movie(title)



    if movie is None:

        return """

        <div class="empty-state">

            Select a movie to inspect its details.

        </div>

        """



    record = movie_record(movie)



    overview = html.escape(record["overview"])

    safe_title = html.escape(record["title"])

    genres = html.escape(record["genres"])



    return f"""

    <div class="detail-panel">



        <div class="detail-eyebrow">MOVIE PROFILE</div>



        <h2>{safe_title}</h2>



        <div class="detail-meta">

            {record["year"]} · {genres}

        </div>



        <div class="detail-divider"></div>



        <h3>Overview</h3>



        <p>{overview}</p>



        <div class="detail-divider"></div>



        <div class="detail-eyebrow">SEMANTIC NEIGHBORS</div>



        <p>

            These are movies with nearby embedding representations.

            They are not necessarily sequels or films with the same plot.

        </p>



    </div>

    """





def find_neighbors(title, count=6):



    position = movie_positions.get(str(title))



    if position is None:

        return []



    query_vector = embedding_matrix[position]



    similarities = embedding_matrix @ query_vector



    similarities[position] = -1



    nearest = np.argsort(similarities)[::-1][:count]



    results = []



    for index in nearest:



        movie = movies.iloc[int(index)]



        results.append(

            movie_record(

                movie,

                similarities[index],

            )

        )



    return results





def render_neighbors(title):



    neighbors = find_neighbors(title)



    if not neighbors:

        return """

        <div class="empty-state">

            No neighboring movies found.

        </div>

        """



    cards = []



    for movie in neighbors:



        cards.append(f"""

        <div class="neighbor-card">

            <div>

                <strong>{html.escape(movie["title"])}</strong>

                <div class="movie-meta">

                    {html.escape(movie["year"])}

                </div>

            </div>

            <span class="score">{movie["score"]:.3f}</span>

        </div>

        """)



    return f"""

    <div class="neighbor-list">

        {"".join(cards)}

    </div>

    """





def show_movie(title):



    return (

        render_movie_details(title),

        render_neighbors(title),

    )





# ============================================================
# 9. ATLAS — SIMPLE MOVIE MAP
# ============================================================

def build_cluster_profiles():
    """Make short, automatically generated descriptions for each group."""
    profiles = {}
    feature_names = np.asarray(tfidf_vectorizer.get_feature_names_out())
    ignored = {
        "movie", "movies", "film", "films", "story", "years",
        "year", "new", "one", "two", "three", "life", "time",
    }

    for cluster_id in sorted(atlas_frame["cluster"].unique()):
        group = atlas_frame[atlas_frame["cluster"] == cluster_id]
        positions = [
            movie_positions[title]
            for title in group["title"].astype(str)
            if title in movie_positions
        ]

        words = []
        if positions:
            average = np.asarray(tfidf_matrix[positions].mean(axis=0)).ravel()
            for index in np.argsort(average)[::-1]:
                word = str(feature_names[index])
                if word in ignored or len(word) < 3:
                    continue
                if word not in words:
                    words.append(word)
                if len(words) == 3:
                    break

        profiles[int(cluster_id)] = {
            "name": ", ".join(words) if words else "Mixed topics",
            "count": len(group),
            "examples": group["title"].astype(str).head(3).tolist(),
        }

    return profiles


CLUSTER_PROFILES = build_cluster_profiles()
atlas_frame["cluster_name"] = atlas_frame["cluster"].apply(
    lambda value: f"Group {int(value) + 1}"
)
atlas_frame["cluster_topic"] = atlas_frame["cluster"].map(
    lambda value: CLUSTER_PROFILES[int(value)]["name"]
)
atlas_frame["cluster_choice"] = atlas_frame["cluster"].apply(
    lambda value: f"Group {int(value) + 1}: {CLUSTER_PROFILES[int(value)]['name']}"
)

CLUSTER_CHOICES = [
    "All movies",
    *[
        f"Group {cluster_id + 1}: {profile['name']}"
        for cluster_id, profile in sorted(CLUSTER_PROFILES.items())
    ],
]


def selected_cluster_id(choice):
    if not choice or choice == "All movies":
        return None
    try:
        return int(choice.split(":", 1)[0].replace("Group", "").strip()) - 1
    except (ValueError, IndexError):
        return None


def build_atlas_plot(choice="All movies"):
    """Build the movie map: hover shows only the title; clicks are handled by the HTML chart."""
    frame = atlas_frame.copy().reset_index(drop=True)
    cluster_id = selected_cluster_id(choice)

    if cluster_id is not None:
        frame = frame[frame["cluster"] == cluster_id].copy().reset_index(drop=True)

    # One scatter trace keeps click indexes predictable for Gradio.
    palette = [
        "#174C3A", "#39765B", "#6F987B", "#A6B99A",
        "#C28B52", "#567D68", "#8DAD91", "#315E49",
        "#B6A27A", "#76947C", "#426B53", "#D0B98D",
    ]
    cluster_ids = sorted(atlas_frame["cluster"].unique())
    color_by_cluster = {
        int(value): palette[index % len(palette)]
        for index, value in enumerate(cluster_ids)
    }
    point_colors = [color_by_cluster[int(value)] for value in frame["cluster"]]

    fig = go.Figure(
        go.Scattergl(
            x=frame["x"],
            y=frame["y"],
            mode="markers",
            customdata=frame[["title"]].fillna("Unknown title").astype(str).to_numpy(),
            marker={
                "size": 7 if cluster_id is not None else 5.5,
                "color": point_colors,
                "opacity": 0.84 if cluster_id is not None else 0.76,
                "line": {"width": 0},
            },
            hovertemplate=(
                "<b>%{customdata[0]}</b>"
                "<br><span style='color:#b9a5ff'>Click to inspect this movie</span>"
                "<extra></extra>"
            ),
            name="Movies",
        )
    )

    # Add a compact legend with one marker for each movie group.
    if cluster_id is None:
        for value in cluster_ids:
            label = CLUSTER_PROFILES[int(value)]["name"]
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker={"size": 8, "color": color_by_cluster[int(value)]},
                    name=f"Group {int(value) + 1}: {label}",
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#F5F1E7",
        plot_bgcolor="#F5F1E7",
        height=620,
        autosize=True,
        margin={"l": 18, "r": 18, "t": 18, "b": 18},
        showlegend=(cluster_id is None),
        legend={
            "title": {"text": "MOVIE GROUPS"},
            "orientation": "h",
            "y": -0.16,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 9, "color": "#244638"},
            "bgcolor": "rgba(245,241,231,0.94)",
        },
        font={"family": "Inter, Arial, sans-serif", "color": "#173D30", "size": 11},
        hovermode="closest",
        hoverlabel={
            "bgcolor": "#FFFCF4",
            "bordercolor": "#47765C",
            "font": {"family": "Inter, Arial, sans-serif", "size": 13, "color": "#173D30"},
            "align": "left",
            "namelength": 42,
        },
        dragmode="pan",
        uirevision="vibe-atlas-map",
    )
    fig.update_xaxes(showticklabels=False, showgrid=True,
                     gridcolor="rgba(150,190,200,0.10)", zeroline=False, title=None)
    fig.update_yaxes(showticklabels=False, showgrid=True,
                     gridcolor="rgba(150,190,200,0.10)", zeroline=False, title=None,
                     scaleanchor="x", scaleratio=1)
    return fig


def inspect_atlas_point(evt: gr.SelectData, choice="All movies"):
    """Open the selected movie's full explanation after a map click."""
    try:
        point_index = evt.index
        if isinstance(point_index, (tuple, list)):
            point_index = point_index[-1]
        point_index = int(point_index)

        frame = atlas_frame.copy().reset_index(drop=True)
        cluster_id = selected_cluster_id(choice)
        if cluster_id is not None:
            frame = frame[frame["cluster"] == cluster_id].copy().reset_index(drop=True)

        if point_index < 0 or point_index >= len(frame):
            raise IndexError("Selected point is outside the current map.")

        title = str(frame.iloc[point_index]["title"])
        return inspect_atlas_movie(title)
    except Exception:
        empty = (
            "<div class='atlas-simple-info'>"
            "Click directly on a movie dot to open its description and similar movies."
            "</div>"
        )
        return empty, ""


def render_atlas_group(choice="All movies"):
    cluster_id = selected_cluster_id(choice)
    if cluster_id is None:
        group_count = len(CLUSTER_PROFILES)
        return f"""
        <div class="atlas-simple-info">
            <div class="atlas-info-number">{TOTAL_MOVIES:,}</div>
            <div><strong>All movies are showing</strong>
            <p>The computer has sorted the movies into {group_count} groups.
            Choose one group above to focus on it.</p></div>
        </div>
        """

    profile = CLUSTER_PROFILES.get(cluster_id)
    if profile is None:
        return "<div class='atlas-simple-info'>Group not found.</div>"

    examples = " · ".join(html.escape(title) for title in profile["examples"])
    return f"""
    <div class="atlas-simple-info">
        <div class="atlas-info-number">{profile['count']:,}</div>
        <div>
            <strong>Movies in this group</strong>
            <p><b>Common words:</b> {html.escape(profile['name'])}</p>
            <p><b>Example movies:</b> {examples or 'No examples available'}</p>
        </div>
    </div>
    """


def render_atlas_chart_html(choice="All movies"):
    """Create an HTML host for a real Plotly.js chart with click support."""
    figure_json = build_atlas_plot(choice).to_json()
    encoded = base64.b64encode(figure_json.encode("utf-8")).decode("ascii")
    return f"""
    <div class="atlas-chart-shell">
      <div class="atlas-chart-toolbar" aria-label="Map controls">
        <span class="atlas-toolbar-label">MAP CONTROLS</span>
        <button type="button" data-atlas-action="pan" class="atlas-tool active">↖ Pan</button>
        <button type="button" data-atlas-action="zoom" class="atlas-tool">＋ Zoom</button>
        <button type="button" data-atlas-action="reset" class="atlas-tool">↺ Reset view</button>
        <button type="button" data-atlas-action="download" class="atlas-tool">↓ Download</button>
        <span class="atlas-toolbar-hint">Scroll to zoom · Drag to move · Click a dot to inspect</span>
      </div>
      <div id="atlas-plot-root" data-figure-b64="{encoded}" role="img" aria-label="Interactive movie map"></div>
    </div>
    """


ATLAS_CHART_JS = r"""
(async () => {
  const host = element;
  if (!host || host.dataset.atlasJsReady === "1") return;
  host.dataset.atlasJsReady = "1";

  const loadPlotly = () => new Promise((resolve, reject) => {
    if (window.Plotly) return resolve(window.Plotly);
    const existing = document.querySelector('script[data-vibe-plotly="1"]');
    if (existing) {
      existing.addEventListener('load', () => resolve(window.Plotly), { once: true });
      existing.addEventListener('error', reject, { once: true });
      return;
    }
    const script = document.createElement('script');
    script.src = 'https://cdn.plot.ly/plotly-2.35.2.min.js';
    script.dataset.vibePlotly = '1';
    script.onload = () => resolve(window.Plotly);
    script.onerror = () => reject(new Error('Could not load Plotly.js'));
    document.head.appendChild(script);
  });

  const decodeFigure = encoded => {
    const binary = atob(encoded);
    const bytes = Uint8Array.from(binary, ch => ch.charCodeAt(0));
    return JSON.parse(new TextDecoder().decode(bytes));
  };

  let lastFigure = '';
  let plotlyPromise;
  const drawChart = async () => {
    const chart = host.querySelector('#atlas-plot-root');
    if (!chart || !chart.dataset.figureB64 || chart.dataset.figureB64 === lastFigure) return;
    try {
      plotlyPromise ||= loadPlotly();
      const Plotly = await plotlyPromise;
      const figure = decodeFigure(chart.dataset.figureB64);
      await Plotly.react(chart, figure.data, figure.layout, {
        responsive: true, displayModeBar: true, displaylogo: false,
        scrollZoom: true, doubleClick: 'reset',
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        toImageButtonOptions: { format: 'png', filename: 'vibe-atlas-map', width: 1600, height: 1000, scale: 2 }
      });
      lastFigure = chart.dataset.figureB64;
      if (chart.removeAllListeners) chart.removeAllListeners('plotly_click');
      chart.on('plotly_click', event => {
        const point = event?.points?.[0];
        const raw = point?.customdata;
        const title = Array.isArray(raw) ? raw[0] : raw;
        if (!title) return;
        const wrapper = document.querySelector('#atlas-selected-movie');
        const field = wrapper?.querySelector('input, textarea');
        if (!field) return;
        const proto = field.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
        Object.getOwnPropertyDescriptor(proto, 'value').set.call(field, String(title));
        field.dispatchEvent(new Event('input', { bubbles: true }));
        field.dispatchEvent(new Event('change', { bubbles: true }));
      });
    } catch (error) {
      console.error('Vibe Atlas chart error:', error);
      chart.innerHTML = '<div class="atlas-chart-error">The map could not load. Check your internet connection and refresh.</div>';
    }
  };

  const setMode = mode => {
    const chart = host.querySelector('#atlas-plot-root');
    if (!chart || !window.Plotly || !chart.data) return;
    window.Plotly.relayout(chart, { dragmode: mode });
    host.querySelectorAll('[data-atlas-action="pan"], [data-atlas-action="zoom"]').forEach(button => {
      button.classList.toggle('active', button.dataset.atlasAction === mode);
    });
  };

  host.addEventListener('click', event => {
    const button = event.target.closest('[data-atlas-action]');
    if (!button) return;
    const chart = host.querySelector('#atlas-plot-root');
    if (!chart || !window.Plotly) return;
    const action = button.dataset.atlasAction;
    if (action === 'pan' || action === 'zoom') setMode(action);
    if (action === 'reset') window.Plotly.relayout(chart, { 'xaxis.autorange': true, 'yaxis.autorange': true, dragmode: 'pan' });
    if (action === 'download') window.Plotly.downloadImage(chart, { format: 'png', filename: 'vibe-atlas-map', width: 1600, height: 1000, scale: 2 });
  });

  new MutationObserver(() => drawChart()).observe(host, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-figure-b64'] });
  await drawChart();
})();
"""


def update_atlas_explorer(choice):
    return render_atlas_chart_html(choice), render_atlas_group(choice)


def inspect_atlas_movie(title):
    if not title:
        empty = "<div class='atlas-simple-info'>Choose a movie to see similar movies.</div>"
        return empty, empty

    movie = find_movie(title)
    if movie is None:
        empty = "<div class='atlas-simple-info'>Movie not found.</div>"
        return empty, empty

    record = movie_record(movie)
    detail = f"""
    <div class="atlas-simple-info atlas-movie-info atlas-movie-profile">
        {poster_markup(movie, 0, "atlas-detail-poster")}
        <div class="atlas-movie-copy">
            <span class="poster-kicker">NOW EXPLORING</span>
            <strong>{html.escape(record['title'])}</strong>
            <p>{html.escape(record['year'])} · {html.escape(record['genres'])}</p>
            <p>{html.escape(record['overview'])}</p>
        </div>
    </div>
    """

    neighbors = find_neighbors(title, 6)
    if neighbors:
        rows = "".join(
            f"<div class='atlas-simple-neighbor'><span>{i}. {html.escape(item['title'])}</span><small>{item['score']:.2f} similarity</small></div>"
            for i, item in enumerate(neighbors, 1)
        )
    else:
        rows = "<p>No similar movies found.</p>"

    neighbor_html = f"""
    <div class="atlas-simple-info">
        <strong>Movies with similar descriptions</strong>
        <p>These movies have similar text-based representations. They are not necessarily sequels or the same genre.</p>
        {rows}
    </div>
    """
    return detail, neighbor_html


# 10. INTELLIGENCE LAB

# ============================================================



def compare_searches(query, number_of_results):



    if not query or not query.strip():



        return (

            "<div class='empty-state'>Enter a query to compare both search engines.</div>",

            "<div class='empty-state'>Waiting for a comparison.</div>",

        )



    amount = int(number_of_results)



    start = time.perf_counter()

    semantic_results = semantic_search(query, amount)

    semantic_time = (time.perf_counter() - start) * 1000



    start = time.perf_counter()

    keyword_results = keyword_search(query, amount)

    keyword_time = (time.perf_counter() - start) * 1000



    semantic_titles = [

        item["title"] for item in semantic_results

    ]



    keyword_titles = [

        item["title"] for item in keyword_results

    ]



    semantic_set = set(semantic_titles)

    keyword_set = set(keyword_titles)



    intersection = semantic_set & keyword_set

    union = semantic_set | keyword_set



    overlap = (

        len(intersection) / len(union) * 100

        if union else 0

    )



    rows = []



    for rank, movie in enumerate(semantic_results, start=1):



        title = html.escape(movie["title"])



        rows.append(f"""

        <div class="comparison-row">

            <span class="comparison-rank">{rank}</span>

            <span>{title}</span>

            <span class="comparison-score">

                {movie["score"]:.3f}

            </span>

        </div>

        """)



    semantic_html = f"""

    <div class="comparison-panel">

        <div class="lab-eyebrow">BGE SEMANTIC SEARCH</div>

        <h2>Meaning-based retrieval</h2>



        <div class="metric-large">{semantic_time:.2f} ms</div>

        <div class="movie-meta">Measured search execution time</div>



        <div class="comparison-list">

            {"".join(rows)}

        </div>

    </div>

    """



    keyword_rows = []



    for rank, movie in enumerate(keyword_results, start=1):



        keyword_rows.append(f"""

        <div class="comparison-row">

            <span class="comparison-rank">{rank}</span>

            <span>{html.escape(movie["title"])}</span>

            <span class="comparison-score">

                {movie["score"]:.3f}

            </span>

        </div>

        """)



    keyword_html = f"""

    <div class="comparison-panel">

        <div class="lab-eyebrow">TF-IDF KEYWORD SEARCH</div>

        <h2>Term-based retrieval</h2>



        <div class="metric-large">{keyword_time:.2f} ms</div>

        <div class="movie-meta">Measured search execution time</div>



        <div class="comparison-list">

            {"".join(keyword_rows)}

        </div>

    </div>

    """



    summary_html = f"""

    <div class="lab-summary">



        <div class="lab-stat">

            <span>TOP-K OVERLAP</span>

            <strong>{overlap:.1f}%</strong>

        </div>



        <div class="lab-stat">

            <span>SHARED RESULTS</span>

            <strong>{len(intersection)}</strong>

        </div>



        <div class="lab-stat">

            <span>BGE RESULTS</span>

            <strong>{len(semantic_results)}</strong>

        </div>



        <div class="lab-stat">

            <span>TF-IDF RESULTS</span>

            <strong>{len(keyword_results)}</strong>

        </div>



    </div>



    <div class="research-note">

        <strong>How to interpret this experiment</strong>

        <p>

            Top-K overlap measures how many movies appear in both

            result sets relative to their combined unique results.

            It does not measure which engine is more relevant.

        </p>

        <p>

            Latency is measured locally and can vary with CPU load,

            caching and model initialization. The first semantic

            search may include additional initialization overhead.

        </p>

        <p>

            Recall@K and MRR require relevance judgments or a labeled

            evaluation dataset. They should not be calculated from

            search scores alone.

        </p>

    </div>

    """



    return (

        semantic_html + keyword_html,

        summary_html,

    )





# ============================================================

# 11. COLLECTION

# ============================================================



def render_watchlist(saved):



    if not saved:



        return """

        <div class="empty-state">

            <div class="empty-symbol">♡</div>

            <h2>Your collection is waiting.</h2>

            <p>Discover movies and save your favorites.</p>

        </div>

        """



    cards = []



    for rank, movie in enumerate(saved, start=1):



        title = html.escape(movie["title"])

        overview = html.escape(movie["overview"])

        year = html.escape(movie["year"])



        cards.append(f"""

        <article class="movie-card">



            {poster_markup(movie, rank)}



            <div class="movie-information">

                <div class="card-top">

                    <span class="rank">SAVED MOVIE</span>

                    <span class="score">{movie["score"]:.3f}</span>

                </div>

                <h3>{title}</h3>

                <p>{overview}</p>

            </div>



        </article>

        """)



    return f'<div class="movie-grid">{"".join(cards)}</div>'





def render_insights(query="", results=None, saved=None):



    results = results or []

    saved = saved or []



    safe_query = html.escape(

        query or "Waiting for your next search."

    )



    if results:

        top_match = html.escape(results[0]["title"])

        top_score = f'{results[0]["score"]:.3f}'

    else:

        top_match = "No discoveries yet"

        top_score = "—"



    return f"""

    <div class="insight-card">

        <div class="insight-label">ATLAS PULSE</div>

        <div class="insight-value">{TOTAL_MOVIES:,}</div>

        <div class="insight-caption">Movies indexed</div>

    </div>



    <div class="insight-card">

        <div class="insight-label">SEMANTIC SPACE</div>

        <div class="insight-value">{TOTAL_CLUSTERS}</div>

        <div class="insight-caption">Movie clusters</div>

    </div>



    <div class="insight-card">

        <div class="insight-label">YOUR COLLECTION</div>

        <div class="insight-value">{len(saved)}</div>

        <div class="insight-caption">Saved discoveries</div>

    </div>



    <div class="insight-card">

        <div class="insight-label">LATEST SEARCH</div>

        <div class="insight-description">{safe_query}</div>

        <div class="insight-caption">{len(results)} results found</div>

    </div>



    <div class="insight-card">

        <div class="insight-label">TOP MATCH</div>

        <div class="insight-description">{top_match}</div>

        <div class="insight-value">{top_score}</div>

        <div class="insight-caption">Similarity score</div>

    </div>



    <div class="right-footer">

        VIBE ATLAS<br>

        SEMANTIC DISCOVERY ENGINE

    </div>

    """





def discover_movies(query, number_of_results, saved):



    results = semantic_search(query, number_of_results)



    return (

        render_movie_cards(results),

        results,

        render_insights(query, results, saved),

    )





def save_top_match(results, saved):



    saved = list(saved or [])



    if not results:

        return (

            render_watchlist(saved),

            saved,

            render_insights(saved=saved),

        )



    movie = results[0]



    if not any(item["title"] == movie["title"] for item in saved):

        saved.append(movie)



    return (

        render_watchlist(saved),

        saved,

        render_insights(results=results, saved=saved),

    )





def clear_watchlist():



    return (

        render_watchlist([]),

        [],

        render_insights(),

    )





# ============================================================

# 12. NAVIGATION

# ============================================================



PAGE_NAMES = [

    "discover",

    "atlas",

    "collection",

    "intelligence",

    "about",

]





def navigate_to(page):
    return tuple(
        gr.update(visible=(name == page))
        for name in PAGE_NAMES
    )





# ============================================================

# 13. CINEMATIC DESIGN

# ============================================================



CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700;800&display=swap');

:root {

    --background: #090a11;

    --panel: #11131e;

    --panel-hover: #191d2b;

    --border: #292d40;

    --muted: #9298aa;

    --text: #f5f2ff;

    --purple: #9878ff;

    --purple-light: #c1aaff;

}



.gradio-container {

    background: var(--background) !important;

    color: var(--text) !important;

    max-width: 100% !important;

}



#dashboard {

    gap: 15px;

    align-items: stretch;

    flex-wrap: nowrap;

}



#sidebar {

    background: #10121d;

    border: 1px solid var(--border);

    border-radius: 18px;

    padding: 20px 13px;

    min-height: 88vh;

}



#main-content {

    min-width: 0;

    padding: 8px 5px;

}



#right-panel {

    background: #10121d;

    border: 1px solid var(--border);

    border-radius: 18px;

    padding: 17px 13px;

    min-height: 88vh;

}



#brand {

    padding: 10px 5px 28px;

}



#brand h1 {

    font-size: 25px;

    letter-spacing: -1.5px;

    font-weight: 900;

    margin: 0;

    color: white;

}



#brand span {

    color: var(--purple-light);

}



#brand p {

    color: var(--muted);

    font-size: 9px;

    letter-spacing: 1.5px;

    margin-top: 7px;

}



.nav-button button {

    width: 100%;

    justify-content: flex-start !important;

    text-align: left !important;

    background: transparent !important;

    border: 1px solid transparent !important;

    color: #b1b5c6 !important;

    border-radius: 10px !important;

    margin: 3px 0;

    transition: 0.2s ease;

}



.nav-button button:hover {

    background: #252039 !important;

    border-color: #4a3b79 !important;

    color: white !important;

}



#sidebar-note {

    border-top: 1px solid var(--border);

    margin-top: 25px;

    padding-top: 17px;

    color: var(--muted);

    font-size: 11px;

    line-height: 1.8;

}



.page-heading {

    padding: 15px 5px 20px;

}



.page-heading h1 {

    font-size: clamp(28px, 4vw, 40px);

    font-weight: 850;

    letter-spacing: -1.8px;

    margin: 0;

    color: white;

}



.page-heading p {

    color: var(--muted);

    font-size: 14px;

    margin-top: 8px;

}



#search-panel {

    background: var(--panel);

    border: 1px solid var(--border);

    border-radius: 17px;

    padding: 21px;

}



#search-panel textarea,

#search-panel input {

    background: #0c0e18 !important;

    border-color: #30364b !important;

}



#discover {

    background: #8058ed !important;

    border: none !important;

    color: white !important;

    font-weight: 750;

}



#surprise {

    border: 1px solid #7056c6 !important;

}



.mood-button button {

    background: #1b1c2c !important;

    border: 1px solid #343047 !important;

    color: #d3c8ff !important;

}



.mood-button button:hover {

    border-color: var(--purple) !important;

}



#results {

    margin-top: 25px;

}



.results-heading {

    display: flex;

    justify-content: space-between;

    align-items: center;

    margin: 25px 0 15px;

}



.results-heading h2 {

    font-size: 24px;

    margin: 0;

}



.results-heading p {

    color: var(--muted);

    font-size: 13px;

}



.results-count {

    font-size: 10px;

    color: var(--purple-light);

    letter-spacing: 1px;

    font-weight: 800;

}



.movie-grid {

    display: grid;

    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));

    gap: 17px;

}



.movie-card {

    overflow: hidden;

    background: var(--panel);

    border: 1px solid var(--border);

    border-radius: 15px;

    transition: 0.25s ease;

}



.movie-card:hover {

    border-color: #8269d8;

    transform: translateY(-4px);

}



.poster-art {

    height: 205px;

    position: relative;

    overflow: hidden;

    display: flex;

    align-items: center;

    justify-content: center;

    flex-direction: column;

    text-align: center;

    padding: 18px;

    background: linear-gradient(145deg, #28213f, #111521 70%);

}



.poster-1 {

    background: linear-gradient(145deg, #263c54, #10121d 75%);

}



.poster-2 {

    background: linear-gradient(145deg, #4b263b, #15111f 75%);

}



.poster-3 {

    background: linear-gradient(145deg, #39442f, #10131a 75%);

}



.poster-4 {

    background: linear-gradient(145deg, #45325f, #10121d 75%);

}



.poster-grain {

    position: absolute;

    inset: 0;

    opacity: 0.2;

    background-image: repeating-linear-gradient(

        0deg,

        transparent,

        transparent 3px,

        rgba(255,255,255,0.04) 4px

    );

}



.poster-number {

    position: absolute;

    top: 14px;

    left: 15px;

    color: rgba(255,255,255,0.55);

    font-size: 10px;

    letter-spacing: 2px;

}



.poster-initials {

    font-size: 48px;

    font-weight: 900;

    letter-spacing: -4px;

    color: rgba(255,255,255,0.78);

    text-shadow: 0 4px 25px rgba(0,0,0,0.5);

}



.poster-title {

    font-size: 15px;

    font-weight: 800;

    color: white;

    max-width: 95%;

    text-shadow: 0 2px 10px #000;

}



.poster-year {

    font-size: 10px;

    color: #c8c2d8;

    margin-top: 6px;

}



.movie-information {

    padding: 17px;

}



.card-top {

    display: flex;

    justify-content: space-between;

    align-items: center;

}



.rank, .card-footer, .lab-eyebrow {

    color: var(--purple-light);

    font-size: 10px;

    font-weight: 800;

    letter-spacing: 1.2px;

}



.score {

    color: #d4c7ff;

    background: #28213e;

    padding: 6px 9px;

    border-radius: 7px;

    font-size: 12px;

    font-weight: 750;

}



.movie-information h3 {

    font-size: 19px;

    margin: 15px 0 5px;

}



.movie-meta {

    color: var(--muted);

    font-size: 11px;

    line-height: 1.6;

}



.movie-information p {

    color: #b7bdce;

    font-size: 13px;

    line-height: 1.75;

    margin-top: 13px;

}



.card-footer {

    margin-top: 16px;

}



.empty-state {

    text-align: center;

    padding: 55px 15px;

    background: var(--panel);

    border: 1px dashed #30364b;

    border-radius: 15px;

}



.empty-state h2 {

    color: white;

    font-size: 19px;

}



.empty-state p {

    color: var(--muted);

    font-size: 13px;

}



.empty-symbol {

    color: var(--purple-light);

    font-size: 30px;

}



.insight-card {

    background: #171b29;

    border: 1px solid #292e40;

    border-radius: 12px;

    padding: 13px;

    margin-bottom: 11px;

    overflow-wrap: anywhere;

}



.insight-label {

    color: #a58aff;

    font-size: 9px;

    letter-spacing: 1.3px;

    font-weight: 800;

    margin-bottom: 8px;

}



.insight-value {

    color: white;

    font-size: 27px;

    font-weight: 850;

}



.insight-caption {

    color: var(--muted);

    font-size: 11px;

    margin-top: 4px;

}



.insight-description {

    color: #e4e1f3;

    font-size: 13px;

    line-height: 1.5;

}



.right-footer {

    color: #666f84;

    font-size: 9px;

    letter-spacing: 1.5px;

    line-height: 2;

    margin-top: 25px;

    text-align: center;

}



#atlas-panel {

    background: var(--panel);

    border: 1px solid var(--border);

    border-radius: 16px;

    padding: 12px;

}



.atlas-stats, .lab-summary {

    display: grid;

    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));

    gap: 10px;

    margin: 12px 0;

}



.atlas-stat, .lab-stat {

    padding: 14px;

    background: #171b29;

    border: 1px solid var(--border);

    border-radius: 11px;

}



.atlas-stat strong, .lab-stat strong {

    display: block;

    font-size: 22px;

    color: white;

}



.atlas-stat span, .lab-stat span {

    color: var(--muted);

    font-size: 10px;

}



.detail-panel, .comparison-panel {

    background: var(--panel);

    border: 1px solid var(--border);

    border-radius: 15px;

    padding: 20px;

    margin: 15px 0;

}



.detail-eyebrow {

    color: var(--purple-light);

    font-size: 10px;

    letter-spacing: 1.5px;

    font-weight: 800;

}



.detail-panel h2, .comparison-panel h2 {

    font-size: 24px;

    margin: 12px 0 7px;

}



.detail-meta {

    color: var(--muted);

    font-size: 12px;

}



.detail-divider {

    height: 1px;

    background: var(--border);

    margin: 18px 0;

}



.detail-panel p {

    color: #c0c4d1;

    font-size: 14px;

    line-height: 1.8;

}



.neighbor-card, .comparison-row {

    display: flex;

    justify-content: space-between;

    align-items: center;

    gap: 12px;

    padding: 12px;

    background: #171b29;

    border: 1px solid var(--border);

    border-radius: 10px;

    margin-bottom: 8px;

}



.neighbor-card strong {

    font-size: 13px;

}



.comparison-panel {

    min-width: 0;

}



.comparison-panel h2 {

    font-size: 19px;

}



.metric-large {

    font-size: 29px;

    font-weight: 850;

    color: white;

    margin-top: 14px;

}



.comparison-list {

    margin-top: 20px;

}



.comparison-row {

    font-size: 12px;

}



.comparison-rank {

    color: var(--purple-light);

    font-weight: 800;

}



.comparison-score {

    color: #c5b5ff;

    font-weight: 700;

}



.research-note {

    background: #171b29;

    border: 1px solid var(--border);

    border-radius: 12px;

    padding: 17px;

    margin-top: 15px;

}



.research-note p {

    color: #b5bbca;

    font-size: 12px;

    line-height: 1.7;

}



@media (max-width: 1100px) {

    #right-panel {

        display: none;

    }

}



@media (max-width: 750px) {

    #dashboard {

        flex-wrap: wrap;

    }



    #sidebar {

        min-height: auto;

        width: 100%;

    }



    #main-content {

        width: 100%;

    }



    #brand {

        padding-bottom: 10px;

    }



    .movie-grid {

        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));

    }

}


/* Simple Atlas Explorer */
.atlas-intro {
    background: #171a29; border: 1px solid #30364b;
    border-radius: 14px; padding: 16px 18px; margin: 10px 0 14px;
}
.atlas-intro h2 { margin: 0 0 8px; font-size: 19px; color: #fff; }
.atlas-intro p { margin: 5px 0; color: #b9bfd0; font-size: 13px; line-height: 1.65; }
.atlas-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; margin: 12px 0 16px; }
.atlas-step { background: #171a29; border: 1px solid #30364b; border-radius: 11px; padding: 12px; }
.atlas-step b { display: block; color: #c6b5ff; font-size: 12px; margin-bottom: 5px; }
.atlas-step span { color: #aeb5c7; font-size: 11px; line-height: 1.5; }
#atlas-panel { background: linear-gradient(145deg, #151827, #10121d) !important; border: 1px solid #343950 !important; border-radius: 18px !important; padding: 14px !important; box-shadow: 0 18px 50px rgba(0,0,0,.18); }
#atlas-panel .plot-container { border-radius: 12px !important; overflow: hidden !important; }
#atlas-panel .gradio-plot { min-width: 0 !important; }
#atlas-panel .gradio-plot > div { width: 100% !important; }
.atlas-chart-shell { width: 100%; background: #10121d; border: 1px solid #30364b; border-radius: 14px; overflow: hidden; }
.atlas-chart-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 12px 14px; border-bottom: 1px solid #2a3042; background: #151827; }
.atlas-toolbar-label { color: #9b8bd4; font-size: 9px; font-weight: 800; letter-spacing: .14em; margin-right: 4px; }
.atlas-tool { border: 1px solid #343b52; background: #20263a; color: #e9e7f3; border-radius: 8px; padding: 7px 11px; font-size: 11px; cursor: pointer; transition: .15s ease; }
.atlas-tool:hover, .atlas-tool.active { background: #6d4bd1; border-color: #9878f2; color: white; }
.atlas-toolbar-hint { color: #9299ad; font-size: 10px; margin-left: auto; }
#atlas-plot-root { width: 100%; height: 650px; min-height: 420px; }
.atlas-chart-error { padding: 40px 20px; color: #f3b2b2; text-align: center; }
@media (max-width: 700px) { #atlas-plot-root { height: 520px; } .atlas-toolbar-hint { width: 100%; margin-left: 0; } }

.atlas-intro { background: linear-gradient(120deg, rgba(126,92,230,.14), rgba(30,38,62,.28)); border: 1px solid #34314e; border-radius: 16px; padding: 18px 20px; margin: 8px 0 14px; }
.atlas-steps { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 10px; margin: 12px 0 18px; }
.atlas-step { background: #151827; border: 1px solid #2b3043; border-radius: 12px; padding: 13px; }
.atlas-step b { display: block; color: #c6b5ff; font-size: 12px; margin-bottom: 5px; }
.atlas-step span { color: #aeb5c7; font-size: 11px; line-height: 1.5; }

.atlas-simple-info { display: flex; align-items: flex-start; gap: 15px; background: #171a29; border: 1px solid #30364b; border-radius: 12px; padding: 15px; margin: 12px 0 20px; color: #e9e7f3; }
.atlas-info-number { flex: 0 0 auto; color: #c3adff; font-size: 27px; font-weight: 850; }
.atlas-simple-info strong { color: #fff; font-size: 14px; }
.atlas-simple-info p { color: #b4bbcc; font-size: 12px; line-height: 1.65; margin: 5px 0 0; }
.atlas-movie-info { display: block; }
.atlas-simple-neighbor { display: flex; justify-content: space-between; gap: 12px; padding: 10px 0; border-top: 1px solid #30364b; font-size: 12px; }
.atlas-simple-neighbor small { color: #bba9ff; white-space: nowrap; }
@media (max-width: 650px) { .atlas-steps { grid-template-columns: 1fr; } .atlas-simple-info { flex-direction: column; } }



/* ==========================================================
   CINEMATIC 2.0 — deep ocean / sea-glass / warm amber palette
   ========================================================== */
:root {
  --background: #080f16;
  --panel: #101c25;
  --panel-hover: #172a34;
  --border: #263b45;
  --muted: #9aadb5;
  --text: #edf6f4;
  --purple: #63d6c5;
  --purple-light: #a5f0df;
  --cinema-teal: #63d6c5;
  --cinema-coral: #ff806b;
  --cinema-gold: #f4c76b;
}
.gradio-container {
  background:
    radial-gradient(ellipse at 18% 0%, rgba(47,119,117,.20), transparent 34%),
    radial-gradient(ellipse at 92% 12%, rgba(224,137,96,.10), transparent 28%),
    #080f16 !important;
  color: var(--text) !important;
}
#sidebar, #right-panel, #search-panel, .comparison-panel, .detail-panel {
  background: rgba(15,27,36,.94) !important;
  border-color: #2a414b !important;
  box-shadow: 0 18px 55px rgba(0,0,0,.20), inset 0 1px rgba(255,255,255,.025);
}
#brand span { color: var(--cinema-teal) !important; }
.nav-button button {
  background: rgba(255,255,255,.025) !important;
  border-color: rgba(142,180,184,.10) !important;
  color: #c4d4d5 !important;
}
.nav-button button:hover, .nav-button button:focus-visible {
  background: rgba(99,214,197,.12) !important;
  border-color: rgba(99,214,197,.48) !important;
  color: #f4fffc !important;
}
button.primary, #discover {
  background: linear-gradient(110deg,#1e9e91,#63d6c5) !important;
  border: 0 !important;
  color: #071a1a !important;
  font-weight: 800 !important;
  box-shadow: 0 8px 25px rgba(51,185,167,.20);
}
.mood-button button, .nav-button button, .atlas-tool {
  transition: transform .18s ease, border-color .18s ease, background .18s ease;
}
.mood-button button:hover, .atlas-tool:hover { transform: translateY(-1px); }
input, textarea, .wrap input, .wrap textarea, .wrap select {
  background: #0b1720 !important;
  border-color: #304b55 !important;
  color: #eff8f6 !important;
}
.page-heading h1 { color: #f4fbf9 !important; letter-spacing: -.045em; }
.page-heading p, .movie-meta, .insight-caption { color: #9aadb5 !important; }
.movie-card {
  background: linear-gradient(155deg,rgba(21,39,49,.98),rgba(12,23,31,.98)) !important;
  border: 1px solid #29424c !important;
  border-radius: 17px !important;
  overflow: hidden;
  box-shadow: 0 15px 35px rgba(0,0,0,.18);
}
.movie-card:hover { border-color: rgba(99,214,197,.55) !important; transform: translateY(-3px); }
.movie-information h3 { color: #f1f8f6 !important; }
.rank, .insight-label, .lab-eyebrow { color: var(--cinema-teal) !important; }
.score, .comparison-score { color: var(--cinema-gold) !important; }
.insight-card, .lab-stat, .atlas-step, .atlas-simple-info {
  background: linear-gradient(145deg,#14242d,#101b24) !important;
  border-color: #2a424c !important;
}
.atlas-intro {
  background: linear-gradient(120deg,rgba(29,105,101,.20),rgba(28,45,54,.55)) !important;
  border-color: rgba(99,214,197,.24) !important;
}
.atlas-step b { color: var(--cinema-teal) !important; }
.atlas-art-note { color: #a6bbc0; font-size: 12px; margin-top: 12px; }
.atlas-art-note code { color: #f4c76b; }
.atlas-chart-shell {
  background: linear-gradient(145deg,#0e1a23,#0a131b) !important;
  border: 1px solid #2b4650 !important;
  border-radius: 18px !important;
  padding: 12px !important;
  box-shadow: 0 20px 55px rgba(0,0,0,.24);
}
.atlas-chart-toolbar { gap: 8px !important; padding: 5px 4px 12px !important; }
.atlas-tool {
  background: #172a34 !important;
  border: 1px solid #35515a !important;
  color: #d9e8e5 !important;
  border-radius: 9px !important;
  padding: 8px 12px !important;
}
.atlas-tool.active { background: rgba(99,214,197,.18) !important; border-color: #63d6c5 !important; color: #b8fff0 !important; }
#atlas-plot-root { border-radius: 13px; overflow: hidden; }
.poster-art {
  position: relative;
  height: auto;
  min-height: 250px;
  aspect-ratio: 2 / 3;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  align-items: center;
  text-align: center;
  padding: 18px;
  overflow: hidden;
  border-radius: 12px;
  isolation: isolate;
  background: linear-gradient(145deg,#153c43 0%,#1d293b 48%,#b36d50 100%);
}
.poster-1 { background: linear-gradient(145deg,#173d4b,#34536a 50%,#d28c62) !important; }
.poster-2 { background: linear-gradient(145deg,#32294d,#694b68 55%,#e2a66d) !important; }
.poster-3 { background: linear-gradient(145deg,#193b38,#27665e 50%,#c7a36a) !important; }
.poster-4 { background: linear-gradient(145deg,#303047,#7a4e56 55%,#e6b16e) !important; }
.poster-art:before {
  content: ""; position: absolute; inset: 10% 12%; z-index: -1;
  border: 1px solid rgba(255,255,255,.24); border-radius: 48% 48% 8px 8px;
  transform: rotate(-7deg); box-shadow: 0 0 50px rgba(255,255,255,.08);
}
.poster-orbit { position:absolute; border:1px solid rgba(255,255,255,.22); border-radius:50%; pointer-events:none; }
.orbit-one { width:145%; aspect-ratio:1; left:-35%; top:-18%; }
.orbit-two { width:90%; aspect-ratio:1; right:-48%; bottom:-18%; border-color:rgba(244,199,107,.42); }
.poster-grain { position:absolute; inset:0; opacity:.15; pointer-events:none; background-image:radial-gradient(rgba(255,255,255,.5) .55px,transparent .8px); background-size:4px 4px; }
.poster-number, .poster-title, .poster-year, .poster-initials { position:relative; z-index:1; }
.poster-number { color:rgba(255,255,255,.78) !important; font-size:9px !important; letter-spacing:2px; padding:15px !important; }
.poster-initials { color:rgba(255,255,255,.88) !important; font-size:clamp(32px,4vw,56px) !important; font-weight:900; letter-spacing:-4px; text-shadow:0 8px 25px rgba(0,0,0,.28); }
.poster-title { color:#fff !important; font-size:17px !important; font-weight:850; line-height:1.12; text-shadow:0 3px 14px rgba(0,0,0,.6); }
.poster-year { color:rgba(255,255,255,.78) !important; font-size:10px !important; letter-spacing:2px; }
.poster-art.has-real-poster { background:#101820 !important; }
.poster-art.has-real-poster:before, .poster-art.has-real-poster .poster-orbit { display:none; }
.poster-art.has-real-poster img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; }
.poster-image-shade { position:absolute; inset:35% 0 0; background:linear-gradient(transparent,rgba(3,10,14,.86)); }
.poster-image-caption { position:absolute; left:12px; right:12px; bottom:12px; color:#fff; font-weight:800; font-size:13px; line-height:1.2; text-shadow:0 2px 8px #000; }
.atlas-movie-profile { display:flex !important; align-items:flex-start; gap:18px; }
.atlas-detail-poster { width:112px; min-width:112px; min-height:168px; aspect-ratio:2/3; }
.atlas-detail-poster .poster-initials { font-size:25px !important; }
.atlas-movie-copy { min-width:0; flex:1; }
.atlas-movie-copy > strong { display:block; font-size:21px !important; line-height:1.2; margin:4px 0 8px; }
.poster-kicker { color:var(--cinema-teal); font-size:9px; font-weight:800; letter-spacing:1.8px; }
.atlas-simple-neighbor { border-color:#29424c !important; }
.atlas-simple-neighbor small { color:var(--cinema-gold) !important; }
@media (max-width: 850px) {
  #dashboard { flex-wrap:wrap !important; }
  #sidebar, #right-panel { min-height:auto !important; }
  .poster-art { min-height:210px; }
}





/* ==========================================================
   MODERN NIGHT — graphite, electric cyan, soft violet, coral
   Final palette override: consistent across every workspace.
   ========================================================== */
:root {
  color-scheme: dark;
  --background: #080b12;
  --panel: #101722;
  --panel-hover: #172333;
  --border: #263447;
  --muted: #9aaabd;
  --text: #f3f7fc;
  --purple: #67e8f9;
  --purple-light: #a5f3fc;
  --cinema-teal: #67e8f9;
  --cinema-coral: #fb7185;
  --cinema-gold: #fbbf24;
  --accent-violet: #a78bfa;
}
.gradio-container {
  background: radial-gradient(ellipse at 12% 0%,rgba(34,211,238,.13),transparent 32%),
              radial-gradient(ellipse at 92% 8%,rgba(167,139,250,.11),transparent 30%),
              var(--background) !important;
  color: var(--text) !important;
}
#sidebar,#right-panel,#search-panel,.comparison-panel,.detail-panel,#atlas-panel,
.insight-card,.lab-stat,.atlas-step,.atlas-simple-info {
  background: linear-gradient(155deg,rgba(19,30,44,.97),rgba(13,21,32,.98)) !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 18px 48px rgba(0,0,0,.22),inset 0 1px rgba(255,255,255,.035) !important;
}
#sidebar,#right-panel { border-radius:20px !important; }
#brand span,.rank,.insight-label,.lab-eyebrow,.poster-kicker,.atlas-step b,.atlas-info-number {
  color:var(--cinema-teal) !important;
}
.page-heading h1,.movie-information h3,.empty-state h2 { color:#f7faff !important; }
.page-heading p,.movie-meta,.insight-caption { color:var(--muted) !important; }
.nav-button button,.mood-button button,.atlas-tool {
  background:#172334 !important; color:#dce8f5 !important; border:1px solid #2b3d53 !important;
  border-radius:11px !important;
  transition:background .18s ease,border-color .18s ease,transform .18s ease,box-shadow .18s ease !important;
}
.nav-button button:hover,.mood-button button:hover,.atlas-tool:hover,
.nav-button button:focus-visible,.mood-button button:focus-visible {
  background:rgba(103,232,249,.12) !important; border-color:rgba(103,232,249,.62) !important;
  color:#f4fdff !important; transform:translateY(-1px); box-shadow:0 7px 22px rgba(34,211,238,.10) !important;
}
button.primary,#discover {
  background:linear-gradient(110deg,#0891b2,#22d3ee) !important; color:#04131b !important;
  border:0 !important; border-radius:11px !important; font-weight:850 !important;
  box-shadow:0 9px 26px rgba(34,211,238,.20) !important;
}
button.primary:hover,#discover:hover { background:linear-gradient(110deg,#06b6d4,#67e8f9) !important; }
#surprise { border:1px solid rgba(167,139,250,.55) !important; }
input,textarea,select,.wrap input,.wrap textarea,.wrap select,
.gradio-container [data-testid="textbox"] textarea {
  background:#0b1320 !important; color:#eff8ff !important; border-color:#2b4058 !important;
  border-radius:10px !important;
}
input:focus,textarea:focus,select:focus { border-color:var(--cinema-teal) !important; box-shadow:0 0 0 3px rgba(103,232,249,.12) !important; }
.movie-card {
  background:linear-gradient(155deg,#152235,#101925) !important; border:1px solid #293d54 !important;
  border-radius:18px !important; box-shadow:0 15px 38px rgba(0,0,0,.24) !important;
  transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease !important;
}
.movie-card:hover { border-color:rgba(103,232,249,.55) !important; transform:translateY(-4px); box-shadow:0 20px 45px rgba(0,0,0,.32),0 0 0 1px rgba(103,232,249,.08) !important; }
.movie-information p,.atlas-simple-info p,.atlas-step span { color:#b7c5d6 !important; }
.score,.comparison-score { color:#fde68a !important; background:rgba(251,191,36,.10) !important; border:1px solid rgba(251,191,36,.20) !important; border-radius:8px !important; }
.atlas-intro { background:linear-gradient(115deg,rgba(8,145,178,.16),rgba(124,58,237,.12)) !important; border:1px solid rgba(103,232,249,.22) !important; border-radius:16px !important; }
.atlas-chart-shell { background:linear-gradient(145deg,#111c2a,#0b121d) !important; border:1px solid #2b4056 !important; border-radius:18px !important; box-shadow:0 20px 55px rgba(0,0,0,.28) !important; }
.atlas-chart-toolbar { background:rgba(17,28,42,.92) !important; border-color:#26384d !important; }
.atlas-tool.active { background:rgba(103,232,249,.16) !important; border-color:var(--cinema-teal) !important; color:#c9fbff !important; }
.atlas-simple-neighbor { border-color:#2b4056 !important; }
.atlas-simple-neighbor small { color:var(--cinema-gold) !important; }
.poster-art { background:linear-gradient(145deg,#123c50 0%,#273452 52%,#8b5261 100%) !important; border:1px solid rgba(255,255,255,.10); border-radius:13px !important; }
.poster-1 { background:linear-gradient(145deg,#123e52,#315a72 52%,#b77961) !important; }
.poster-2 { background:linear-gradient(145deg,#302c55,#61517a 55%,#bd805e) !important; }
.poster-3 { background:linear-gradient(145deg,#123d3b,#28766d 52%,#b59a62) !important; }
.poster-4 { background:linear-gradient(145deg,#26344b,#754c62 55%,#c28d63) !important; }
.poster-art.has-real-poster { background:#101722 !important; }
.empty-state { background:linear-gradient(145deg,#121e2c,#0e1723) !important; border-color:#30445b !important; }
.empty-symbol { color:var(--cinema-teal) !important; }
.gradio-container hr { border-color:rgba(148,163,184,.16) !important; }
.gradio-container footer { opacity:.72; }
@media (max-width:850px) { #dashboard { flex-wrap:wrap !important; } #sidebar,#right-panel { min-height:auto !important; } }

/* VIBE ATLAS — CREAM & FOREST GREEN */
:root {
  --background: #F5F1E7; --panel: #FFFCF5; --panel-hover: #EEE9DC;
  --border: #D8D2C3; --muted: #718176; --text: #183D30;
  --purple: #285B43; --purple-light: #6E9277;
  --cinema-teal: #285B43; --cinema-coral: #B87552; --cinema-gold: #A77B3F;
}
.gradio-container {
  background: radial-gradient(ellipse at 8% 0%,rgba(112,145,112,.13),transparent 34%),
              radial-gradient(ellipse at 95% 8%,rgba(190,157,111,.12),transparent 30%),
              #F5F1E7 !important;
  color: #183D30 !important;
}
#sidebar, #right-panel, #search-panel, .comparison-panel, .detail-panel,
.insight-card, .lab-stat, .atlas-step, .atlas-simple-info {
  background: #FFFCF5 !important; border: 1px solid #D8D2C3 !important;
  color: #183D30 !important; box-shadow: 0 10px 30px rgba(31,65,47,.055) !important;
}
#brand span, .rank, .insight-label, .lab-eyebrow, .atlas-info-number { color:#285B43 !important; }
.nav-button button { background:transparent !important; border:1px solid transparent !important; color:#345746 !important; }
.nav-button button:hover, .nav-button button:focus-visible, .nav-button button.selected {
  background:#E7EBDD !important; border-color:#C8D4C5 !important; color:#173D30 !important;
}
button.primary, #discover, .mood-button button.selected {
  background:linear-gradient(120deg,#173F30,#356B4D) !important; border:1px solid #173F30 !important;
  color:#FFFDF6 !important; font-weight:750 !important; box-shadow:0 7px 18px rgba(23,63,48,.15) !important;
}
button.primary:hover, #discover:hover { background:#285B43 !important; }
.mood-button button, .atlas-tool { background:#F0EDE3 !important; border:1px solid #D8D2C3 !important; color:#315642 !important; }
.mood-button button:hover, .atlas-tool:hover, .atlas-tool.active { background:#DDE7D9 !important; border-color:#8DA88F !important; color:#173D30 !important; }
input, textarea, .wrap input, .wrap textarea, .wrap select,
.gradio-container input, .gradio-container textarea {
  background:#FFFEFA !important; border:1px solid #CFCBBC !important; color:#183D30 !important;
}
input::placeholder, textarea::placeholder { color:#89968A !important; }
.page-heading h1, .movie-information h3 { color:#173D30 !important; }
.page-heading p, .movie-meta, .insight-caption, .atlas-intro p, .atlas-step span { color:#718176 !important; }
.movie-card { background:#FFFCF5 !important; border:1px solid #D8D2C3 !important; border-radius:16px !important; box-shadow:0 9px 24px rgba(31,65,47,.07) !important; }
.movie-card:hover { border-color:#78977D !important; transform:translateY(-3px); }
.score, .comparison-score { color:#9A7139 !important; }
.atlas-intro { background:#E9EDE2 !important; border-color:#D1DCCB !important; }
.atlas-chart-shell { background:#FFFCF5 !important; border-color:#D8D2C3 !important; }
.atlas-chart-toolbar { background:#F0EDE3 !important; border-color:#D8D2C3 !important; }
.atlas-toolbar-label, .atlas-simple-neighbor small { color:#52745D !important; }
.atlas-toolbar-hint { color:#718176 !important; }
.atlas-simple-neighbor { border-color:#E1DDCF !important; }
.gradio-container table { color:#183D30 !important; }
.gradio-container a { color:#285B43 !important; }
.gradio-container a:hover { color:#173D30 !important; }

/* FINAL OVERRIDE: force all Gradio search/form controls into cream + forest */
:root, .gradio-container {
  color-scheme: light !important;
  --body-background-fill: #F5F1E7 !important;
  --background-fill-primary: #FFFCF5 !important;
  --background-fill-secondary: #F0EDE3 !important;
  --block-background-fill: #FFFCF5 !important;
  --input-background-fill: #FFFEFA !important;
  --input-border-color: #CFCBBC !important;
  --input-border-color-focus: #78977D !important;
  --body-text-color: #183D30 !important;
  --block-label-text-color: #345746 !important;
  --input-placeholder-color: #89968A !important;
  --button-primary-background-fill: #285B43 !important;
  --button-primary-background-fill-hover: #173D30 !important;
  --button-primary-text-color: #FFFDF6 !important;
}
.gradio-container, .gradio-container .main, .gradio-container .wrap,
.gradio-container .form, .gradio-container .container,
.gradio-container [data-testid="block"] { color:#183D30 !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select,
.gradio-container [role="textbox"], .gradio-container [role="combobox"],
.gradio-container [data-testid="textbox"] input,
.gradio-container [data-testid="textbox"] textarea,
.gradio-container [data-testid="number"] input,
.gradio-container [data-testid="dropdown"] input,
.gradio-container .input-container, .gradio-container .wrap-inner,
.gradio-container .secondary-wrap, .gradio-container .input-wrapper {
  background:#FFFEFA !important; background-color:#FFFEFA !important;
  color:#183D30 !important; border-color:#CFCBBC !important;
  box-shadow:none !important; border-radius:11px !important; color-scheme:light !important;
}
.gradio-container input::placeholder, .gradio-container textarea::placeholder,
.gradio-container [data-testid="textbox"] textarea::placeholder {
  color:#89968A !important; opacity:1 !important;
}
.gradio-container input:focus, .gradio-container textarea:focus,
.gradio-container select:focus, .gradio-container [role="textbox"]:focus,
.gradio-container [role="combobox"]:focus {
  border-color:#78977D !important; outline:none !important;
  box-shadow:0 0 0 3px rgba(120,151,125,.18) !important;
}
.gradio-container label, .gradio-container .block label,
.gradio-container [data-testid="block-label"] { color:#345746 !important; }
.gradio-container [role="listbox"], .gradio-container [role="option"],
.gradio-container [data-testid="dropdown-options"],
.gradio-container .options, .gradio-container .dropdown-menu {
  background:#FFFCF5 !important; color:#183D30 !important; border-color:#D8D2C3 !important;
}
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"] {
  background:#E7EBDD !important; color:#173D30 !important;
}
.gradio-container button.primary, .gradio-container button[variant="primary"] {
  background:#285B43 !important; color:#FFFDF6 !important; border-color:#285B43 !important;
}
.gradio-container input[type="range"], .gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] { accent-color:#285B43 !important; }
.gradio-container .tabs, .gradio-container [role="tablist"] {
  background:transparent !important; border-color:#D8D2C3 !important;
}
.gradio-container [role="tab"] { color:#52745D !important; }
.gradio-container [role="tab"][aria-selected="true"] {
  color:#173D30 !important; border-color:#78977D !important;
}

/* ==========================================================
   VIBE ATLAS — FINAL MOOD SEARCH TEXTBOX FIX
   Cream background + forest green text
   ========================================================== */

#search-panel,
#search-panel > *,
#search-panel [data-testid="textbox"],
#search-panel [data-testid="textbox"] > div,
#search-panel [data-testid="textbox"] > div > div,
#search-panel .input-container,
#search-panel .wrap,
#search-panel .container,
#search-panel .wrap-inner {
    background: #FFFCF5 !important;
    background-color: #FFFCF5 !important;
    color: #183D30 !important;
    border-color: #D8D2C3 !important;
    box-shadow: none !important;
}

#search-panel textarea,
#search-panel input,
#search-panel [role="textbox"] {
    background: #FFFEFA !important;
    background-color: #FFFEFA !important;
    color: #183D30 !important;
    border: 1px solid #CFCBBC !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    color-scheme: light !important;
}

#search-panel textarea::placeholder {
    color: #89968A !important;
    opacity: 1 !important;
}

#search-panel textarea:focus {
    background: #FFFEFA !important;
    border-color: #285B43 !important;
    box-shadow: 0 0 0 3px rgba(40, 91, 67, 0.15) !important;
    outline: none !important;
}

/* ==========================================================
   MOVIE EXPLORER — CREAM & FOREST GREEN
   ========================================================== */

/* Discovery welcome section */
.empty-state {
    background: #FFFCF5 !important;
    border: 1px solid #D8D2C3 !important;
    color: #183D30 !important;
    border-radius: 16px !important;
}

.empty-state h2,
.empty-state p,
.empty-symbol {
    color: #285B43 !important;
}

/* Movie Explorer section */
.atlas-intro {
    background: #E9EDE2 !important;
    border: 1px solid #D1DCCB !important;
    color: #183D30 !important;
    border-radius: 16px !important;
}

.atlas-intro h2,
.atlas-intro p {
    color: #183D30 !important;
}

/* Movie inspection and details */
.detail-panel,
.comparison-panel {
    background: #FFFCF5 !important;
    border: 1px solid #D8D2C3 !important;
    color: #183D30 !important;
}

.detail-panel h2,
.comparison-panel h2,
.detail-panel p,
.detail-meta {
    color: #345746 !important;
}

/* No neighboring movies message */
.neighbor-card,
.comparison-row {
    background: #F0EDE3 !important;
    border: 1px solid #D8D2C3 !important;
    color: #183D30 !important;
}

/* General empty messages */
.gradio-container .prose,
.gradio-container .markdown {
    color: #345746 !important;


}
/* ==========================================================
   VIBE ATLAS — EDITORIAL FOREST THEME
   ========================================================== */

:root {
    --background: #F3EBDD;
    --panel: #FFFAF0;
    --panel-hover: #E9E5D8;
    --border: #D8CEBC;
    --muted: #718075;
    --text: #243D32;
    --purple: #244B3B;
    --purple-light: #71866A;
}

/* Main background */
.gradio-container {
    background: #F3EBDD !important;
    color: #243D32 !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Striking editorial headings */
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.page-heading h1,
.results-heading h2,
.movie-information h3,
.detail-panel h2 {
    font-family: 'Playfair Display', serif !important;
    color: #244B3B !important;
    letter-spacing: -0.5px;
}

/* Main panels */
#sidebar,
#right-panel,
#search-panel,
.detail-panel,
.comparison-panel,
.insight-card,
.lab-stat,
.atlas-step,
.atlas-simple-info,
#atlas-panel {
    background: #FFFAF0 !important;
    border: 1px solid #D8CEBC !important;
    color: #243D32 !important;
    box-shadow: 0 10px 30px rgba(36,75,59,0.06) !important;
}

/* Sidebar branding */
#brand h1 {
    font-family: 'Playfair Display', serif !important;
    color: #244B3B !important;
}

#brand span {
    color: #71866A !important;
}

/* Navigation */
.nav-button button {
    background: transparent !important;
    color: #345746 !important;
    border-color: transparent !important;
}

.nav-button button:hover {
    background: #E9E5D8 !important;
    color: #244B3B !important;
    border-color: #D8CEBC !important;
}

/* Search and form fields */
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
#search-panel textarea {
    background: #FFFAF0 !important;
    color: #243D32 !important;
    border: 1px solid #D8CEBC !important;
    font-family: 'DM Sans', sans-serif !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: #899184 !important;
}

/* Primary buttons */
button.primary,
#discover {
    background: #244B3B !important;
    color: #FFFAF0 !important;
    border: 1px solid #244B3B !important;
}

button.primary:hover,
#discover:hover {
    background: #355F4B !important;
}

/* Mood buttons */
.mood-button button,
.atlas-tool {
    background: #E9E5D8 !important;
    color: #244B3B !important;
    border: 1px solid #D8CEBC !important;
}

.mood-button button:hover,
.atlas-tool:hover,
.atlas-tool.active {
    background: #DCE5D6 !important;
    border-color: #8DA58A !important;
}

/* Movie cards */
.movie-card {
    background: #FFFAF0 !important;
    border: 1px solid #D8CEBC !important;
}

.movie-card:hover {
    border-color: #71866A !important;
}

.movie-information h3 {
    color: #244B3B !important;
}

.movie-information p {
    color: #596D60 !important;
}

/* Empty states */
.empty-state {
    background: #FFFAF0 !important;
    border: 1px solid #D8CEBC !important;
    color: #243D32 !important;
}

.empty-state h2,
.empty-state p,
.empty-symbol {
    color: #244B3B !important;
}

/* Atlas details and neighbors */
.atlas-intro,
.atlas-simple-info,
.detail-panel,
.neighbor-card,
.comparison-row {
    background: #FFFAF0 !important;
    color: #243D32 !important;
    border-color: #D8CEBC !important;
}

.atlas-intro h2,
.atlas-simple-info strong,
.detail-panel h2 {
    color: #244B3B !important;
}

.atlas-simple-info p,
.detail-panel p,
.detail-meta {
    color: #596D60 !important;
}

/* Chart surroundings */
.atlas-chart-shell,
.atlas-chart-toolbar {
    background: #FFFAF0 !important;
    border-color: #D8CEBC !important;
}

.atlas-toolbar-label,
.atlas-toolbar-hint {
    color: #596D60 !important;
}

/* General text */
.page-heading p,
.movie-meta,
.insight-caption,
.right-footer {
    color: #718075 !important;
}

.gradio-container {
    font-family: 'DM Sans', sans-serif !important;
}
/* Movie Explorer — make placeholder text readable */
#movie-explorer,
#movie-explorer p,
#movie-explorer .placeholder-text {
    color: #345746 !important;
    opacity: 1 !important;
}

#movie-explorer h2 {
    color: #183D30 !important;
    opacity: 1 !important;
}
/* Movie Explorer dropdown label — readable forest green */
#movie-detail-picker label,
#movie-detail-picker label span,
#movie-detail-picker .wrap label,
#movie-detail-picker [data-testid="block-label"],
#movie-detail-picker [data-testid="block-label"] * {
    color: #183D30 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* Dropdown itself */
#movie-detail-picker input,
#movie-detail-picker [role="combobox"] {
    color: #183D30 !important;
    background: #FFFEFA !important;
    border-color: #D8D2C3 !important;
}


"""





# ============================================================

# 14. BUILD THE APPLICATION

# ============================================================



with gr.Blocks(

    title="Vibe Atlas | Cinematic Discovery",

) as demo:



    watchlist_state = gr.State([])

    latest_results = gr.State([])



    with gr.Row(elem_id="dashboard"):



# ----------------------------------------------------

# LEFT SIDEBAR

# ----------------------------------------------------



        with gr.Column(

            scale=2,

            min_width=175,

            elem_id="sidebar",

        ):



            gr.HTML("""

            <div id="brand">

                <h1>VIBE <span>ATLAS</span></h1>

                <p>SEMANTIC DISCOVERY ENGINE</p>

            </div>

            """)



            gr.Markdown("**WORKSPACE**")



            nav_discover = gr.Button(

                "✦  Discover",

                elem_classes=["nav-button"],

            )



            nav_atlas = gr.Button(

                "◉  Explore Atlas",

                elem_classes=["nav-button"],

            )



            nav_collection = gr.Button(

                "♡  My Collection",

                elem_classes=["nav-button"],

            )



            gr.Markdown("**RESEARCH**")



            nav_intelligence = gr.Button(

                "◈  Intelligence Lab",

                elem_classes=["nav-button"],

            )



            nav_about = gr.Button(

                "ⓘ  About",

                elem_classes=["nav-button"],

            )



            gr.HTML("""

            <div id="sidebar-note">

                <strong>VIBE ATLAS</strong><br>

                Local machine-learning application.<br><br>

                <span style="color:#a48aff">●</span>

                Search engine initialized

            </div>

            """)



# ----------------------------------------------------

# CENTRAL WORKSPACE

# ----------------------------------------------------



        with gr.Column(

            scale=7,

            min_width=360,

            elem_id="main-content",

        ):



# DISCOVER



            with gr.Column(visible=True) as page_discover:



                gr.HTML("""

                <div class="page-heading">

                    <h1>Discover movies.</h1>

                    <p>

                        Don't search for a movie.

                        Describe a feeling.

                    </p>

                </div>

                """)



                with gr.Column(elem_id="search-panel"):



                    gr.Markdown("### What are you in the mood for?")



                    query = gr.Textbox(

                        placeholder=(

                            "A lonely detective investigating "

                            "a mystery in a rainy city..."

                        ),

                        lines=4,

                        show_label=False,

                    )



                    gr.Markdown("**Explore by mood**")



                    with gr.Row():

                        mood_buttons = []



                        for mood, prompt in MOODS.items():



                            button = gr.Button(

                                mood,

                                size="sm",

                                elem_classes=["mood-button"],

                            )



                            mood_buttons.append((button, prompt))



                    amount = gr.Slider(

                        minimum=3,

                        maximum=20,

                        value=10,

                        step=1,

                        label="Number of discoveries",

                    )



                    with gr.Row():



                        discover = gr.Button(

                            "✦ Discover Movies",

                            variant="primary",

                            elem_id="discover",

                        )



                        surprise = gr.Button(

                            "↗ Surprise Me",

                            elem_id="surprise",

                        )



                    save_button = gr.Button(

                        "＋ Save Top Match",

                        variant="secondary",

                    )



                output = gr.HTML(

                    value=render_movie_cards([]),

                    elem_id="results",

                )



                gr.Markdown("### Movie explorer")



                detail_picker = gr.Dropdown(
                    choices=sorted(movies["title"].astype(str).unique()),
                    label="Choose a movie to inspect",
                    interactive=True,
                    elem_id="movie-detail-picker",
                )


                movie_details = gr.HTML(

                    value=render_movie_details(None)

                )



                neighbor_output = gr.HTML(

                    value=render_neighbors(None)

                )



# ATLAS

            with gr.Column(visible=False) as page_atlas:

                gr.HTML(f"""
                <div class="page-heading">
                    <h1>Movie Map</h1>
                    <p>See how the movies in Vibe Atlas are grouped by similar descriptions.</p>
                </div>
                <div class="atlas-intro">
                    <h2>How to use this page</h2>
                    <p>This map contains {TOTAL_MOVIES:,} movies. Each small dot represents one movie.</p>
                    <p>Movies with more similar descriptions are generally placed closer together. The computer has divided them into {TOTAL_CLUSTERS} groups.</p>
                    <p class="atlas-art-note">Movie cards can display real poster artwork when you add image files to <code>assets/posters</code>.</p>
                </div>
                <div class="atlas-steps">
                    <div class="atlas-step"><b>1. Filter</b><span>Choose a movie group, or keep all movies visible.</span></div>
                    <div class="atlas-step"><b>2. Explore</b><span>Hover to read a title. Use Pan, Zoom, Reset or Download.</span></div>
                    <div class="atlas-step"><b>3. Inspect</b><span>Click any dot to open its full description and similar movies.</span></div>
                </div>
                """)

                with gr.Column(elem_id="atlas-panel"):
                    cluster_filter = gr.Dropdown(
                        choices=CLUSTER_CHOICES,
                        value="All movies",
                        label="Filter by movie group",
                        interactive=True,
                    )
                    atlas_plot = gr.HTML(
                        value=render_atlas_chart_html(),
                        show_label=False,
                        js_on_load=ATLAS_CHART_JS,
                        elem_id="atlas-chart-component",
                        container=False,
                    )

                cluster_overview = gr.HTML(value=render_atlas_group("All movies"))
                atlas_selected_movie = gr.Textbox(value="", visible=False, elem_id="atlas-selected-movie")
                gr.Markdown("### Selected movie")
                gr.Markdown("Click a dot on the map to read its full description, or search for a title below.")
                atlas_movie_picker = gr.Dropdown(
                    choices=sorted(movies["title"].astype(str).unique()),
                    label="Or search for a movie",
                    interactive=True,
                    filterable=True,
                )
                atlas_movie_details = gr.HTML(
                    value="<div class='atlas-simple-info'>Click a movie dot or search for a title to see its details.</div>"
                )
                atlas_neighbors = gr.HTML()

                cluster_filter.change(
                    fn=update_atlas_explorer,
                    inputs=cluster_filter,
                    outputs=[atlas_plot, cluster_overview],
                )
                atlas_movie_picker.change(
                    fn=inspect_atlas_movie,
                    inputs=atlas_movie_picker,
                    outputs=[atlas_movie_details, atlas_neighbors],
                )
                atlas_selected_movie.input(
                    fn=inspect_atlas_movie,
                    inputs=atlas_selected_movie,
                    outputs=[atlas_movie_details, atlas_neighbors],
                )


# COLLECTION



            with gr.Column(visible=False) as page_collection:



                gr.HTML("""

                <div class="page-heading">

                    <h1>Your collection.</h1>

                    <p>

                        Keep track of the movies you discover.

                    </p>

                </div>

                """)



                collection_output = gr.HTML(

                    value=render_watchlist([])

                )



                clear_button = gr.Button(

                    "Clear Collection",

                    variant="secondary",

                )



# INTELLIGENCE LAB



            with gr.Column(visible=False) as page_intelligence:



                gr.HTML("""

                <div class="page-heading">

                    <h1>Intelligence Lab.</h1>

                    <p>

                        Compare two different approaches to movie retrieval.

                    </p>

                </div>

                """)



                gr.Markdown("""

                ### Experiment configuration



                Test the same natural-language query using:



                - **BGE:** contextual semantic retrieval.

                - **TF-IDF:** traditional term-based retrieval.



                Compare their results, execution times and ranking overlap.

                """)



                lab_query = gr.Textbox(

                    label="Experiment query",

                    placeholder=(

                        "A lonely person searching for meaning "

                        "in a futuristic society..."

                    ),

                    lines=3,

                )



                lab_amount = gr.Slider(

                    minimum=3,

                    maximum=20,

                    value=10,

                    step=1,

                    label="Top K results",

                )



                compare_button = gr.Button(

                    "◈ Run comparison",

                    variant="primary",

                )



                comparison_output = gr.HTML()



                summary_output = gr.HTML()



# ABOUT



            with gr.Column(visible=False) as page_about:



                gr.HTML("""

                <div class="page-heading">

                    <h1>About Vibe Atlas.</h1>

                    <p>

                        Explore cinema through meaning.

                    </p>

                </div>

                """)



                gr.Markdown(f"""

                # Beyond traditional movie search.



                Vibe Atlas is a machine-learning project built around

                semantic movie discovery.



                Instead of searching only for titles or keywords,

                users can describe emotions, atmospheres and experiences.



                ### Project architecture



                | Component | Technology |

                |---|---|

                | Language embeddings | BGE |

                | Embedding dimensions | 384 |

                | Semantic search | Cosine similarity |

                | Keyword baseline | TF-IDF |

                | Dimensionality reduction | UMAP |

                | Clustering | K-Means |

                | Visualization | Plotly |

                | Interface | Gradio |



                ### Dataset



                **{TOTAL_MOVIES:,} movies**



                **{TOTAL_CLUSTERS} semantic clusters**



                ### Movie artwork

Movie posters are loaded from your local `assets/posters/` folder. Add artwork you have permission to use; Vibe Atlas does not scrape copyrighted poster sites.

### Built with Python



                PyTorch · Pandas · NumPy · Scikit-learn ·

                Sentence Transformers · Gradio · Plotly

                """)



# ----------------------------------------------------

# RIGHT INTELLIGENCE PANEL

# ----------------------------------------------------



        with gr.Column(

            scale=3,

            min_width=220,

            elem_id="right-panel",

        ):



            gr.Markdown("### ◈ Atlas Pulse")



            insights_output = gr.HTML(

                value=render_insights()

            )



# ========================================================

# NAVIGATION EVENTS

# ========================================================



    pages = [

        page_discover,

        page_atlas,

        page_collection,

        page_intelligence,

        page_about,

    ]



    nav_discover.click(

        fn=lambda: navigate_to("discover"),

        inputs=[],

        outputs=pages,

    )



    nav_atlas.click(

        fn=lambda: navigate_to("atlas"),

        inputs=[],

        outputs=pages,

    )



    nav_collection.click(

        fn=lambda: navigate_to("collection"),

        inputs=[],

        outputs=pages,

    )



    nav_intelligence.click(

        fn=lambda: navigate_to("intelligence"),

        inputs=[],

        outputs=pages,

    )



    nav_about.click(

        fn=lambda: navigate_to("about"),

        inputs=[],

        outputs=pages,

    )



# ========================================================

# DISCOVERY EVENTS

# ========================================================



    discover.click(

        fn=discover_movies,

        inputs=[

            query,

            amount,

            watchlist_state,

        ],

        outputs=[

            output,

            latest_results,

            insights_output,

        ],

    )



    query.submit(

        fn=discover_movies,

        inputs=[

            query,

            amount,

            watchlist_state,

        ],

        outputs=[

            output,

            latest_results,

            insights_output,

        ],

    )



    for button, prompt in mood_buttons:



        button.click(

            fn=lambda p=prompt: p,

            inputs=[],

            outputs=query,

        )



    surprise.click(

        fn=lambda: random.choice(SURPRISE_PROMPTS),

        inputs=[],

        outputs=query,

    )



    detail_picker.change(

        fn=show_movie,

        inputs=detail_picker,

        outputs=[

            movie_details,

            neighbor_output,

        ],

    )



# ========================================================

# COLLECTION EVENTS

# ========================================================



    save_button.click(

        fn=save_top_match,

        inputs=[

            latest_results,

            watchlist_state,

        ],

        outputs=[

            collection_output,

            watchlist_state,

            insights_output,

        ],

    )



    clear_button.click(

        fn=clear_watchlist,

        inputs=[],

        outputs=[

            collection_output,

            watchlist_state,

            insights_output,

        ],

    )



# ========================================================

# INTELLIGENCE LAB EVENTS

# ========================================================



    compare_button.click(

        fn=compare_searches,

        inputs=[

            lab_query,

            lab_amount,

        ],

        outputs=[

            comparison_output,

            summary_output,

        ],

    )





# ============================================================

# 15. LAUNCH

# ============================================================



if __name__ == "__main__":



    demo.launch(

        server_name="127.0.0.1",

        server_port=7860,

        share=False,

        theme=gr.themes.Base(

            primary_hue="green",

            neutral_hue="stone",

        ),

        css=CSS,

    )