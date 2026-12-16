
from __future__ import annotations

import html

import gradio as gr

from vibe_atlas.data.load_text import load_processed_movies
from vibe_atlas.embeddings.cache import load_embedding_cache
from vibe_atlas.embeddings.text import BGEEmbedder
from vibe_atlas.search.text_search import search_movies


print("Loading Vibe Atlas...")

movies = load_processed_movies()
embeddings = load_embedding_cache(movies)
embedder = BGEEmbedder()

print(f"Ready! {len(movies):,} movies loaded.")


def discover_movies(query: str, number_of_results: int):
    if not query or not query.strip():
        return "<p class='empty'>Describe the movie atmosphere you're looking for.</p>"

    results = search_movies(
        query=query,
        frame=movies,
        embeddings=embeddings,
        embedder=embedder,
        top_k=int(number_of_results),
    )

    cards = []

    for rank, (_, movie) in enumerate(results.iterrows(), start=1):
        title = html.escape(str(movie["title"]))
        overview = html.escape(str(movie["overview"]))
        year = html.escape(str(movie.get("release_date", "Unknown")))
        score = float(movie["score"])

        cards.append(f"""
        <article class="movie-card">
            <div class="card-top">
                <span class="rank">MATCH {rank:02}</span>
                <span class="score">{score:.3f}</span>
            </div>
            <h2>{title}</h2>
            <div class="year">{year}</div>
            <div class="line"></div>
            <p>{overview}</p>
            <div class="card-footer">SEMANTIC MATCH</div>
        </article>
        """)

    return f"""
    <div class="results-heading">
        <h2>{len(results)} discoveries</h2>
        <p>Movies ranked by meaning and semantic similarity.</p>
    </div>
    <div class="movie-grid">
        {''.join(cards)}
    </div>
    """


CSS = """
.gradio-container {
    background: #090b12 !important;
    color: #f4f3fa !important;
}
#hero {
    text-align: center;
    padding: 55px 15px 35px;
}
#hero h1 {
    font-size: clamp(42px, 7vw, 76px);
    font-weight: 850;
    letter-spacing: -4px;
    margin: 0;
    color: #ffffff;
}
#hero h1 span {
    color: #a48aff;
}
#hero p {
    color: #999caf;
    font-size: 16px;
    margin-top: 12px;
}
#search-panel {
    max-width: 850px;
    margin: auto;
    background: #121521;
    border: 1px solid #292d40;
    border-radius: 20px;
    padding: 25px;
}
#discover {
    background: #8065f5 !important;
    border: none !important;
    font-weight: 750;
}
#results {
    max-width: 1150px;
    margin: 40px auto;
}
.results-heading h2 {
    font-size: 25px;
    margin-bottom: 5px;
}
.results-heading p, .year {
    color: #9298aa;
}
.movie-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 18px;
    margin-top: 22px;
}
.movie-card {
    background: #121521;
    border: 1px solid #292d40;
    border-radius: 17px;
    padding: 23px;
    transition: 0.2s ease;
}
.movie-card:hover {
    border-color: #8065f5;
    transform: translateY(-3px);
}
.card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.rank, .card-footer {
    color: #a48aff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
}
.score {
    color: #c4b4ff;
    background: #252039;
    padding: 7px 10px;
    border-radius: 8px;
    font-weight: 750;
}
.movie-card h2 {
    font-size: 21px;
    margin: 20px 0 5px;
}
.line {
    height: 1px;
    background: #292d40;
    margin: 18px 0;
}
.movie-card p {
    color: #c0c4d1;
    font-size: 14px;
    line-height: 1.75;
}
.card-footer {
    margin-top: 20px;
}
.empty {
    color: #b9a9ff;
    text-align: center;
    padding: 30px;
}
footer {
    text-align: center;
    color: #747b8e;
    padding: 35px 10px;
    font-size: 12px;
}
"""

with gr.Blocks(
    title="Vibe Atlas | Movie Discovery",
    theme=gr.themes.Base(
        primary_hue="violet",
        neutral_hue="slate",
    ),
    css=CSS,
) as demo:

    gr.HTML("""
        <header id="hero">
            <h1>VIBE <span>ATLAS</span></h1>
            <p>Find the movie that matches your imagination.</p>
        </header>
    """)

    with gr.Column(elem_id="search-panel"):
        gr.Markdown("### Describe what you want to experience")

        query = gr.Textbox(
            placeholder=(
                "A lonely detective investigating a mystery "
                "in a rainy city, with a dark and melancholic atmosphere..."
            ),
            lines=4,
            show_label=False,
        )

        amount = gr.Slider(
            minimum=3,
            maximum=20,
            value=10,
            step=1,
            label="Number of movie discoveries",
        )

        discover = gr.Button(
            "✦  Discover Movies",
            variant="primary",
            elem_id="discover",
        )

    output = gr.HTML(elem_id="results")

    discover.click(
        fn=discover_movies,
        inputs=[query, amount],
        outputs=output,
    )

    query.submit(
        fn=discover_movies,
        inputs=[query, amount],
        outputs=output,
    )

    gr.HTML("""
        <footer>
            VIBE ATLAS · SEMANTIC MOVIE DISCOVERY · POWERED BY MACHINE LEARNING
        </footer>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
