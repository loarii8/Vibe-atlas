
import typer
from rich.console import Console
from rich.table import Table

from vibe_atlas.config import CACHE_DIR, DEFAULT_SAMPLE_SIZE, MODEL_ID
from vibe_atlas.data.load_text import load_processed_movies, prepare_dataset
from vibe_atlas.embeddings.cache import (
    load_embedding_cache,
    save_embedding_cache,
)
from vibe_atlas.embeddings.text import BGEEmbedder
from vibe_atlas.search.text_search import search_movies
from vibe_atlas.atlas.map import build_atlas, save_atlas


app = typer.Typer(
    no_args_is_help=True,
    help="Vibe Atlas — discover movies by atmosphere.",
)

console = Console()


@app.command("prepare-data")
def prepare_data(
    limit: int = typer.Option(DEFAULT_SAMPLE_SIZE, min=1),
    seed: int = typer.Option(42),
):
    """Download and clean a reproducible sample of the selected dataset."""
    prepare_dataset(limit=limit, seed=seed)


@app.command("build-index")
def build_index():
    """Compute movie embeddings once and save the validated local cache."""
    frame = load_processed_movies()
    embedder = BGEEmbedder()

    console.print(
        f"Loading {MODEL_ID} on CPU. First run downloads the model."
    )

    vectors = embedder.encode_documents(
        frame["search_text"].tolist()
    )

    save_embedding_cache(
        vectors,
        frame,
        model_id=embedder.model_id,
        cache_dir=CACHE_DIR,
    )

    console.print(
        f"[green]Indexed {len(frame):,} movies.[/green]"
    )


@app.command()
def search(
    query: str = typer.Argument(...),
    top_k: int = typer.Option(
        10,
        "--top-k",
        "-k",
        min=1,
        max=50,
    ),
):
    """Search movie descriptions using a natural-language vibe."""
    frame = load_processed_movies()
    vectors = load_embedding_cache(frame)

    results = search_movies(
        query,
        frame,
        vectors,
        BGEEmbedder(),
        top_k=top_k,
    )

    table = Table(title=f"Vibe Atlas: {query}")

    for heading in ("#", "Title", "Release", "Score", "Overview"):
        table.add_column(heading)

    for i, row in results.iterrows():
        overview = str(row.get("overview", ""))

        if len(overview) > 130:
            overview = overview[:127] + "..."

        table.add_row(
            str(i + 1),
            str(row["title"]),
            str(row.get("release_date", "")),
            f"{row['score']:.3f}",
            overview,
        )

    console.print(table)
    console.print(
        "[dim]Scores are relative ranking signals, not probabilities.[/dim]"
    )


@app.command("build-atlas")
def build_atlas_command(
    clusters: int = typer.Option(
        12,
        "--clusters",
        "-c",
        min=2,
        max=100,
    ),
):
    """Build an interactive 2D map of movie meanings."""

    frame = load_processed_movies()
    vectors = load_embedding_cache(frame)

    console.print("[bold cyan]Building Vibe Atlas...[/bold cyan]")
    console.print(f"Movies: {len(frame):,}")
    console.print(f"Clusters: {clusters}")

    atlas = build_atlas(
        frame,
        vectors,
        n_clusters=clusters,
    )

    data_path, html_path = save_atlas(
        atlas,
        frame,
        n_clusters=clusters,
    )

    console.print("[green]Atlas successfully generated![/green]")
    console.print(f"Data: {data_path}")
    console.print(f"Interactive map: {html_path}")
    console.print(
        "[dim]Open the HTML file in your browser to explore the map.[/dim]"
    )


if __name__ == "__main__":
    app()
