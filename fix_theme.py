from pathlib import Path

path = Path("src/vibe_atlas/webapp/app.py")
source = path.read_text()

old_theme = '''theme=gr.themes.Base(
            primary_hue="violet",
            neutral_hue="slate",
        ),'''

new_theme = '''theme=gr.themes.Base(
            primary_hue="green",
            neutral_hue="stone",
        ),'''

if old_theme not in source:
    raise SystemExit("Could not find the old theme settings. No changes made.")

source = source.replace(old_theme, new_theme, 1)

css_start = source.index('CSS = """')
css_end = source.index('\n"""', css_start)

extra_css = r"""

/* ==========================================================
   FINAL CONTROL FIX — CREAM & FOREST GREEN
   ========================================================== */

/* Search panel and every nested Gradio wrapper */
#search-panel,
#search-panel > *,
#search-panel .block,
#search-panel .wrap,
#search-panel .container,
#search-panel .input-container,
#search-panel .wrap-inner,
#search-panel [data-testid="textbox"],
#search-panel [data-testid="textbox"] > *,
#search-panel [data-testid="textbox"] .container {
    background: #FFFCF5 !important;
    background-color: #FFFCF5 !important;
    color: #183D30 !important;
}

/* Actual text input */
#search-panel textarea,
#search-panel input,
#search-panel [role="textbox"],
#search-panel [data-testid="textbox"] textarea,
#search-panel [data-testid="textbox"] input {
    background: #FFFEFA !important;
    background-color: #FFFEFA !important;
    color: #183D30 !important;
    border: 1px solid #CFCBBC !important;
    border-radius: 11px !important;
    box-shadow: none !important;
    color-scheme: light !important;
}

/* Placeholder and focus */
#search-panel textarea::placeholder,
#search-panel input::placeholder {
    color: #89968A !important;
    opacity: 1 !important;
}

#search-panel textarea:focus,
#search-panel input:focus {
    border-color: #78977D !important;
    box-shadow: 0 0 0 3px rgba(120,151,125,.18) !important;
    outline: none !important;
}

/* Slider container */
.gradio-container [data-testid="slider"],
.gradio-container [data-testid="slider"] > *,
.gradio-container [data-testid="slider"] .wrap,
.gradio-container .slider-container {
    background: transparent !important;
    color: #183D30 !important;
}

/* Slider track and thumb */
.gradio-container input[type="range"] {
    accent-color: #285B43 !important;
    color-scheme: light !important;
}

.gradio-container input[type="range"]::-webkit-slider-runnable-track {
    background: #D8E2D4 !important;
}

.gradio-container input[type="range"]::-webkit-slider-thumb {
    background: #285B43 !important;
    border-color: #285B43 !important;
}

.gradio-container input[type="range"]::-moz-range-track {
    background: #D8E2D4 !important;
}

.gradio-container input[type="range"]::-moz-range-progress {
    background: #285B43 !important;
}

.gradio-container input[type="range"]::-moz-range-thumb {
    background: #285B43 !important;
    border-color: #285B43 !important;
}

/* Slider labels and values */
.gradio-container [data-testid="slider"] label,
.gradio-container [data-testid="slider"] span,
.gradio-container .slider-container label {
    color: #345746 !important;
}

/* Remove any remaining dark input surfaces */
.gradio-container input:not([type="range"]):not([type="checkbox"]):not([type="radio"]),
.gradio-container textarea,
.gradio-container select {
    background-color: #FFFEFA !important;
    color: #183D30 !important;
    border-color: #CFCBBC !important;
    color-scheme: light !important;
}

/* Consistent primary controls */
.gradio-container button.primary,
.gradio-container button[variant="primary"],
#discover {
    background: #285B43 !important;
    color: #FFFDF6 !important;
    border-color: #285B43 !important;
}

.gradio-container button.primary:hover,
#discover:hover {
    background: #173D30 !important;
    border-color: #173D30 !important;
}
"""

source = source[:css_end] + extra_css + source[css_end:]

path.write_text(source)
print("Vibe Atlas theme updated successfully.")
print("Cream search controls and forest-green slider styling added.")
print("Gradio theme changed from violet/slate to green/stone.")
