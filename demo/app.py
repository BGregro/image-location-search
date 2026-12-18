"""Phone-friendly web demo: upload a photo, see where it was probably taken.

Runs locally (`python demo/app.py`) or as a Hugging Face Space. It only calls
the package's public `geolocate.locate()`, so any model improvement in
`src/geolocate` shows up here without touching this file.
"""

from __future__ import annotations

import html
import json
import os
import sys
import threading
from pathlib import Path

# Running from a checkout without `pip install -e .`: make `src/` importable.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import gradio as gr  # noqa: E402

from geolocate import DEFAULT_METHOD, locate  # noqa: E402

TOP_K = 5
VERSION = os.environ.get("GEOLOCATE_VERSION", "dev")
# GEOLOCATE_METHOD=streetclip uses the older, smaller models (~4 GB instead of ~25 GB).
METHOD = os.environ.get("GEOLOCATE_METHOD", DEFAULT_METHOD)


def _warm_up() -> None:
    """Load the models in the background so the first real guess is not extra slow.

    Uses the public locate() on a blank image, so it keeps working whatever
    models the package uses internally.
    """
    try:
        import tempfile

        from PIL import Image

        with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
            Image.new("RGB", (224, 224), "gray").save(f.name)
            locate(f.name, use_exif=False, geocode=False, method=METHOD)
        print("models loaded", file=sys.stderr)
    except Exception as e:  # never block the UI on this
        print(f"warm-up skipped: {e}", file=sys.stderr)


def guesses_of(loc) -> list[dict]:
    """Flatten a Location into a ranked list of guesses."""
    first = {
        "lat": loc.lat,
        "lon": loc.lon,
        "prob": loc.confidence,
        "place": str(loc.place) if loc.place else "",
    }
    return [first] + [
        {"lat": a["lat"], "lon": a["lon"], "prob": a.get("prob"), "place": a.get("place", "")}
        for a in loc.alternatives
    ]


def map_html(guesses: list[dict]) -> str:
    """A Leaflet map (OpenStreetMap tiles) with one numbered pin per guess.

    Gradio strips <script> tags from gr.HTML, so the map lives in an iframe's
    srcdoc where scripts are allowed.
    """
    data = json.dumps(guesses)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{{height:100%;margin:0}}
.pin{{border-radius:50%;color:#fff;font:bold 13px sans-serif;display:flex;
align-items:center;justify-content:center;border:2px solid #fff;box-shadow:0 1px 4px #0006}}</style>
</head><body><div id="m"></div><script>
const g = {data};
const m = L.map('m', {{worldCopyJump: true}});
L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'}}).addTo(m);
const pts = [];
g.slice().reverse().forEach((p, j) => {{
  const i = g.length - j;           // draw #1 last so it sits on top
  const best = i === 1, s = best ? 30 : 22;
  const icon = L.divIcon({{className: '', iconSize: [s, s], html:
    `<div class="pin" style="width:${{s}}px;height:${{s}}px;background:${{best ? '#d62728' : '#1f77b4'}}">${{i}}</div>`}});
  const pct = p.prob == null ? 'photo GPS' : (100 * p.prob).toFixed(1) + '%';
  L.marker([p.lat, p.lon], {{icon, zIndexOffset: best ? 1000 : 0}}).addTo(m)
    .bindPopup(`<b>#${{i}}</b> ${{p.place || ''}}<br>${{pct}}<br>${{p.lat.toFixed(4)}}, ${{p.lon.toFixed(4)}}`);
  pts.push([p.lat, p.lon]);
}});
if (pts.length === 1) m.setView(pts[0], 10);
else m.fitBounds(pts, {{padding: [30, 30], maxZoom: 8}});
</script></body></html>"""
    return (
        f'<iframe srcdoc="{html.escape(page, quote=True)}" '
        'style="width:100%;height:420px;border:0;border-radius:8px"></iframe>'
    )


def summary_md(loc, guesses: list[dict]) -> str:
    best = guesses[0]
    gmaps = f"https://www.google.com/maps?q={best['lat']:.6f},{best['lon']:.6f}"
    if loc.source == "exif":
        how = "Read from the photo's own GPS data, so this should be exact."
    else:
        how = f"AI guess ({loc.source}), confidence {best['prob']:.1%}."
    lines = [
        f"### 📍 {best['place'] or 'Unknown place'}",
        f"{how}  \n`{best['lat']:.5f}, {best['lon']:.5f}` · [Open in Google Maps]({gmaps})",
    ]
    if len(guesses) > 1:
        lines.append("\n**Other guesses**\n")
        for i, g in enumerate(guesses[1:], 2):
            link = f"https://www.google.com/maps?q={g['lat']:.6f},{g['lon']:.6f}"
            lines.append(f"{i}. [{g['place'] or 'map'}]({link}) · {g['prob']:.1%}")
    return "\n".join(lines)


def run(image_path: str | None, ignore_gps: bool):
    if not image_path:
        raise gr.Error("Pick or take a photo first.")
    loc = locate(image_path, top_k=TOP_K, use_exif=not ignore_gps, method=METHOD)
    guesses = guesses_of(loc)
    return map_html(guesses), summary_md(loc, guesses)


def build() -> gr.Blocks:
    # delete_cache: uploaded photos are removed from the server within an hour.
    with gr.Blocks(title="Where was this photo taken?", delete_cache=(1800, 3600)) as app:
        gr.Markdown("## Where was this photo taken?\nUpload or take a photo and the model guesses the spot.")
        # type="filepath" + image_mode=None hands us the uploaded file untouched,
        # so GPS data inside it survives (any conversion would strip it).
        photo = gr.Image(
            type="filepath", image_mode=None, label="Photo", sources=["upload", "clipboard"], height=320
        )
        ignore = gr.Checkbox(label="Ignore the photo's GPS data (test the AI on your own photos)")
        go = gr.Button("Guess location", variant="primary")
        out_map = gr.HTML()
        out_text = gr.Markdown()
        go.click(run, [photo, ignore], [out_map, out_text])
        gr.Markdown(f"<sub>Model: {METHOD}, version {VERSION}. Uploaded photos are deleted from the server within an hour.</sub>")
    return app


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    # DEMO_SHARE=1 asks Gradio for a temporary public https link (used by the
    # Colab notebook); DEMO_PASSWORD puts a login in front of the page.
    password = os.environ.get("DEMO_PASSWORD")
    build().queue(max_size=8).launch(
        server_name=os.environ.get("HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
        share=os.environ.get("DEMO_SHARE") == "1",
        auth=("me", password) if password else None,
    )
