"""Writes assets/badges/*.svg. Needs Pillow and DejaVu Sans, whose letters are as wide as Verdana's."""
from pathlib import Path

from PIL import ImageFont

FONT = ImageFont.truetype("DejaVuSans.ttf", 110)
GREY, GREEN = "#4a554f", "#1f8055"
BADGES = {
    "license": ("license", "Apache-2.0"),
    "parameters": ("parameters", "4.5M"),
    "weights": ("weights", "5.1 MB a voice"),
    "browser": ("runs in the browser", "demo"),
    "python": ("python", "3.11"),
}

for name, words in BADGES.items():
    lengths = [round(FONT.getlength(w)) for w in words]
    left, right = (round(n / 10) + 10 for n in lengths)
    label = ": ".join(words)
    texts = "".join(
        f'<text x="{x * 10:.0f}" y="140" textLength="{n}" transform="scale(.1)">{w}</text>'
        for w, n, x in zip(words, lengths, (left / 2, left + right / 2))
    )
    Path(__file__).parent.parent.joinpath("badges", f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + right}" height="20" role="img" aria-label="{label}"><title>{label}</title>'
        f'<g shape-rendering="crispEdges"><rect width="{left}" height="20" fill="{GREY}"/><rect x="{left}" width="{right}" height="20" fill="{GREEN}"/></g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" text-rendering="geometricPrecision" font-size="110">{texts}</g></svg>\n'
    )
