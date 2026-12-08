"""Vector wrapper around the photo-like mannequin: embeds the shaded render plus measurement guides."""

from typing import Dict

from app.vision.body_geometry import Point
from app.vision.compositing import silhouette_png_base64


def render_mannequin_svg(
    lm: Dict[str, Point],
    gender_presentation: str = "feminine",
    guides_svg: str = "",
) -> str:
    image = silhouette_png_base64(lm, (1000, 800), gender_presentation)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 800 1000" width="100%" height="100%" id="silhouette-svg" role="img" aria-label="Body silhouette based on your measurements">
  <image id="mannequin-render" href="{image}" xlink:href="{image}" x="0" y="0" width="800" height="1000" preserveAspectRatio="xMidYMid meet"/>
  {guides_svg}
</svg>'''
