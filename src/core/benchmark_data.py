"""Offline fixtures. Only ordinary package files are read, never sample download APIs."""
from io import BytesIO
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .images import demo, integer, png_bytes

SAMPLES = {
    "Alpine": ("Landscape", "Synthetic lake, ridgelines, sky and reflected light."),
    "Temple": ("Architecture", "Photograph with detailed roof tiles, foliage and masonry."),
    "Gravel": ("Texture", "Photographic stone texture, high local variation. Gray repeated across RGB."),
    "Notes": ("Document", "Synthetic equations, ruled lines and small high-contrast text."),
    "Orbit": ("Graphics", "Synthetic colour ramps with sharp circular boundaries."),
    "Astronaut": ("High-detail photograph", "NASA portrait with fabric, equipment and smooth backgrounds."),
    "Camera": ("High-detail photograph", "Photograph with a silhouette and fine grass. Gray repeated across RGB."),
}
FILES = {
    "Temple": ("sklearn", "datasets/images/china.jpg"),
    "Gravel": ("skimage", "data/gravel.png"),
    "Astronaut": ("skimage", "data/astronaut.png"),
    "Camera": ("skimage", "data/camera.png"),
}


def _art(name):
    if name == "Alpine":
        return Image.open(BytesIO(demo()))
    if name == "Notes":
        im = Image.new("RGB",(768,512),"#fffdf5")
        d = ImageDraw.Draw(im)
        d.text((40,23),"Linear algebra   /   07",font=ImageFont.load_default(36),fill="#103c44")
        d.line((40,82,727,82),fill="#328270",width=4)
        for i,line in enumerate(("Write each channel as a matrix of real values.",
                "A = U diag(s) V^T", "The singular values decrease from left to right.",
                "A_k = sum of the first k weighted outer products.",
                "Energy retained = sum(s[:k]^2) / sum(s^2)",
                "The residual is measured in squared pixel units.",
                "What happens when the next rank exceeds the budget?",
                "Compare both reconstructions using the same ceiling.")):
            d.text((40,105+48*i),f"{i+1:02}    {line}",font=ImageFont.load_default(22),fill="#162e39")
        return im
    if name == "Orbit":
        y,x = np.mgrid[0:512,0:768]
        im = Image.fromarray(np.stack((28+x/6+y/15,64+y/4,158+x/10-y/8),axis=2).astype("uint8"))
        draw = ImageDraw.Draw(im)
        draw.ellipse((105,126,360,381),fill="#f3c377")
        draw.ellipse((298,40,651,393),outline="#edf8ed",width=7)
        draw.ellipse((507,279,657,429),fill="#144959")
        return im
    package, rel = FILES[name]
    spec = find_spec(package)
    path = Path(spec.origin).parent / rel if spec else None
    if path is None or not path.is_file():
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "study" / "images" / (name+".png")
    return Image.open(path)


def sample_bytes(name: str, width=384, height=256) -> bytes:
    if name not in SAMPLES:
        raise ValueError("Unknown benchmark image.")
    size = (integer(width,16,1024,"Width"),integer(height,16,1024,"Height"))
    with _art(name) as im:
        return png_bytes(ImageOps.fit(im.convert("RGB"),size,method=Image.Resampling.LANCZOS))
