from base64 import b64encode
import numpy as np
from PIL import Image, ImageDraw
from core.images import png_bytes


def data_url(image):
    return "data:image/png;base64,"+b64encode(png_bytes(image)).decode("ascii")


def comparison(a,b):
    # Both images share the same viewport, so zoom and panning stay aligned.
    return f"""<style>body{{margin:0;font:13px system-ui;color:#597177}}
    .stage{{position:relative;background:#cad9d9;line-height:0}}
    img{{width:100%}}#top{{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}}
    #edge{{position:absolute;top:0;bottom:0;width:2px;background:white;left:50%}}
    input{{width:99%;accent-color:#087666}}.stage input{{position:absolute;inset:0;opacity:0;height:100%;cursor:ew-resize}}
    </style><div style="overflow:auto;max-height:432px"><div class="stage" id="stage">
    <img src="{data_url(a)}"><img id="top" src="{data_url(b)}"><div id="edge"></div>
    <input aria-label="Drag image split" type="range" value="50" oninput="split(this.value)"></div></div>
    <span style="float:right">Reconstruction</span>Reference
    <input type="range" aria-label="Image split" id="splitter" oninput="split(this.value)">
    <label>Zoom <select onchange="document.getElementById('stage').style.width=this.value+'%'">
    <option value="100">1×</option><option value="200">2×</option><option value="400">4×</option></select></label>
    <script>function split(x){{document.getElementById('top').style.clipPath='inset(0 0 0 '+x+'%)';
    document.getElementById('edge').style.left=x+'%';document.getElementById('splitter').value=x}}</script>"""


def overlay(image,h,w):
    out=image.convert("RGB")
    d=ImageDraw.Draw(out,"RGBA")
    for x in range(w,out.width,w):
        d.line((x,0,x,out.height),fill=(255,255,255,150))
    for y in range(h,out.height,h):
        d.line((0,y,out.width,y),fill=(255,255,255,150))
    return out


def principal_image(axis,side):
    a=axis.reshape(-1,side,side).transpose(1,2,0)
    a=(127.5+127.5*a/max(np.max(np.abs(a)),1e-12)).clip(0,255).astype(np.uint8)
    return Image.fromarray(a.squeeze()).resize((128,128),Image.Resampling.NEAREST)
