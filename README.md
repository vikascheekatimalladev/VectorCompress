# VectorCompress

Compress and compare photos in your browser. Use lossless SVD compression to restore every pixel, or experiment with smaller, lossy copies. Images stay on your device.

[Open the editor](https://vectorcompress-brown.vercel.app) · [Vercel project](https://vercel.com/vikascheekatimalla-9078s-projects/vectorcompress)

## Using the editor

1. Choose an image or drop it on the page. The sample is an AI-generated photo illustration.
2. Try JPG for photos or WebP for images with transparent backgrounds. Choose PNG to save the rendered pixels at the selected size. The quality percentage is an encoder setting, not a measured similarity score.
3. Drag the divider and check the measured sizes. Download the copy you want to keep. The app never replaces the source.
4. To experiment with the project’s own compression algorithm, select .vcomp. The quality slider selects how many SVD patterns to retain. Use [Restore](https://vectorcompress-brown.vercel.app/#open) to reconstruct a PNG. The decoded preview cannot restore discarded detail.
5. Open [Image lab](https://vectorcompress-brown.vercel.app/#lab) for SVD, PCA, adaptive compression, comparisons, vector examples, benchmarks and reports. The lab starts with a separate copy up to 768 pixels on its longest side. Choose Change image inside the lab to work at another size. Download results before changing source images or reloading.

## Lossless compression

Turn on **Lossless compression** in the editor. This selects .vcomp and uses full resolution even if a resize was previously selected. Wait for **All pixels verified**, check the measured size and download the archive. On any device, choose [Restore](https://vectorcompress-brown.vercel.app/#open), select the .vcomp, then download the restored PNG. Some already compressed inputs will produce a larger file.

The reference is the oriented 8-bit image, including transparency. JPEG uses the browser’s full-resolution RGB decode. PNG and WebP use Pillow directly to avoid losing color under transparent pixels. Indexed images become RGB or RGBA. The original container, metadata, ICC profiles and palette structure are not stored. The editor accepts still images up to 32 MiB, 16 megapixels and 16,384 pixels per side. Unsupported 16-bit PNGs are rejected in lossless mode.

### Version 4 file format

- The encoder in `src/storage/lossless.py` uses a reversible change of color planes (R−G, G, B−G) and processes alpha separately. Grayscale keeps its native planes.
- Each plane gets a rank-one SVD approximation. For larger planes a seeded, five-dimensional randomized projection reduces the work. The left and right factors, with the singular value folded in, use signed 16-bit fixed point. Decoding repeats the same integer prediction on every device.
- The correction is the sample minus the integer prediction modulo 256. A reversible horizontal, vertical, combined or identity filter makes residuals easier to compress. DEFLATE compresses the factors and residuals in the archive. Modular addition exactly recovers the original samples.
- The only entries are `metadata.json`, `factors.i16` and `residual.bin`. Before download and on restore the decoder checks the recovered pixel buffer, dimensions and mode against the source SHA-256 checksum. This detects corruption but does not authenticate the sender.
- Legacy archives and old embedded backups remain readable. Ordinary downloads can match their open source in the current tab only. No new download embeds an original file.

Run the codec tests from this folder with NumPy and Pillow installed using `PYTHONPATH=src python3 -m unittest discover -s tests`.

## Project layout

- `index.html` and `web/` contain the main editor, sample, and browser encoder controls. Standard formats use browser canvas encoders. WebP export depends on browser support. Browser processing may remove metadata and is for still images only.
- `web/worker.js` loads Pyodide with NumPy and Pillow on demand for the existing .vcomp reader and SVD writer. The standard lossy encoder uses up to 128 patterns per channel and 32-bit factors. It passes a PNG of the working pixels to Python, so judge savings against the selected file size shown in the editor.
- `lab.html` runs the advanced Streamlit interface inside the browser using [stlite](https://github.com/whitphx/stlite) and Pyodide. Loading the lab requires libraries from jsDelivr and PyPI. Image data stays on the device.
- `src/` contains the application code, theme, and recorded study used by the hosted app.
- `site/` contains the generated static deployment and the local Vercel project link. The Python source inside `site/vectorcompress.zip` is publicly downloadable. Keep private data and credentials out of the client code.
- The browser build uses the runtime’s package versions, Streamlit’s current width settings and bundled images as a fallback for missing sample photos. Live benchmark timings depend on the device. The recorded study retains its original environment and measurements.

## Run locally

Use npm and Python 3.11 or newer. Run these commands from the repository root.

```sh
npm ci
python3 build.py
python3 -m http.server 8156 --bind 127.0.0.1 --directory site
```

Open [localhost](http://127.0.0.1:8156/). The first use of the Python tools requires an internet connection to load the browser runtime.

## Publish to Vercel

Build the site as above. From the generated `site/` folder, link the correct Vercel project with `vercel link` on your first deployment, then run `vercel deploy --prod`. Only the generated site is deployed.
