"""Streamlit controls for explicit SVD export and independent archive import."""
import streamlit as st

from core.controller import Studio
from storage.format import MAX_FILE
from storage.vcomp import read_model

OPEN_PAGE = "Open VectorCompress File"


def export_section(lab: Studio) -> None:
    """Use the preview's controls so its precision always matches the download."""
    st.header("Export as VectorCompress File")
    result = lab.last
    stats = result.stats
    h, w = result.frame.pixels.shape[:2]
    with st.container(border=True):
        st.write(f"**{w:,} × {h:,} · {result.frame.mode} · Rank {stats['rank']} per channel · "
                 f"{stats['precision']}**")
        st.caption("Change Number precision above to update both preview and export. "
                   "The file includes the source filename, selected factors and any alpha channel.")
        if st.button("Generate .vcomp", key="generate_vcomp", type="primary"):
            try:
                with st.spinner("Packing the selected factors and measuring the download…"):
                    lab.export_svd()
            except (ValueError, OSError, MemoryError) as exc:
                st.error(str(exc) or "Try a smaller rank or working image.")
        data = lab.svd_archive
        columns = st.columns(4)
        for col, label, key in zip(columns,
                ("Original upload", "Working pixels", "SVD factors", "Actual .vcomp"),
                ("source_bytes", "pixel_bytes", "factor_bytes", "vcomp_bytes")):
            col.metric(label, f"{stats[key]:,} B" if stats[key] is not None else "Pending")
        if data is None:
            st.caption("Generate the file to measure its final size. Rank changes reuse the SVD.")
            return
        delta = len(data) - stats["source_bytes"]
        if delta > 0:
            st.warning(f"The .vcomp is {delta:,} bytes larger than the upload. "
                       f"Storage savings are {stats['saved_pct']:.2f}%.")
        elif delta < 0:
            st.info(f"The .vcomp saves {-delta:,} bytes ({stats['saved_pct']:.2f}%) against the upload.")
        else:
            st.info("The files are the same size. Storage savings are 0%.")
        a, b, c = st.columns(3)
        a.metric("Upload / .vcomp", f"{stats['ratio']:.3f}×")
        b.metric("Savings vs working pixels", f"{stats['pixel_saved_pct']:.2f}%")
        c.metric("ZIP and manifest", f"{stats['serialization_overhead_bytes']:,} B")
        st.caption(f"Original decoded pixels used {stats['original_pixel_bytes']:,} B "
                   f"({stats['original_pixel_saved_pct']:.2f}% savings). "
                   f"Unchanged alpha accounts for {stats['alpha_bytes']:,} raw bytes. "
                   "Resizing or changing colour mode affects comparisons with the original.")
        st.download_button("Download .vcomp", data, file_name="compressed_image.vcomp",
                           mime="application/octet-stream", on_click="ignore", type="primary")
        st.caption("To restore the image later, choose Open VectorCompress File in the sidebar.")


def open_archive(_lab: Studio | None = None) -> None:
    """Decode a separate upload without touching a workspace, sample or source image."""
    st.write("Open a saved .vcomp to reconstruct its image. The original photograph is not needed.")
    upload = st.file_uploader("Choose a .vcomp file", type=["vcomp"], key="open_vcomp")
    if upload is None:
        st.caption("Files up to 64 MiB are supported. The decoded image can be saved as PNG.")
        return
    if upload.size > MAX_FILE:
        st.error("Archive exceeds 64 MiB.")
        return
    try:
        with st.spinner("Validating the manifest and numerical arrays…"):
            model = read_model(upload.getvalue())
        with st.spinner("Reconstructing the stored channels…"):
            frame = model.decode()
    except (ValueError, OSError, MemoryError) as exc:
        st.error(str(exc) or "Cannot decode this file. Try a smaller valid .vcomp.")
        return
    meta = model.meta
    if meta["version"] == 4:
        st.success("All pixels verified. This lossless file restores the full image without the source metadata.")
        st.image(frame.image(), caption=f"{meta['width']} × {meta['height']} · {frame.mode}", width="stretch")
        st.download_button("Download restored PNG", frame.png(), file_name="restored.png",
                           mime="image/png", on_click="ignore", type="primary")
        with st.expander("How this file works"):
            st.write("A rank-one SVD estimates each color plane. The file also stores the exact difference from that estimate. Adding it back restores every pixel.")
            st.json(meta)
        return
    params = meta["params"]
    ranks = params.get("ranks") or [params.get("rank", params.get("components", "Per tile"))]
    if meta["version"] == 3:
        from storage.block_format import INDEX
        values = model.arrays[INDEX][:,7]
        ranks = [f"{values.min()}–{values.max()} per block"]
        st.caption(f"{params['grid_rows']} × {params['grid_cols']} blocks per channel · "
                   f"{params['tile_h']} × {params['tile_w']} nominal block size · "
                   f"{params['target_bytes']:,} B total numerical target")
    a, b, c = st.columns(3)
    a.metric("Algorithm", meta["algorithm"])
    b.metric("Retained rank / components", ", ".join(map(str, ranks)))
    c.metric("Stored precision", meta["precision"])
    st.image(frame.image(), caption=f"{meta['width']} × {meta['height']} · {frame.mode} · "
             f"Format v{meta['version']} · {upload.size:,} bytes", width="stretch")
    st.download_button("Download decoded PNG", frame.png(), file_name="reconstructed.png",
                       mime="image/png", on_click="ignore", type="primary")
    with st.expander("Stored metadata and array checksums"):
        st.json(meta)
