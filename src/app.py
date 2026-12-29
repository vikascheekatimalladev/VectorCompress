"""Advanced lab. The main editor passes in a copy of the selected image."""
from pathlib import Path
import numpy as np
import streamlit as st
from core.controller import Studio
from core.images import demo,read_image
from ui import studio

LABELS={
    "Overview":"Get started", "Image Studio":"Change image",
    "SVD Compression":"Adjust detail · SVD", "PCA Analysis":"Find patterns · PCA",
    "Adaptive Compression":"Adaptive blocks", "Quality Comparison":"Compare quality",
    "Vector Playground":"Explore vectors", "Benchmarking":"Performance tests",
    "Reports":"Save reports", studio.OPEN_PAGE:"Open .vcomp"
}
def working_image():
    data=Path("working.image")
    if data.is_file():
        try:
            return read_image(data.read_bytes(),Path("working.name").read_text(),max_side=768)
        except (ValueError,OSError):
            st.warning("The lab couldn’t read this file. Showing the lake sample instead.")
    return read_image(demo(),"Alpine lake · sample.png")

def main(default_page="Overview"):
    st.set_page_config(page_title="VectorCompress · Image lab",layout="wide")
    st.markdown(studio.STYLE,unsafe_allow_html=True)
    state=st.session_state
    with st.sidebar:
        st.subheader("Lab tools")
        if "nav" not in state:
            state.nav=default_page
        page=st.radio("Workspace",list(studio.PAGES),label_visibility="collapsed",key="nav",format_func=LABELS.get)
        st.divider()
        if page!=studio.OPEN_PAGE:
            if "lab" not in state:
                state.lab=Studio(working_image())
                state.revision=0
            source=state.lab.source
            st.image(source.frame.image(),width="stretch")
            st.text(source.name)
            st.caption(f"{source.frame.pixels.shape[1]} × {source.frame.pixels.shape[0]} · {source.frame.mode}")
            if source.meta["resized"]:
                st.caption("Resized for faster tests. Use Change image to work at a different size.")
        if st.button("Reset lab",width="stretch"):
            state.clear()
            st.rerun()
    st.title({"Overview":"Explore image compression","Adaptive Compression":"Adaptive compression",
              "PCA Analysis":"Pattern analysis (PCA)","SVD Compression":"Image detail (SVD)",
              "Quality Comparison":"Compare image quality","Image Studio":"Change the lab image"}.get(page,LABELS[page]))
    if page=="SVD Compression":
        st.write("Move the detail slider to keep more or fewer patterns. Higher values preserve more detail and use more space.")
    elif page=="PCA Analysis":
        st.write("This method finds patterns shared by small squares of your photo. Try keeping fewer patterns and check how the image changes.")
    elif page=="Vector Playground":
        st.write("Explore the math behind image compression. Change the numbers in an example to see how the vectors move.")
    if page in ("SVD Compression","PCA Analysis","Adaptive Compression","Quality Comparison","Benchmarking"):
        with st.expander("How to read the scores"):
            st.write("**MSE** measures pixel error. Lower is better. **PSNR** measures image quality in decibels. Higher is better. **SSIM** compares shapes and textures. A score near 1 means a close match.")
            st.write("**Rank** counts the patterns kept in the image. **Precision** controls the space each number takes. Use float32 for smaller files.")
    try:
        studio.PAGES[page](None if page==studio.OPEN_PAGE else state.lab)
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError,MemoryError,OSError) as e:
        st.error(str(e) or "Try a smaller image or a lower detail setting.")

if __name__=="__main__":
    main()
