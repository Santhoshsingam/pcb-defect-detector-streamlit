import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load your HuggingFace model
@st.cache_resource
def load_model():
    return YOLO("https://huggingface.co/santhosh1305/pcb-defect-detector/resolve/main/best.pt")

model = load_model()

# Class names
defect_classes = {
    0: "missing_hole",
    1: "mouse_bite",
    2: "open_circuit",
    3: "short",
    4: "spur",
    5: "spurious_copper"
}

st.set_page_config(page_title="PCB Defect Detector", layout="wide")

st.title("🔍 PCB Defect Detection System")
st.markdown("Upload a PCB image to detect defects using a trained YOLOv8 model.")

uploaded_file = st.file_uploader("Upload PCB image", type=["jpg","jpeg","png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing PCB..."):
        results = model(np.array(img))[0]
        output = results.plot()[..., ::-1]
        output_img = Image.fromarray(output)

    st.subheader("🔎 Detection Result")
    st.image(output_img, caption="Detected Defects", use_column_width=True)

    defect_summary = {}
    for b in results.boxes:
        cls = int(b.cls[0])
        name = defect_classes.get(cls, f"class_{cls}")
        defect_summary[name] = defect_summary.get(name, 0) + 1

    st.subheader("📊 Defect Report")
    if not defect_summary:
        st.success("✔ No defects detected! PCB is in good condition.")
    else:
        st.error("⚠ Defects detected:")
        for defect, count in defect_summary.items():
            st.write(f"- **{defect}**: {count}")

