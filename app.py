import json
import os
import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# 1. Set up the browser tab title and clean page layout
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide"
)

# 2. Load our AI brain and 15 disease names ONCE so the website stays super fast
@st.cache_resource
def load_brain():
    model_path = (
        "plant_disease_model_slim.keras"
        if os.path.exists("plant_disease_model_slim.keras")
        else "plant_disease_model.keras"
    )
    model = tf.keras.models.load_model(model_path, compile=False)
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

# 3. Simple, actionable advice for each of our 15 leaf categories
RECOMMENDATIONS = {
    "Pepper__bell___Bacterial_spot": "Remove heavily infected leaves, avoid overhead watering, and apply a copper-based bactericide.",
    "Pepper__bell___healthy": "Your bell pepper plant looks healthy! Keep up regular watering and sunlight.",
    "Potato___Early_blight": "Prune affected lower leaves, rotate crops next season, and apply a recommended fungicide (like chlorothalonil or copper).",
    "Potato___Late_blight": "Act quickly—remove infected plants immediately to stop spread, and apply a late-blight fungicide.",
    "Potato___healthy": "Your potato plant looks healthy! Continue normal care and monitor regularly.",
    "Tomato_Bacterial_spot": "Remove spotted leaves, keep foliage dry when watering, and apply a copper-based spray.",
    "Tomato_Early_blight": "Trim lower infected leaves, add mulch around the base, and apply a protective fungicide.",
    "Tomato_Late_blight": "Remove and destroy affected leaves right away and apply a copper or chlorothalonil fungicide.",
    "Tomato_Leaf_Mold": "Improve airflow around the plants, lower humidity, water at the soil level, and use a fungicide if needed.",
    "Tomato_Septoria_leaf_spot": "Remove infected lower leaves, avoid splashing water on leaves, and apply a fungicide.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spray the undersides of leaves with water or apply neem oil / insecticidal soap.",
    "Tomato__Target_Spot": "Improve air circulation, avoid overhead watering, and apply a broad-spectrum fungicide.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Control whiteflies (which spread this virus) using neem oil or sticky traps, and isolate infected plants.",
    "Tomato__Tomato_mosaic_virus": "Remove infected plants, wash hands and garden tools thoroughly with soap, and avoid handling healthy plants right after.",
    "Tomato_healthy": "Your tomato plant looks healthy! Keep up your current watering and care routine."
}

# 4. Grad-CAM: Turn on the AI's glowing heat camera
def make_gradcam_heatmap(img_array, model):
    base = model.get_layer("efficientnetb0")
    head_layers = model.layers[model.layers.index(base) + 1:]

    with tf.GradientTape() as tape:
        conv_outputs = base(img_array, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in head_layers:
            x = layer(x, training=False)
        pred_index = tf.argmax(x[0])
        top_score = x[:, pred_index]

    grads = tape.gradient(top_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index.numpy()), float(x[0][pred_index].numpy())

def overlay_heatmap(original_img, heatmap, alpha=0.45):
    jet = plt.get_cmap("jet")
    colored = (jet(np.uint8(255 * heatmap))[:, :, :3] * 255).astype("uint8")
    colored_img = Image.fromarray(colored).resize((224, 224))
    blended = np.uint8(np.array(colored_img) * alpha + original_img * (1 - alpha))
    return blended

# --- WEBSITE INTERFACE ---
st.title("🌿 Automated Plant Disease Detector")
st.write("Upload a clear photo of a **Bell Pepper, Potato, or Tomato** leaf to get an instant AI diagnosis, confidence score, Grad-CAM heatmap, and care advice.")

model, class_names = load_brain()

uploaded_file = st.file_uploader("Choose a leaf image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open the uploaded photo and resize it to 224x224 for our AI
    raw_img = Image.open(uploaded_file).convert("RGB")
    resized_img = raw_img.resize((224, 224))
    img_array = np.expand_dims(np.array(resized_img, dtype=np.float32), axis=0)

    # Run our AI brain and build the glowing heatmap
    with st.spinner("Analyzing leaf..."):
        heatmap, pred_idx, confidence = make_gradcam_heatmap(img_array, model)
        pred_label = class_names[pred_idx]
        clean_name = pred_label.replace("___", " — ").replace("__", " — ").replace("_", " ")
        advice = RECOMMENDATIONS.get(pred_label, "Monitor the plant closely and consult a local agriculture expert.")
        heatmap_img = overlay_heatmap(np.array(resized_img), heatmap)

    # Show the diagnosis and confidence score
    st.divider()
    if "healthy" in pred_label.lower():
        st.success(f"**Detected:** {clean_name}")
    else:
        st.warning(f"**Detected:** {clean_name}")

    st.metric(label="AI Confidence Score", value=f"{confidence * 100:.2f}%")
    st.info(f"**Suggested Action:** {advice}")

    # Display Original Leaf and Grad-CAM Heatmap side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Leaf")
        st.image(resized_img, width="stretch")
    with col2:
        st.subheader("AI Attention Heatmap (Grad-CAM)")
        st.image(heatmap_img, width="stretch")
        st.caption("Red/yellow areas highlight the exact spots the AI focused on to make its diagnosis.")
