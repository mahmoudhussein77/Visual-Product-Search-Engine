import streamlit as st
import numpy as np
from PIL import Image
from model_with_func import extract_features
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(layout="wide")

features_array = np.load("features_array.npy")
image_paths = np.load("image_paths.npy", allow_pickle=True)

def recommend(query_feature, top_k=5):

    query_feature = np.array(query_feature).reshape(1, -1)

    similarities = cosine_similarity(query_feature, features_array)[0]

    indices = similarities.argsort()[-top_k:][::-1]

    return [(image_paths[i], similarities[i]) for i in indices]


st.title("Visual Product Search Engine 🛍️")

uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "jfif", "webp"])

if uploaded_file:

    image = Image.open(uploaded_file)
    query_feature = extract_features(image)

    if query_feature is None:
        st.error("Failed to extract features")
        st.stop()

    if np.isnan(query_feature).any():
        st.error("Invalid feature vector")
        st.stop()

    results = recommend(query_feature)

    st.markdown("""
    <style>
        img {
            border-radius: 10px;
        }
        .stImage > img {
            object-fit: cover;
        }
    </style>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 3.8])

    with col_left:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col_right:
        st.subheader("Top Matches Products")

        cols = st.columns(len(results))

        for col, (img_path, score) in zip(cols, results):
            with col:
                st.image(img_path, use_container_width=True)
                st.caption(f"Similarity: {score:.2f}")