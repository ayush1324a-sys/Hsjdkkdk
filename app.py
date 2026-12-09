import streamlit as st

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 PlantCare AI")
st.subheader("Plant Disease Identification System")

st.write(
    "Upload a plant leaf image to identify "
    "possible diseases using Artificial Intelligence."
)

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Leaf",
             use_container_width=True)

    st.info("Image uploaded successfully!")
    
