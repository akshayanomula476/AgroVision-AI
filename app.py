
import streamlit as st
from PIL import Image
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌱",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5faf5;
}
h1 {
    color: #176b38;
}
.stButton button {
    background-color: #218c50;
    color: white;
    border-radius: 10px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Load AI model only once
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="neghani/plantvillage-mobilenetv2",
        revision="v1.0",
        device=-1
    )

# Header
st.title("🌱 AgroVision AI")
st.subheader("Intelligent Crop Disease Detection System")

st.write(
    "Helping farmers identify possible plant diseases "
    "using Artificial Intelligence."
)

st.divider()

# Sidebar
st.sidebar.title("About AgroVision")
st.sidebar.write(
    "AgroVision AI uses a pretrained deep learning "
    "model to classify plant leaf images."
)

st.sidebar.info(
    "Initial prototype supports the crop and disease "
    "categories included in its training dataset."
)

# Image upload
st.header("🔍 Analyze Your Plant")

uploaded_file = st.file_uploader(
    "Upload a clear plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        width=350
    )

    if st.button("Analyze Plant with AI"):

        try:
            with st.spinner(
                "AI is analyzing your plant image..."
            ):
                classifier = load_model()
                predictions = classifier(
                    image,
                    top_k=3
                )

            best = predictions[0]
            label = best["label"]
            confidence = best["score"] * 100

            st.divider()
            st.header("🌿 AI Analysis Results")

            if confidence < 50:
                st.warning(
                    "The model is uncertain. "
                    "Please upload a clearer leaf image."
                )

            else:
                if "___" in label:
                    crop, disease = label.split("___", 1)
                else:
                    crop = "Unknown crop"
                    disease = label

                crop = crop.replace("_", " ")
                disease = disease.replace("_", " ")

                st.success("AI analysis completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Detected Crop", crop.title())

                with col2:
                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                st.subheader("Predicted Plant Condition")

                if "healthy" in disease.lower():
                    st.success(
                        "The model predicts a healthy leaf."
                    )

                    st.write(
                        "Continue regular plant care and "
                        "monitor the plant periodically."
                    )

                else:
                    st.warning(
                        f"Possible condition: {disease.title()}"
                    )

                    st.write("Suggested next steps:")

                    st.write(
                        "- Inspect other leaves for similar signs."
                    )
                    st.write(
                        "- Keep the plant area clean."
                    )
                    st.write(
                        "- Avoid unnecessary wetting of leaves."
                    )
                    st.write(
                        "- Seek advice from a local agricultural "
                        "expert before treatment."
                    )

                st.divider()

                st.subheader("Other AI Predictions")

                for item in predictions:
                    st.write(
                        f"**{item['label'].replace('___', ' - ').replace('_', ' ')}**"
                    )
                    st.progress(float(item["score"]))

        except Exception as e:
            st.error(
                "Unable to analyze the image. "
                "Check your internet connection and installed libraries."
            )
            st.caption(str(e))

st.divider()

st.caption(
    "AgroVision AI | Open Innovation Project | "
    "Educational prototype. AI predictions are not "
    "confirmed diagnoses. Consult an agricultural expert."
)
