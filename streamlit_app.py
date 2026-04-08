import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np
import cv2
import torch.nn.functional as F

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Cervical Cancer Detection", layout="wide")

# -------------------- LOAD MODEL (CACHE) --------------------
@st.cache_resource
def load_model():
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 5)

    import gdown
    import os

    MODEL_PATH = "model_resnet.pth"

    # correct download link format
    url = "https://drive.google.com/uc?id=1c8zu-T-wjqyzLkDmxTmaAJU1gpYSCklz"

    if not os.path.exists(MODEL_PATH):
        gdown.download(url, MODEL_PATH, quiet=False)

    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    return model

model = load_model()

# -------------------- CLASSES --------------------
classes = [
    'Dyskeratotic',
    'Koilocytotic',
    'Metaplastic',
    'Parabasal',
    'Superficial-Intermediate'
]

# -------------------- TRANSFORM --------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------- IMAGE PROCESSING --------------------
def process_image(image):
    resized = image.resize((128, 128))

    gray = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2GRAY)
    processed = cv2.GaussianBlur(gray, (5, 5), 0)
    _, segmented = cv2.threshold(processed, 127, 255, cv2.THRESH_BINARY)

    return gray, processed, segmented

# -------------------- PREDICTION --------------------
def predict(image):
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image_tensor)
        probs = F.softmax(output, dim=1)
        _, predicted = torch.max(output, 1)

    predicted_class = classes[predicted.item()]

    # classification logic
    if predicted_class in ["Superficial-Intermediate", "Parabasal"]:
        final_result = "Normal Cell"
    elif predicted_class in ["Metaplastic", "Koilocytotic"]:
        final_result = "Abnormal Cell"
    elif predicted_class == "Dyskeratotic":
        final_result = "Cancer Cell"

    return final_result, predicted_class, probs

# -------------------- UI --------------------
st.title("🧬 Cervical Cancer Detection System")

uploaded_file = st.file_uploader("Upload a cervical cell image", type=["jpg", "png", "jpeg", "bmp"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("📷 Original Image")
    st.image(image, use_container_width=True)

    # Process images
    gray, processed, segmented = process_image(image)

    st.subheader("🧪 Image Processing Steps")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(gray, caption="Depth (Grayscale)", use_container_width=True)
    with col2:
        st.image(processed, caption="Processed (Blurred)", use_container_width=True)
    with col3:
        st.image(segmented, caption="Segmented", use_container_width=True)

    # Prediction
    result, cell_type, probs = predict(image)

    st.subheader("🔍 Prediction Result")
    st.success(f"Final Result: {result}")
    st.info(f"Cell Type: {cell_type}")

    st.subheader("📊 Confidence Scores")
    for i, prob in enumerate(probs[0]):
        st.write(f"{classes[i]}: {prob.item():.4f}")