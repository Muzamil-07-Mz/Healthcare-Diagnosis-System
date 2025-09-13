import joblib
import streamlit as st
import torch
import matplotlib.pyplot as plt
import numpy as np
import base64
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the trained model and MultiLabelBinarizer
model = joblib.load("model/trained_model.pkl")  # Load trained model
mlb = joblib.load("model/mlb.pkl")  # Load the MultiLabelBinarizer

# Ensure model is on the correct device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

# Function to preprocess and predict diseases
def predict_disease(symptoms_text):
    inputs = tokenizer(symptoms_text, padding=True, truncation=True, max_length=512, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs).logits.sigmoid().cpu().numpy().squeeze()

    disease_probs = dict(zip(mlb.classes_, outputs))
    sorted_diseases = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    return sorted_diseases[:10]  # Return top 10 predictions

# Function to encode image in Base64
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# Encode background image
image_base64 = get_base64_image("model/frame-medical-equipment-desk.jpg")

# Apply custom CSS styles
st.markdown(
    f"""
    <style>
    /* Background Image */
    .stApp {{
        background-image: url("data:image/jpeg;base64,{image_base64}");
        background-size: cover;
        background-position: center;
    }}

    /* Centered Title */
    .title-text {{
        font-size: 36px;
        font-weight: bold;
        text-align: center;
        color: #FFFFFF;
        text-transform: uppercase;
        margin-bottom: 20px;
    }}

    /* Oval Text Input */
    .stTextArea textarea {{
        border-radius: 50px !important;
        border: 2px solid #ccc !important;
        padding: 12px 20px !important;
        font-size: 16px !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    /* Placeholder text (transparent) */
    .stTextArea textarea::placeholder {{
        color: rgba(94, 90, 90, 0.84);
        font-style: italic;
    }}

    /* Oval Predict Button with Glow */
    .stButton>button {{
        border-radius: 50px;
        background-color: #FF3B3B;
        color: white;
        font-size: 18px;
        padding: 12px 25px;
        border: none;
        transition: 0.3s ease-in-out;
    }}

    .stButton>button:hover {{
        box-shadow: 0px 0px 15px rgba(255, 0, 0, 0.8);
        background-color: #CC0000;
    }}

    .stButton>button:active {{
        background-color: #990000;
        box-shadow: 0px 0px 10px rgba(255, 0, 0, 1);
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# Streamlit UI
st.markdown('<div class="title-text">Health Care Diagnostic System</div>', unsafe_allow_html=True)
st.write("Enter symptoms to predict possible diseases.")

# User input
symptoms = st.text_area(
    "Enter symptoms:", 
    placeholder="Please enter symptoms to receive potential disease predictions"
)

if st.button("Predict"):
    if symptoms:
        predictions = predict_disease(symptoms)

        if predictions:
            st.subheader("Predicted Diseases with Probabilities:")
            for disease, prob in predictions:
                st.write(f"**{disease}: {prob * 100:.2f}%**")

            # Plot bar chart with a color palette
            st.subheader("Prediction Visualization")
            diseases = [d[0] for d in predictions]
            probabilities = [d[1] * 100 for d in predictions]  # Convert to percentage
            
            # Generate a color palette using 'viridis' colormap
            colors = plt.cm.viridis(np.linspace(0, 1, len(diseases)))

            fig, ax = plt.subplots(figsize=(8, 5))
            bars = ax.barh(diseases[::-1], probabilities[::-1], color=colors[::-1])  # Reverse order for better readability
            ax.set_xlabel("Probability (%)")
            ax.set_title("Predicted Disease Probabilities")

            # Add text labels with percentages
            for bar, v in zip(bars, probabilities[::-1]):
                ax.text(v + 1, bar.get_y() + bar.get_height()/2, f"{v:.2f}%", va="center", fontsize=10)

            st.pyplot(fig)

        else:
            st.warning("No diseases predicted. Try different symptoms.")
    else:
        st.warning("Please enter symptoms to proceed.")
