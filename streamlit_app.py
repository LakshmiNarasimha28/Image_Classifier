# import streamlit as st
# import numpy as np
# import pickle
# from tensorflow.keras.applications import MobileNetV2
# from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
# from tensorflow.keras.preprocessing import image
# from PIL import Image
# import io

# # ======== Model Loaders =========
# @st.cache_resource
# def load_model_and_encoder():
#     with open("saved_models/svm_model.pkl", "rb") as f:
#         model = pickle.load(f)
#     with open("saved_models/label_encoder.pkl", "rb") as f:
#         encoder = pickle.load(f)
#     return model, encoder

# @st.cache_resource
# def load_feature_extractor():
#     return MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

# # ======== Feature Extraction =========
# def extract_features(img_data, cnn_model):
#     img = Image.open(io.BytesIO(img_data)).convert("RGB")
#     img = img.resize((224, 224))
#     img_array = image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = preprocess_input(img_array)
#     features = cnn_model.predict(img_array)
#     return features.flatten(), img

# # ======== Streamlit UI =========
# st.set_page_config(page_title="🖼️ Image Classifier", layout="centered")
# st.title("🧠 Image Classifier")
# st.markdown("Upload an image and get a prediction using CNN + SVM.")

# with st.sidebar:
#     st.header("📌 Notes")
#     st.markdown("""
#     - Images are resized to **224×224**
#     - Model uses MobileNetV2 features
#     - Works best for animals, objects, and landscapes
#     """)

# uploaded = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

# if uploaded is not None:
#     try:
#         st.image(uploaded, caption="📷 Uploaded Image", use_container_width=True)

#         # Use status indicator properly
#         with st.status("🔍 Classifying...", expanded=False) as status:
#             model, encoder = load_model_and_encoder()
#             cnn = load_feature_extractor()

#             features, _ = extract_features(uploaded.read(), cnn)
#             probs = model.predict_proba([features])[0]
#             pred_index = np.argmax(probs)
#             prediction = encoder.inverse_transform([pred_index])[0]
#             confidence = probs[pred_index]

#             # Mark status as done
#             status.update(label="✅ Classification complete!", state="complete")

#             confidence_percent = confidence * 100

#         if confidence_percent < 40:
#             st.warning(f"🤔 Not confident about this prediction ({confidence_percent:.2f}%).\nTry another image or a clearer photo.")
#             st.write(f"🧪 Predicted Class (low confidence): **{prediction}**")
#         else:
#             st.success(f"🎯 Predicted Class: **{prediction}**")
#             st.info(f"🔢 Confidence: **{confidence_percent:.2f}%**")


#     except Exception as e:
#         st.error(f"❌ Error: {e}")




import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

# ======== Model Loaders =========
@st.cache_resource
def load_model_and_encoder():
    with open("saved_models/svm_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("saved_models/label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return model, encoder

@st.cache_resource
def load_feature_extractor():
    return MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

# ======== Feature Extraction =========
def extract_features(img_data, cnn_model):
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = cnn_model.predict(img_array)
    return features.flatten(), img

# ======== Streamlit UI =========
st.set_page_config(page_title="🖼️ Image Classifier", layout="centered")
st.title("🧠 Image Classifier")
st.markdown("Upload one or more images to classify them using CNN + SVM.")

with st.sidebar:
    st.header("📌 Notes")
    st.markdown("""
    - Images are resized to **224×224**
    - Model uses MobileNetV2 for features
    - Works best for animals, objects, and landscapes
    """)

uploaded_files = st.file_uploader("📤 Upload up to 5 images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded_files:
    if len(uploaded_files) > 5:
        st.warning("⚠️ Limit upload to 5 images max.")
    else:
        model, encoder = load_model_and_encoder()
        cnn = load_feature_extractor()

        cols = st.columns(len(uploaded_files))  # Arrange side-by-side

        for i, uploaded in enumerate(uploaded_files):
            with cols[i]:
                st.markdown(f"##### 📷 Image {i + 1}")
                st.image(uploaded, use_container_width=True)
                
                try:
                    features, _ = extract_features(uploaded.read(), cnn)
                    probs = model.predict_proba([features])[0]
                    pred_index = np.argmax(probs)
                    prediction = encoder.inverse_transform([pred_index])[0]
                    confidence = probs[pred_index] * 100

                    if confidence < 40:
                        st.warning(f"🤔 Low confidence ({confidence:.2f}%)")
                        st.info(f"🧪 Predicted: **{prediction}**")
                        st.caption("⚠️ This prediction may not be accurate. Try another image or review class coverage.")

                    else:
                        st.success(f"🎯 {prediction}")
                        st.info(f"🔢 Confidence: {confidence:.2f}%")

                except Exception as e:
                    st.error(f"❌ Error: {e}")
