import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image

# -------------------------------------------------------
# PATH SETTINGS
# -------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PREDICT_CSV = os.path.join(BASE_DIR, "predict_data.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
MODEL_DIR = os.path.join(BASE_DIR, "model_outputs")
OUTPUT_FILE = os.path.join(BASE_DIR, "predicted_clusters.csv")

print("Predicting using base folder:", BASE_DIR)

# -------------------------------------------------------
# LOAD MODELS
# -------------------------------------------------------
imputer = joblib.load(os.path.join(MODEL_DIR, "imputer.joblib"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
pca = joblib.load(os.path.join(MODEL_DIR, "pca.joblib"))
kmeans_tab = joblib.load(os.path.join(MODEL_DIR, "kmeans_tabular.joblib"))
ae_kmeans = joblib.load(os.path.join(MODEL_DIR, "kmeans_autoencoder.joblib"))

# Load encoder model
encoder = load_model(os.path.join(MODEL_DIR, "encoder_tabular.h5"), compile=False)

print("✓ All models loaded successfully.")

# -------------------------------------------------------
# LOAD PREDICTION DATA
# -------------------------------------------------------
df = pd.read_csv(PREDICT_CSV)
print("Loaded prediction dataset:", df.shape)

NUM_COLS = [
    "house_age_years", "rooms", "monthly_income_INR",
    "distance_to_road_km", "population_density_per_km2",
    "glcm_entropy", "glcm_energy", "glcm_contrast",
    "glcm_homogeneity", "vulnerability_score"
]

present_cols = [c for c in NUM_COLS if c in df.columns]
X = df[present_cols]

# -------------------------------------------------------
# PREPROCESSING
# -------------------------------------------------------
X_imp = imputer.transform(X)
X_scaled = scaler.transform(X_imp)
X_pca = pca.transform(X_scaled)

# -------------------------------------------------------
# CLUSTER PREDICTIONS
# -------------------------------------------------------
df["predicted_cluster_tabular"] = kmeans_tab.predict(X_pca)

encoded_feats = encoder.predict(X_scaled)
df["predicted_cluster_autoencoder"] = ae_kmeans.predict(encoded_feats)

# -------------------------------------------------------
# OPTIONAL IMAGE CLUSTERING
# -------------------------------------------------------
if "image_path" in df.columns:
    rows_with_images = df[df["image_path"].notna() & (df["image_path"] != "")]
else:
    rows_with_images = []

combined_model_path = os.path.join(MODEL_DIR, "kmeans_combined.joblib")

if len(rows_with_images) > 0 and os.path.exists(combined_model_path):
    print("Extracting VGG16 image features...")
    vgg = VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))
    gap = tf.keras.layers.GlobalAveragePooling2D()

    feats = []
    idx_list = []

    for idx, row in rows_with_images.iterrows():
        img_path = os.path.join(BASE_DIR, row["image_path"])
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB").resize((128,128))
        arr = image.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)

        feat = vgg.predict(arr)
        feat = gap(feat).numpy().flatten()

        feats.append(feat)
        idx_list.append(idx)

    if len(feats) > 0:
        feats = np.array(feats)
        km_combined = joblib.load(combined_model_path)
        df.loc[idx_list, "predicted_cluster_combined"] = km_combined.predict(feats)

# -------------------------------------------------------
# SAVE FINAL PREDICTIONS
# -------------------------------------------------------
df.to_csv(OUTPUT_FILE, index=False)
print("\n✓ Prediction complete!")
print("Output saved at:", OUTPUT_FILE)
