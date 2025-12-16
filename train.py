import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import load_model

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image

# ----------------------------------------------------
# PATHS
# ----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "mixed_rural_housing_10000.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "model_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("TRAINING IN:", BASE_DIR)

# ----------------------------------------------------
# LOAD DATA
# ----------------------------------------------------
df = pd.read_csv(CSV_PATH)
print("Dataset:", df.shape)

NUM_COLS = [
    "house_age_years", "rooms", "monthly_income_INR",
    "distance_to_road_km", "population_density_per_km2",
    "glcm_entropy", "glcm_energy", "glcm_contrast",
    "glcm_homogeneity", "vulnerability_score"
]

NUM_COLS = [c for c in NUM_COLS if c in df.columns]
X = df[NUM_COLS]

# ----------------------------------------------------
# IMPUTE + SCALE
# ----------------------------------------------------
imputer = SimpleImputer(strategy="median")
X_imp = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

joblib.dump(imputer, os.path.join(OUTPUT_DIR, "imputer.joblib"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
print("Saved imputer + scaler")

# ----------------------------------------------------
# PCA
# ----------------------------------------------------
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

joblib.dump(pca, os.path.join(OUTPUT_DIR, "pca.joblib"))
print("Saved PCA")

# ----------------------------------------------------
# TABULAR K-MEANS
# ----------------------------------------------------
best_k = None
best_score = -1

for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10)
    labels = km.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"K={k} score={score:.4f}")

    if score > best_score:
        best_k = k
        best_score = score
        best_model = km

joblib.dump(best_model, os.path.join(OUTPUT_DIR, "kmeans_tabular.joblib"))
print("Saved kmeans_tabular.joblib")

df["cluster_tabular"] = best_model.predict(X_pca)
df.to_csv(os.path.join(OUTPUT_DIR, "cluster_output.csv"), index=False)

# ----------------------------------------------------
# AUTOENCODER TRAINING
# ----------------------------------------------------
input_dim = X_scaled.shape[1]
encoding_dim = 8

inp = Input(shape=(input_dim,))
e = Dense(32, activation='relu')(inp)
e = Dense(encoding_dim, activation='relu')(e)
encoded = Dense(encoding_dim, activation='relu')(e)

d = Dense(32, activation='relu')(encoded)
out = Dense(input_dim, activation='linear')(d)

autoencoder = Model(inp, out)
encoder = Model(inp, encoded)

autoencoder.compile(optimizer="adam", loss="mse")
autoencoder.fit(X_scaled, X_scaled, epochs=20, batch_size=64, verbose=1)

encoder.save(os.path.join(OUTPUT_DIR, "encoder_tabular.h5"))
print("Saved encoder_tabular.h5")

# ----------------------------------------------------
# AUTOENCODER KMEANS (FIXED)
# ----------------------------------------------------
encoded_features = encoder.predict(X_scaled)

kmeans_auto = KMeans(n_clusters=best_k, n_init=10, random_state=42)
kmeans_auto.fit(encoded_features)

joblib.dump(kmeans_auto, os.path.join(OUTPUT_DIR, "kmeans_autoencoder.joblib"))
print("Saved kmeans_autoencoder.joblib")

df["cluster_autoencoder"] = kmeans_auto.labels_
df.to_csv(os.path.join(OUTPUT_DIR, "cluster_output_autoencoder.csv"), index=False)

# ----------------------------------------------------
# IMAGE FEATURE CLUSTERING
# ----------------------------------------------------
rows_with_images = df[df["image_path"].notna() & (df["image_path"] != "")]

if len(rows_with_images) > 0:
    try:
        vgg = VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))
        gap = tf.keras.layers.GlobalAveragePooling2D()
        use_vgg = True
    except:
        use_vgg = False

    if use_vgg:
        feats = []
        img_idx = []

        for idx, row in rows_with_images.iterrows():
            img_path = os.path.join(BASE_DIR, row["image_path"])
            if not os.path.exists(img_path): continue

            try:
                img = Image.open(img_path).convert("RGB").resize((128,128))
                arr = image.img_to_array(img)
                arr = np.expand_dims(arr, axis=0)
                arr = preprocess_input(arr)

                out = vgg.predict(arr)
                feat = gap(out).numpy().flatten()

                feats.append(feat)
                img_idx.append(idx)

            except:
                continue

        if len(feats) > 0:
            feats = np.array(feats)
            km_img = KMeans(n_clusters=best_k, n_init=10).fit(feats)

            joblib.dump(km_img, os.path.join(OUTPUT_DIR, "kmeans_combined.joblib"))
            print("Saved kmeans_combined.joblib")

            df.loc[img_idx, "cluster_images"] = km_img.labels_

df.to_csv(os.path.join(OUTPUT_DIR, "full_training_output.csv"), index=False)
print("TRAINING COMPLETE ✔")
