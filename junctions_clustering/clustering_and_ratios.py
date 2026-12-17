# =============================================================================
# Imports
# =============================================================================
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications import ConvNeXtTiny
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.models import Model
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D

#import hdbscan
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import seaborn as sns

import umap

import shutil
from collections import defaultdict
import collections
import hdbscan

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =============================================================================
# Parameters and paths to images
# =============================================================================

IMG_SIZE = (256, 256)
BATCH_SIZE = 32
DATA_DIR = r"" # replace here with PATH to the patches folder
EMBEDDINGS_FILE = r"" # replace here with path to embeddings_AE.npy
OUTPUT_DIR = r"" # replace here by PATH to test folder
MV = 1
SEED = 42


embeddings_AE = np.load(EMBEDDINGS_FILE)
print("Embedding shape = ", embeddings_AE.shape)

# =============================================================================
# UMAP + HDBSCAN Clustering
# =============================================================================

scaler = StandardScaler()
embeddings_scaled = embeddings_AE

# UMAP reduction for clustering
z_umap = umap.UMAP(
    n_neighbors=15,
    min_dist=0.0,
    n_components=5,
    metric="cosine",
    random_state=42
).fit_transform(embeddings_scaled)

minClusterSize = int(1e3)
maxClusterSize = int(1e5)

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=minClusterSize,
    min_samples=minClusterSize // 2,
    max_cluster_size=maxClusterSize,
    cluster_selection_method="leaf",
    metric="euclidean"
)

cluster_labels = clusterer.fit_predict(z_umap)

counter = collections.Counter(cluster_labels)
print(counter)

# =============================================================================
# Saving 3D UMAP coordinates for 3D plot
# =============================================================================

reducer_3d = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=3,
    metric="euclidean",
    random_state=42
)

emb_3d = reducer_3d.fit_transform(embeddings_scaled)

centers = []
for lbl in np.unique(cluster_labels):
    if lbl == -1:
        continue

    mask = cluster_labels == lbl
    pts = emb_3d[mask]

    centers.append({
        "cluster_id": int(lbl),
        "center_umap_1": pts[:, 0].mean(),
        "center_umap_2": pts[:, 1].mean(),
        "center_umap_3": pts[:, 2].mean(),
        "n_points": int(mask.sum())
    })

# Saving the centroids
df_centers = pd.DataFrame(centers)

# Saving coordinates locally
df_umap_3d = pd.DataFrame({
    "umap_1": emb_3d[:, 0],
    "umap_2": emb_3d[:, 1],
    "umap_3": emb_3d[:, 2],
    "cluster_id": cluster_labels,
})


df_umap_3d.to_csv(os.path.join(OUTPUT_DIR, f"umap_3d_clusters_MV{MV}.csv") , index=False)
df_centers.to_csv(os.path.join(OUTPUT_DIR, f"umap_3d_centroids_MV{MV}.csv"), index=False)

print(df_umap_3d.head())

# =============================================================================
# 2D UMAP for plotting
# =============================================================================
# reducer = umap.UMAP(
#     n_neighbors=15,
#     min_dist=0.1,
#     metric="euclidean",
#     random_state=SEED
# )
#
# emb_2d = reducer.fit_transform(embeddings_scaled)
#
# embeddings_umap_2d = emb_2d
# labels = cluster_labels
#
#
# plt.figure(figsize=(12, 10))
#
# # Scattering points
# scatter = plt.scatter(
#     embeddings_umap_2d[:, 0],
#     embeddings_umap_2d[:, 1],
#     c=labels,
#     cmap="tab20",
#     s=5,
#     alpha=0.7
# )
#
# # Centers or clusters
# def compute_cluster_centers(emb_2d, labels):
#     centers = {}
#     for lbl in np.unique(labels):
#         if lbl == -1:
#             continue
#         points = emb_2d[labels == lbl]
#         centers[lbl] = points.mean(axis=0)
#     return centers
# centers = compute_cluster_centers(embeddings_umap_2d, labels)
#
# # Naming the clusters
# for lbl, (x, y) in centers.items():
#     plt.text(
#         x, y,
#         f"{lbl}",
#         fontsize=12,
#         weight="bold",
#         ha="center",
#         va="center",
#         bbox=dict(facecolor="white", alpha=0.3, edgecolor="black")
#     )
#
# plt.title("UMAP embeddings – clusters HDBSCAN")
# plt.xlabel("UMAP-1")
# plt.ylabel("UMAP-2")
#
# plt.show()

# =============================================================================
# Saving the clusters
# =============================================================================

def list_images_with_source(root_dir, extensions=(".jpg", ".png", ".jpeg")):
    image_paths = []
    source_dirs = []

    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(extensions):
                full_path = os.path.join(root, f)
                image_paths.append(full_path)

                source = os.path.relpath(root, root_dir).split(os.sep)[0]
                source_dirs.append(source)

    return image_paths, source_dirs

image_paths, source_dirs = list_images_with_source(DATA_DIR)

print("Number of images :", len(image_paths))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Directories
unique_labels = set(cluster_labels)

for lbl in unique_labels:
    if lbl == -1:
        os.makedirs(os.path.join(OUTPUT_DIR, "noise"), exist_ok=True)
    else:
        os.makedirs(os.path.join(OUTPUT_DIR, f"cluster_{lbl}"), exist_ok=True)

# Copying the images
for img_path, lbl in zip(image_paths, cluster_labels):
    if lbl == -1:
        dest_dir = os.path.join(OUTPUT_DIR, "noise")
    else:
        dest_dir = os.path.join(OUTPUT_DIR, f"cluster_{lbl}")

    shutil.copy(img_path, dest_dir)

# =============================================================================
# Computing proportions for each image
# =============================================================================

df = pd.DataFrame({
    "image_path": image_paths,
    "source_dir": source_dirs,
    "cluster": cluster_labels
})

print(df.head())

counts = (
    df
    .groupby(["source_dir", "cluster"])
    .size()
    .reset_index(name="count")
)

print(counts)

proportions = (
    counts
    .assign(
        proportion=lambda x: x["count"] /
        x.groupby("source_dir")["count"].transform("sum")
    )
)

print(proportions)

pivot = proportions.pivot_table(
    index="source_dir",
    columns="cluster",
    values="proportion",
    fill_value=0
)

print(pivot)

CSV_PROP_PATH = os.path.join(OUTPUT_DIR, "proportions_per_cluster.csv")
proportions.to_csv(CSV_PROP_PATH, index=False)

print(f"Proportions CSV saved : {CSV_PROP_PATH}")

CSV_PIVOT_PATH = os.path.join(OUTPUT_DIR, "proportions_pivot.csv")
pivot.to_csv(CSV_PIVOT_PATH)

print(f"Pivot CSV saved : {CSV_PIVOT_PATH}")

# =============================================================================
# Plotting proportions
# =============================================================================

plt.figure(figsize=(14, 6))
sns.heatmap(
    pivot,
    annot=True,
    fmt=".2f",
    cmap="viridis"
)
plt.title("Proportions per cluster and per method")
plt.xlabel("Cluster")
plt.ylabel("Method")
plt.tight_layout()
plt.show()


