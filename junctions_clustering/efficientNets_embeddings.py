# =============================================================================
# Imports
# =============================================================================
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.applications.efficientnet_v2 import (
    EfficientNetV2M,
    preprocess_input
)
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.models import Model
from sklearn.preprocessing import StandardScaler

#import hdbscan
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import seaborn as sns

import umap

import shutil
from collections import defaultdict
import collections

# =============================================================================
# Parameters and paths to images
# =============================================================================

IMG_SIZE = (256, 256)
BATCH_SIZE = 32
DATA_DIR = r"" # replace to the patch folder
EMBEDDINGS_FILE = r"" # replace to the PATH to the embeddings file
OUTPUT_DIR = r""
SEED = 42
print("GPUs :", tf.config.list_physical_devices('GPU'))

# =============================================================================
# Loading datasets
# =============================================================================

dataset = image_dataset_from_directory(
    DATA_DIR,
    labels=None,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

dataset = dataset.map(
    lambda x: preprocess_input(x),
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.prefetch(tf.data.AUTOTUNE)

# =============================================================================
# Computing the embeddings
# =============================================================================

if os.path.exists(EMBEDDINGS_FILE):

    print("Loading existing embeddings...")
    embeddings = np.load(EMBEDDINGS_FILE)

else:

    base_model = EfficientNetV2M(
        weights="imagenet",
        include_top=False,
        input_shape=(256, 256, 3)
    )

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    embedding_model = Model(inputs=base_model.input, outputs=x)
    embedding_model.trainable = False

    print("Computing the embeddings...")
    embeddings = embedding_model.predict(dataset, verbose=1)
    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"Embeddings saved in {EMBEDDINGS_FILE}")

print("Embeddings shape :", embeddings.shape)
