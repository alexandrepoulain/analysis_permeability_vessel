# =============================================================================
# Imports
# =============================================================================

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from keras.callbacks import EarlyStopping
from keras.callbacks import ReduceLROnPlateau
from keras.layers import BatchNormalization

# =============================================================================
# Loading the EfficientNets embeddings
# =============================================================================
EMBEDDINGS_FILE_MV2 = r"" # replace to the embeddings_EfficientNetsV2.npy file
EMBEDDINGS_FILE_MV = r"" # replace to the embeddingsMV1_EfficientNetsV2.npy file
WEIGHTS_ENCODER= r"" # replace to path to the encoder weight file
use_trained_network = False

embeddings_MV = np.load(EMBEDDINGS_FILE_MV)
embeddings_MV2 = np.load(EMBEDDINGS_FILE_MV2)
embeddings = np.concatenate([embeddings_MV, embeddings_MV2])
print("Embeddings shape:", embeddings.shape)

# =============================================================================
# Creating a training and validation datasets
# =============================================================================

input_dim = embeddings.shape[1]
VAL_RATIO = 0.10
SEED = 42

np.random.seed(SEED)

n_samples = embeddings.shape[0]
indices = np.random.permutation(n_samples)

val_size = int(n_samples * VAL_RATIO)

val_idx = indices[:val_size]
train_idx = indices[val_size:]

X_val = embeddings[val_idx]
X_train = embeddings[train_idx]

print("Train :", X_train.shape)
print("Val   :", X_val.shape)

# =============================================================================
# Autoencoder hyperparameters
# =============================================================================

LATENT_DIM = 8    # dimension of the latent space
BATCH_SIZE = 64
EPOCHS = 30

# =============================================================================
# Defining the encoder/decoder
# Note : These can be modified with any type of neural networks depending on the problem at stake
# =============================================================================

def build_encoder(input_dim, latent_dim):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(512, activation="gelu")(inputs)
    x = BatchNormalization()(x)

    #x = layers.Dense(512, activation="gelu")(x)
    #x = BatchNormalization()(x)

    x = layers.Dense(256, activation="gelu")(x)
    x = BatchNormalization()(x)
    x = layers.Dense(128, activation="gelu")(x)
    #x = BatchNormalization()(x)
    latent = layers.Dense(latent_dim, name="latent_vector")(x)

    encoder = Model(inputs, latent, name="encoder")
    return encoder

def build_decoder(latent_dim, output_dim):
    latent_inputs = layers.Input(shape=(latent_dim,))
    x = layers.Dense(128, activation="gelu")(latent_inputs)
    x = BatchNormalization()(x)
    x = layers.Dense(256, activation="gelu")(x)
    x = BatchNormalization()(x)

    x = layers.Dense(512, activation="gelu")(x)
    x = BatchNormalization()(x)

    #x = layers.Dense(512, activation="gelu")(x)
    #x = BatchNormalization()(x)
    outputs = layers.Dense(output_dim, activation="linear")(x)

    decoder = Model(latent_inputs, outputs, name="decoder")
    return decoder

# =============================================================================
# Compiling the networks
# =============================================================================

encoder = build_encoder(input_dim, LATENT_DIM)
decoder = build_decoder(LATENT_DIM, input_dim)

inputs = layers.Input(shape=(input_dim,))
latent = encoder(inputs)
reconstructions = decoder(latent)

autoencoder = Model(inputs, reconstructions, name="autoencoder")

autoencoder.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse"
)

autoencoder.summary()

# =============================================================================
# Training the networks
# =============================================================================

if not use_trained_network:

    print("Training Autoencoder")
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                  patience=3, min_lr=1e-10)
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=5, verbose=1, mode='auto')

    history = autoencoder.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        shuffle=True,
        callbacks=[early_stopping,reduce_lr]
    )

    encoder.save_weights(r"encoder_AE_ofit_deep.weights.h5")

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv("training_history.csv", index=False)

else:
    encoder.load_weights(WEIGHTS_ENCODER)
    print("Encoder weights loaded")

# =============================================================================
# Saving the final embeddings
# =============================================================================

latent_vectors_MV = encoder.predict(embeddings_MV)
latent_vectors_MV2 = encoder.predict(embeddings_MV2)
np.save(r"embeddings_AE_MV1_ofit_deep.npy", latent_vectors_MV)
np.save(r"embeddings_AE_MV2_ofit_deep.npy", latent_vectors_MV2)
