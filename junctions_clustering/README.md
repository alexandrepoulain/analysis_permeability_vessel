# Unsupervised clustering of cell membrane patches from fluorescence images

This repository contains an image-analysis pipeline that extracts patches centred on cell membranes from two-channel fluorescence images, encodes them with a pretrained CNN, compresses the encodings with an autoencoder, and groups them into clusters without labels. The pipeline then computes the proportion of each cluster per experimental condition.

```mermaid
flowchart LR
    A["Raw images<br/>Cy5 (membranes + nuclei)<br/>DAPI (nuclei)"] --> B["1 · extract_patches.py<br/>256×256 membrane patches"]
    B --> C["2 · efficientNets_embeddings.py<br/>EfficientNetV2-M embeddings"]
    C --> D["3 · training_AE.py<br/>Autoencoder → 8-D latent vectors"]
    D --> E["4 · clustering_and_ratios.py<br/>UMAP + HDBSCAN<br/>cluster proportions"]
```

## Repository contents

| File | Role |
|---|---|
| `extract_patches.py` | Segments membranes, skeletonizes them, and saves patches centred on membrane fragments |
| `efficientNets_embeddings.py` | Computes one feature vector per patch with EfficientNetV2-M pretrained on ImageNet |
| `training_AE.py` | Trains a dense autoencoder on the embeddings and saves the latent vectors |
| `clustering_and_ratios.py` | Clusters the latent vectors, sorts the patches by cluster, and computes cluster proportions per condition |
| `requirements.txt` | Python dependencies |

## Input data

Each field of view is described by two images with the same dimensions:

- `<n>_Cy5.tif`: red channel, membranes and nuclei
- `<n>_DAPI.tif`: blue channel, nuclei only

`<n>` is the image number, from 1 to 12 by default.

## Usage

The scripts are run one after the other. **The paths and parameters are set at the top of each script and must be adapted before running it.**

### 1. Patch extraction: `extract_patches.py`

Set the condition name (`name`), the input paths (`path_rouge`, `path_bleu`), the output folder (`output_dir`), and the range of image numbers (`range(1, 13)`), then run:

```bash
python extract_patches.py
```

For each image, the script performs the following steps:

1. converts both channels to greyscale, enhances contrast (CLAHE), and applies a Gaussian blur;
2. dilates the nuclei and subtracts them from the red channel to keep only the membranes;
3. binarizes the membranes, skeletonizes them in 256 × 256 blocks, and removes the skeleton junctions to split the network into individual fragments;
4. keeps each fragment's centroid that is far enough from the nuclei and from the centroids already selected, then saves the 256 × 256 patch around it, taken from the **raw** Cy5 image.

Output: `Patches/<name>/image_<name>_<n>_patch_XXXX.png`

| Parameter | Default value | Meaning |
|---|---|---|
| `clip_limit` | 0.03 | Contrast limit |
| `sigma` | 15 | Width of the Gaussian blur (pixels) |
| `disk(20)` | 20 | Radius of the nuclei dilation (pixels) |
| membrane threshold | 0.35 | Binarization threshold of the membrane image |
| nuclei threshold | 0.35 | Threshold used to compute the distance to nuclei |
| `min_size` | 110 | Minimum skeleton object size (pixels) |
| `patch_size` | 256 | Patch side length (pixels) |
| `min_distance` | 128 | Minimum distance between two patch centres (pixels) |
| `min_distance_to_noyaux` | 25 | Minimum distance between a patch centre and a nucleus (pixels) |

Run the script once per condition, so that each condition has its own subfolder in `Patches/`.

### 2. Embeddings: `efficientNets_embeddings.py`

Set `DATA_DIR` (the patch folder) and `EMBEDDINGS_FILE` (the `.npy` output file), then run:

```bash
python efficientNets_embeddings.py
```

Each patch goes through EfficientNetV2-M without its classification head. A global average pooling layer then turns it into a 1280-dimensional vector. If `EMBEDDINGS_FILE` already exists, it is loaded instead of being recomputed.

### 3. Autoencoder: `training_AE.py`

Set the paths of the embedding files to concatenate, and the paths where the weights and latent vectors are saved. Then run:

```bash
python training_AE.py
```

- **Architecture:** dense layers 512 → 256 → 128 → **8** (latent space) → 128 → 256 → 512, with GELU activation and batch normalization.
- **Training:** MSE loss, Adam optimizer (learning rate 1e-3), batch size 64, up to 30 epochs, 10 % of the data held out for validation (seed 42).
- **Callbacks:** early stopping (patience 5) and learning-rate reduction on plateau (factor 0.5, patience 3).
- **Outputs:** the encoder weights, the training history (`training_history.csv`), and one `.npy` file of latent vectors per dataset.

Set `use_trained_network = True` to reload existing encoder weights instead of training.

### 4. Clustering and proportions: `clustering_and_ratios.py`

Set `EMBEDDINGS_FILE` (the latent vectors from step 3), `DATA_DIR` (the patch folder), and `OUTPUT_DIR`, then run:

```bash
python clustering_and_ratios.py
```

1. **UMAP** reduces the latent vectors to 5 dimensions (cosine metric, `n_neighbors=15`, `min_dist=0`).
2. **HDBSCAN** groups them into clusters (`min_cluster_size=1000`, `min_samples=500`, `max_cluster_size=100000`, `leaf` selection). Patches that belong to no cluster get the label `-1` (noise).
3. A separate **3D UMAP** projection is computed for visualization only.
4. The patches are copied into `OUTPUT_DIR/cluster_<k>/` and `OUTPUT_DIR/noise/`.
5. The **proportion of each cluster** is computed for each condition. A patch's condition is the first-level subfolder of `DATA_DIR` that contains it.

Outputs in `OUTPUT_DIR`:

| File | Content |
|---|---|
| `umap_3d_clusters_MV<k>.csv` | 3D UMAP coordinates and cluster of every patch |
| `umap_3d_centroids_MV<k>.csv` | Centre and size of each cluster in the 3D UMAP space |
| `proportions_per_cluster.csv` | Patch count and proportion for each condition and cluster pair (long format) |
| `proportions_pivot.csv` | Proportions as a condition × cluster table |
| `cluster_<k>/`, `noise/` | Copies of the patches, sorted by cluster |

The script also displays a heatmap of the proportions.

## Important notes

- **File order.** `clustering_and_ratios.py` assumes that the patches listed in `DATA_DIR` are in the same order as the rows of the embedding file. That order is the order in which step 2 read the files (sorted alphabetically), followed by the concatenation order in step 3. If the folders, their contents, or the concatenation order change between steps, patches are assigned to the wrong conditions without any error. Check this correspondence before interpreting the proportions.
- **Reproducibility.** UMAP is seeded (`random_state=42`), but autoencoder training is not fully deterministic, so the latent vectors, and therefore the clusters, can vary slightly from one training run to the next.

## Citation

If you use this code, please cite:

> *to be published* <!-- to be completed -->
