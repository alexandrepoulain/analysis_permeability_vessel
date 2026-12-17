# =============================================================================
# Imports
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from skimage import color, filters, morphology
from skimage.io import imread, imsave
from skimage.filters import threshold_otsu
from skimage.morphology import label, remove_small_objects, dilation, disk
from skimage.segmentation import watershed, find_boundaries
from scipy.ndimage import distance_transform_edt,convolve, binary_dilation
from skimage.measure import regionprops
from skimage.util import crop
from skimage.exposure import equalize_adapthist
from skimage.util import view_as_blocks
import os
from tifffile import imread
import gc


name = "MV2_Pembro"

for nb_image in range(1, 13):

    # =============================================================================
    # Loading raw images
    # =============================================================================

    print("Evaluation for ", nb_image)
    #Output directory
    os.makedirs(fr"C:\Users\Patches\{name}", exist_ok=True)

    output_dir = fr"C:\Users\Patches\{name}"

    #Input directory
    if nb_image < 10:
        path_rouge = fr"C:\Users\{nb_image}_Cy5.tif"
        path_bleu = fr"C:\Users\{nb_image}_DAPI.tif"
    else:
        path_rouge = fr"C:\Users\{nb_image}_Cy5.tif"
        path_bleu =  fr"C:\Users\{nb_image}_DAPI.tif"


    nuclei_image = imread(path_bleu)          # Only nuclei
    combined_image = imread(path_rouge)  # Nuclei + membranes

    nette = imread(path_rouge)

    print("Images imported")

    # =============================================================================
    # Utilitary functions
    # =============================================================================

    def find_junctions(skeleton, neighbor_threshold=4):
        """
        Detect junctions in a binary skeleton
        """
        kernel = np.ones((5, 5), dtype=np.uint8)
        kernel[2, 2] = 0 

        neighbor_count = convolve(skeleton.astype(np.uint8), kernel, mode='constant')
        junctions = (skeleton == 1) & (neighbor_count >= neighbor_threshold)
        return junctions

    def remove_junctions(skeleton, threshold=4):
        junctions = find_junctions(skeleton, neighbor_threshold=threshold)
        clean_skeleton = skeleton.copy()
        clean_skeleton[junctions] = 0
        return clean_skeleton, junctions

    def skeletonize_by_patches(image, patch_size=(256, 256)):
        h, w = image.shape
        ph, pw = patch_size

        #Verify that we can divide the size by the patch length
        h_pad = (ph - h % ph) % ph
        w_pad = (pw - w % pw) % pw
        padded = np.pad(image, ((0, h_pad), (0, w_pad)), mode='constant')

        # Patching
        blocks = view_as_blocks(padded, block_shape=patch_size)
        skeleton = np.zeros_like(padded, dtype=bool)

        for i in range(blocks.shape[0]):
            for j in range(blocks.shape[1]):
                patch = blocks[i, j]
                patch_skeleton = morphology.skeletonize(patch)
                skeleton[i*ph:(i+1)*ph, j*pw:(j+1)*pw] = patch_skeleton

        return skeleton[:h, :w]


    # =============================================================================
    # Pre-treatment before skeletonizing
    # =============================================================================

    # Conversion in gray
    print("Grey leveling.")
    nuclei_image_gray = color.rgb2gray(nuclei_image)
    combined_image_gray = color.rgb2gray(combined_image)

    # Contrast augment
    print("Contrast augment.")
    combined_image = equalize_adapthist(combined_image_gray, clip_limit=0.03)
    nuclei_image = equalize_adapthist(nuclei_image_gray, clip_limit=0.03)

    # Applying a gaussian blur
    print("Applying gaussian blur.")
    nuclei_image = filters.gaussian(nuclei_image, sigma=15)
    combined_image = filters.gaussian(combined_image, sigma=15)

    # Augmenting nuclei size
    selem = disk(20)
    nuclei_dilated = dilation(nuclei_image, selem)

    # Substracting nuclei from the full image
    img_membranes = combined_image - nuclei_dilated
    img_membranes[img_membranes < 0] = 0

    print("Nuclei substracted.")

    # Binarisation
    print("Binarisation.")
    binary = img_membranes > 0.35

    distance = distance_transform_edt(~(nuclei_image > 0.35))/255
    distance_int  = distance * 255

    image_mixed = binary.astype(float)

    image_mixed = image_mixed - nuclei_dilated
    image_mixed[image_mixed < 0] = 0

    # =============================================================================
    # Skeletonization
    # =============================================================================

    print("Skeletonization")

    skeleton = skeletonize_by_patches(image_mixed)

    cleaned_skeleton = remove_small_objects(skeleton.astype(bool), min_size=110) # We delete the smallest objects

    junctions = find_junctions(cleaned_skeleton, neighbor_threshold=4)
    junctions_dilated = binary_dilation(junctions, structure=np.ones((3,3)))

    clean_skeleton = skeleton.copy()
    clean_skeleton[junctions_dilated] = 0

    labeled_skeleton = label(clean_skeleton)

    print("Number of connected components : " + str(len(regionprops(labeled_skeleton))))


    # =============================================================================
    # Saving the patches
    # =============================================================================

    patch_size = 256
    half_size = patch_size // 2

    count = 0
    patches = []
    centroids = []
    min_distance = 0.5 * patch_size
    min_distance_to_noyaux = 25

    for region in regionprops(labeled_skeleton):

        # Centroid of the patch
        y, x = np.round(region.centroid).astype(int)


        if distance_int[y, x] < min_distance_to_noyaux:
            continue  # if it gets to close to a nuclei, we do not take it

        # If it gets too close to another patch, we do not take it
        too_close = False

        for cy, cx in centroids:
            distance = np.sqrt((cy - y)**2 + (cx - x)**2)
            if distance < min_distance:
                too_close = True
                break

        if too_close:
            continue

        centroids.append((y, x))

        # Coordinates of the patch
        minr = max(y - half_size, 0)
        maxr = min(y + half_size, combined_image.shape[0])
        minc = max(x - half_size, 0)
        maxc = min(x + half_size, combined_image.shape[1])

        # If too close from the border, we do not take it
        if (maxr - minr < patch_size) or (maxc - minc < patch_size):
            continue

        # Extracting the patch from the ORIGINAL image
        patch = nette[minr:maxr, minc:maxc]
        patches.append(patch)

        # Saving the patch
        imsave(os.path.join(output_dir, f"image_{name}_{nb_image}_patch_{count:04d}.png"), patch)
        count += 1

    # def plot_centroids(image, centroids, couleur='blue', taille=20):
    #
    #     plt.figure(figsize=(10, 10))
    #     plt.imshow(image)
    #
    #     ys, xs = zip(*centroids)  # Sépare les coordonnées
    #     plt.scatter(xs, ys, c=couleur, s=taille, marker='x', label='Centroides')
    #
    #     plt.title(f'{len(centroids)} centroïdes superposés')
    #     plt.axis('off')
    #     plt.legend()
    #     plt.show()

    #plot_centroids(nette, centroids)

    print("Done for ", nb_image)

    # Memory saving
    del nuclei_image, combined_image, nette, nuclei_image_gray, combined_image_gray, nuclei_dilated, img_membranes, binary, distance, distance_int, image_mixed
    gc.collect()