import numpy as np
import matplotlib.pyplot as plt
import cv2
import skimage as ski
import os
import pandas as pd
from natsort import natsorted
import time
import sys

np.set_printoptions(threshold=sys.maxsize)

def intensity(path_image):
    """
    Open an image

    Args:
        path_image (str): The path of your image

    Returns:
        np.array : The image you want (= this intensity of your image)
    """
    
    # Take the red color of the image 
    image = cv2.imread(path_image)[:,:,2]
    
    # we want that min = 0
    image = image - image.min()
    
    return image

def plot_image(path_image):
    """
    Plot the image you need

    Args:
        path_image (str): The path of your image
    """
    # Load the image
    image = intensity(path_image)
    
    # Display it
    plt.imshow(image)
    plt.title(path_image)
    plt.show()

def relabel(label):
    """
    Change the différents label in your array

    Args:
        label (np.array): Label of your vessel (not necessarily well labelled)

    Returns:
        np.array: Label of your vessel (well labelled)
    """
    
    # Change the label order
    unique = np.unique(label)
    for nb, lab in enumerate(unique):
        label[label == lab] = nb
    return label

def labelisation_red_levels(image, threshold, aberrant_area):
    """
    Create the label of the vessel based on the images with levels of red

    Args:
        image (np.array): Your image
        threshold (int): The intensity threshold you consider is background (> 40)
        aberrant_area (int): The area threshold you consider it is the vessels (> 100000)

    Returns:
        label (np.array): The label of you image
        properties (list): The different properties on your image (related to label)
    """
    
    # Create a binary image depending on light intensity
    binary_image = image[:,:,0] > threshold
    
    
    # Create a label for elements which are differents
    label = ski.measure.label(binary_image)
    
    # Compute the properties of features
    for prop in ski.measure.regionprops(label):
        if prop.area < aberrant_area:
            # We remove the anomalies 
            label[label == prop.label] = 0
    label = relabel(label)
    
    properties = ski.measure.regionprops(label)
    
    return label, properties
    

def labelisation(image, threshold, aberrant_area):
    """
    Create the label of your grayscale image

    Args:
        image (np.array): Your image
        threshold (int): The intensity threshold you consider is background (> 40)
        aberrant_area (int): The area threshold you consider it is the vessels (> 100000)

    Returns:
        label (np.array): The label of you image
        properties (list): The different properties on your image (related to label)
    """
    
    # Create a binary image depending on light intensity
    binary_image = image > threshold
    
    
    # Create a label for elements which are differents
    label = ski.measure.label(binary_image)
    
    # Compute the properties of features
    for prop in ski.measure.regionprops(label):
        if prop.area < aberrant_area:
            # We remove the anomalies 
            label[label == prop.label] = 0
    label = relabel(label)
    
    properties = ski.measure.regionprops(label)
    
    return label, properties
    
def plot_label(label):
    """
    Plot your label

    Args:
        label (np.array): your label
    """
    plt.imshow(label)
    plt.title('Label of your image')
    plt.show()
    
def contouring(image,threshold, aberrant_area):
    """
    Create and plot the contouring of the vessel in the initial picture

    Args:
        image (np.array): Your image
        threshold (int): The intensity threshold you considere the is not the background (> 40)
        aberrant_area (int): The area threshold you considere it can be the vessels (> 100000)
    """
    
    # Determine the label and properties of elements
    label, properties = labelisation(image, threshold, aberrant_area)
    
    # Compute and plot the contours
    for prop in properties:
        contours = ski.measure.find_contours(label == prop.label, 0.5)
        for contour in contours:
            plt.plot(contour[:, 1], contour[:, 0], 'r', linewidth=2)
            
    # Display it on the image
    plt.imshow(image, cmap='gray')
    plt.show()
    
    
def get_series_intensities(folder_images, cut_right, cut_left, cut_up):
    """
    Analyse your images and create a series of intensities

    Args:
        folder_images (str): The path of your images
        aberrant_area (int): above this value, the zone corresponds to the vessel 
        cut_right and cut_left (int): indicate the number of pixels you want to remove on both sides. 
        
    Returns:
        images (list): List of the intensity level for each picture
    """
    ### Opening images and create the list of intensities ###
    # Searching images
    list_files = os.listdir(folder_images)
    # Sorted by name
    list_files = natsorted(list_files)
    paths = []
    for file in list_files:
        opening = os.path.join(folder_images, file)
        if os.path.isfile(opening):
            try:
                # Trying to read the file
                ski.io.imread(opening)
                paths.append(opening)
            except Exception as e:
                # Ignore if the file can be open
                print(f"File {file} is not a valid image.")
        
    # List of images (= list of color intensity (matrix) of every frame)
    images = []
    for filename in paths:
        image =  ski.io.imread(filename)
        # if we need to cut on the right or the left of the image
        if cut_right != 0 or cut_left != 0 :
            # iterate on the images
            
            image = image[:,cut_left:-1-cut_right,:]    
            
        if cut_up != 0:
            image = image[:-cut_up,:,:]  
            
        images.append(image)

    return images
    
    
def define_vessel_mask(experiments_folder_path,exp_name,results_folder,intensities,label_channel,min_intensity_in_vessel,use_brightfield,label_channel_not_croped,cut_left, cut_right):
    """This function defines the mask for the blood vessel. 
    The boundary of the vessel can be computed by 2 different methods:
        1) from the brightfield image
        2) from the inetensity image using the first stable image
        
    Parameters:
    
    
    Output:
        - The mask of the blood vessel
    """
    # if we use the brightfield image
    if use_brightfield:
        from analysis_brightfield import create_top_bottom_boundaries
        user_ok = False
        sig = 2
        disk_size = 5
        thrshold = 0.52 # change this value to get the correct boundaries of the vessel
        while (not user_ok):
            
            countours_vessel = create_top_bottom_boundaries(experiments_folder_path, exp_name, results_folder, cut_left, cut_right, sig, disk_size, thrshold,label_channel_not_croped)
            
            fig, ax = plt.subplots()
            ax.imshow(intensities[0], cmap=plt.cm.gray)
            for contour in countours_vessel:
                ax.plot(contour[:, 1], contour[:, 0], linewidth=2)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.show()
            
            is_ok = int(input("Are the boundaries of the vessel correctly represented? (0=no, 1=yes)" ))
            if is_ok == 0:
                sig = float(input("Please enter the value you would like for the smoothing of the image"))
                disk_size = float(input("Please enter the value you would like for the disk used to close holes in the image"))
                thrshold = float(input("Please enter the value you would like to make find the correct contour (value must be between 0 and 1) "))

            else:
                user_ok = True
                
        plt.imshow(intensities[0])
        for contour in countours_vessel:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=2)
            print(contour.shape)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.title("Here is the figure of the first image cropped over the channel only")
        plt.show()
        
        # define mask for the vessel
        # First we interpolate the contours on the correct grid (find_contours changes slightly the grid)
        idx = 0
        for contour in countours_vessel:
            x = contour[:, 1]
            y = contour[:, 0]
            nb_points = len(x)
            
            # test if arrays need to be flipped
            if x[0] > x[1]:
                x = np.flip(x)
                y = np.flip(y)

            
            if idx == 0: # save bottom contour 
                idx = 1
                contour_smooth_bottom = np.zeros((nb_points,2))
                contour_smooth_bottom[:,0] = x[:]
                contour_smooth_bottom[:,1] = y[:]
            else: # save top contour
                contour_smooth_top = np.zeros((nb_points,2))
                contour_smooth_top[:,0] = x[:]
                contour_smooth_top[:,1] = y[:] 
        # test if the two ends of the contours reach the sides of the images

        if not any(np.ceil(contour_smooth_bottom[:,0])==label_channel.shape[1]-1):
            xx = contour_smooth_bottom[:,0]
            yy = contour_smooth_bottom[:,1]
            
            nb_points = len(xx)
            
            xx = np.append(xx, label_channel.shape[1]-1)
            yy = np.append(yy, yy[-1])
            
            contour_smooth_bottom = np.zeros((nb_points+1,2))
            contour_smooth_bottom[:,0] = xx[:]
            contour_smooth_bottom[:,1] = yy[:]
        if not any(np.floor(contour_smooth_bottom[:,0])==0):
            xx = contour_smooth_bottom[:,0]
            yy = contour_smooth_bottom[:,1]
            nb_points = len(xx)
            
            xx.insert(0,0.0)
            yy.insert(0,yy[0])
            
            contour_smooth_bottom = np.zeros((nb_points+1,2))
            contour_smooth_bottom[:,0] = xx[:]
            contour_smooth_bottom[:,1] = yy[:] 
            
        if not any(np.ceil(contour_smooth_top[:,0])==label_channel.shape[1]-1):
            xx = contour_smooth_top[:,0]
            yy = contour_smooth_top[:,1]
            nb_points = len(xx)
            xx = np.append(xx, label_channel.shape[1]-1)
            yy = np.append(yy,yy[-1])
            contour_smooth_top = np.zeros((nb_points+1,2))
            contour_smooth_top[:,0] = xx[:]
            contour_smooth_top[:,1] = yy[:]
            
        if not any(np.floor(contour_smooth_top[:,0])==0):
            xx = contour_smooth_top[:,0]
            yy = contour_smooth_top[:,1]
            
            nb_points = len(xx)
            
            xx.insert(0,0.0)
            yy.insert(0,yy[0])
            
            contour_smooth_top = np.zeros((nb_points+1,2))
            contour_smooth_top[:,0] = xx[:]
            contour_smooth_top[:,1] = yy[:] 

        # now we find the zone between the two contours
        mask_vessel = np.zeros(label_channel.shape, dtype = int)
        for x_i in range(0,label_channel.shape[1]):

            if x_i <= label_channel.shape[1]:
                find_bottom = np.floor(contour_smooth_bottom[:,0])==x_i
                find_top = np.floor(contour_smooth_top[:,0])==x_i
            else:
                find_bottom = np.ceil(contour_smooth_bottom[:,0])==x_i
                find_top = np.ceil(contour_smooth_top[:,0])==x_i
            # test how much time x_i appears in contour_smooth_bottom
            
            
            number_of_cross_bottom = find_bottom.sum()
            number_of_cross_top = find_top.sum()

            for y_i in range(0,label_channel.shape[0]):
                # if standard case
                if number_of_cross_top == 1 and number_of_cross_bottom == 1:
                    if y_i >= contour_smooth_bottom[find_bottom, 1] and y_i <= contour_smooth_top[find_top, 1] :
                        mask_vessel[y_i,x_i] = 1
                else:
                    min_val_y = min(contour_smooth_bottom[find_bottom, 1])
                    max_val_y = max(contour_smooth_top[find_top, 1])
                    
                    if y_i >= min_val_y and y_i <= max_val_y :
                        mask_vessel[y_i,x_i] = 1
        
    else:
        user_ok = False
        # load brightfield 
        path_image = experiments_folder_path+exp_name+".tif"
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        # Use the mask of the channel to crop the image
        contours = ski.measure.find_contours(label_channel_not_croped)
        y_contours = []
        for contour in contours:
            for i in range(contour.shape[0]):
                y_contours.append(contour[i,0])
        min_y = int(min(y_contours))
        max_y = int(max(y_contours)) 
        
        image_brightfield = image_brightfield[min_y:max_y,:]
        image_brightfield = image_brightfield[:,cut_left:-1-cut_right]    
            
        while(not user_ok):
            
            
        
            image_debut = intensities[0]

            mask_vessel = image_debut[:,:,0] > min_intensity_in_vessel
            inverse_mask_vessel = image_debut[:,:,0] <= min_intensity_in_vessel
            
            label = ski.measure.label(mask_vessel)
            label_inverse = ski.measure.label(inverse_mask_vessel)
            
            for prop in ski.measure.regionprops(label):
                print(prop.area)
                if prop.area < 100000:
                    # We remove the anomalies 
                    label[label == prop.label] = 0
                else:
                    label[label == prop.label] = 1
                    
            for prop in ski.measure.regionprops(label_inverse):
                print(prop.area)
                if prop.area < 10000:
                    # We remove the anomalies 
                    label_inverse[label_inverse == prop.label] = 1
                else:
                    # We remove the anomalies 
                    label_inverse[label_inverse == prop.label] = 0
            mask_vessel = label | label_inverse 
            plt.imshow(mask_vessel)
            plt.show()
            countours_vessel = ski.measure.find_contours(mask_vessel, 0.5)
            fig, ax = plt.subplots()
            plt.imshow(image_brightfield)
            for contour in countours_vessel:
                ax.plot(contour[:, 1], contour[:, 0], linewidth=3)
                print(contour.shape)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.title("Here is the figure of boundary of the vessel, do you validate?")
            plt.show()
            
            print(len(countours_vessel))
        
            is_ok = int(input("Are the boundaries of the vessel correctly represented? (0=no, 1=yes)" ))
            if is_ok == 0:
                plt.imshow(image_debut)
                plt.show()
                min_intensity_in_vessel = float(input("Please enter the value of the intensity to define the interior of the vessel"))
            else:
                user_ok = True
        
        
    return mask_vessel


    
def analysis(folder_images,threshold, aberrant_area, begin_of_experience, cut_right = 0, cut_left=0):
    """
    Analyse your images and create the intensity level of your image and the label of the image you need (begin of the experience)

    Args:
        folder_images (str): The path of your images
        threshold (int): The intensity threshold you consider is background (> 40)
        aberrant_area (int): The area threshold you consider it is vessels (> 100000)
        begin_of_experience (int): The frame considere like the official beginning (after 10 seconds = 30 frames)
        cut_right and cut_left (int): indicate the number of pixels you want to remove on both sides. 
        
    Returns:
        images (list): List of the intensity level for each picture
        label (np.array): The label relative to your image
    """
    
    ### Opening images and create the list of intensities ###
    
    # Searching images
    list_files = os.listdir(folder_images)

    # Sorted by name
    list_files = natsorted(list_files)

    paths = []

    for file in list_files:
        opening = os.path.join(folder_images, file)
        if os.path.isfile(opening):
            try:
                # Trying to read the file
                ski.io.imread(opening)
                paths.append(opening)
            except Exception as e:
                # Ignore if the file can be open
                print(f"File {file} is not a valid image.")
        
    # List of images (= list of color intensity (matrix) of every frame)

    images = []

    for filename in paths:
        image =  ski.io.imread(filename)
        # if we need to cut on the right or the left of the image
        if cut_right != 0 or cut_left != 0 :
            # iterate on the images
            image = image[:,cut_left:-1-cut_right,:]
            
        images.append(image)
    
    ### Create a label ###
    
    label, properties = labelisation_red_levels(images[begin_of_experience],threshold,aberrant_area)

    return images, label



def cut_horizontal(image, last_image, extract=False):
    """
    Cut a blood vessel image horizontally

    Arg:
        image (np.array): The vessel image
        
    Returns:
        upper_image (np.array): Upper part of the blood vessel image
        lower_image (np.array): Lower part of the blood vessel image
        centroid (int): x coordinate of the cutout
    """
    
    # Determine properties of elements
    _, properties = labelisation(last_image,40,100000)
    
    # If we want to extract a video
    if extract:
        image_regions = np.copy(image)
        
        # Draw a white line which separate both sides.
        image_regions[int(properties[0].centroid[0]),:] = 255
        return image[:int(properties[0].centroid[0]),:], image[int(properties[0].centroid[0]):,:] , int(properties[0].centroid[0]) , image_regions
    else :
        return image[:int(properties[0].centroid[0]),:], image[int(properties[0].centroid[0]):,:] , int(properties[0].centroid[0])
    

def cut_vertical(image, nb_image, image_regions=np.empty(0)):
    """
    Cut a blood vessel image vertically

    Args:
        image (np.array): The vessel image
        nb_image (int): Number of frame we want to create with the cut (uniformly)
        
    Return:
        images (list): List of np.array which represent different cut of the image
    """
    images = []
    color = (255, 255, 255)
    thickness = 1
    for i in range (nb_image - 1):
        # add on a list the cut images 
        images.append(image[:,i*int(image.shape[1]/nb_image):(i + 1)*int(image.shape[1]/nb_image)])
        
        # Draw a line separating the different regions
        if not len(image_regions) == 0:
            image_regions[:,(i + 1)*int(image.shape[1]/nb_image)] = 255
            
            
            cv2.putText(image_regions, str(i), (int((2*i + 1)*image.shape[1]/nb_image/2), image_regions.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
            cv2.putText(image_regions, str(i), (int((2*i + 1)*image.shape[1]/nb_image/2), 15 ), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
    
    # Do that to the last image
    last_image = image[:,(nb_image - 1)* int(image.shape[1]/ nb_image):]
    images.append(last_image)
    
    # Write the regions number
    if not len(image_regions) == 0:
        cv2.putText(image_regions, str(nb_image - 1), (int(image_regions.shape[1] - last_image.shape[1]/2), image_regions.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
        cv2.putText(image_regions, str(nb_image - 1), (int(image_regions.shape[1] - last_image.shape[1]/2), 15 ), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
    if len(image_regions) == 0:
        return images
    else : 
        return images, image_regions


def define_canal_boundaries(images,image_fin, intensity_in_channel, experiments_folder_path, exp_name, already_crop = False):
    """
    Crop the images over the region within the channel

    Args:
        images (np.array): the list of the intensities.
        image_fin (np.array): The last image of the video.
        intensity_in_channel (int): The intensity on the last image that correspond to the channel. 
                                    This value should be above the value of the intensity of the background.
        already_crop (bool, optional): Indicate if the images are already croped
        
    Returns:
        images_transformed (list of matrices): the images centered over the region of the channel
        label_channel (matrix): labelling of the interior of the channel (1 in channel, 0 outside)
    """
    
    
    user_ok = False
    while(not user_ok): 
        # Locate the contours of the cahnnel on the last blood vessel image
        image_threshold = image_fin[:,:,0] > intensity_in_channel
        
        # lacate the contours of the channel
        if already_crop:

            x_axis = np.arange(0,np.shape(image_fin)[1])
            contours = []
            first_contour = np.zeros((len(x_axis),2))
            first_contour[:,0] = 0 # y value
            first_contour[:,1] = x_axis
            
            last_contour = np.zeros((len(x_axis),2))
            last_contour[:,0] = np.shape(image_fin)[0]-1 # y value
            last_contour[:,1] = x_axis
            
            contours.append(first_contour) 
            contours.append(last_contour) 
        else:
            label = ski.measure.label(image_threshold)
            
            properties = ski.measure.regionprops(label, intensity_image=image_fin)
            
            label_copy = label.copy()
            for prop in properties:
                # Check if the region is small
                if prop.area < 200:
                    label_copy[label_copy == prop.label] = 0 # If cell area is too small, remove it
                    
            
            
            
            
            image_threshold = label & label_copy
                
            contours = ski.measure.find_contours(image_threshold)
            

        # plot contours of the channel
        fig, (ax1,ax2) = plt.subplots(nrows = 1, ncols=2)
        ax1.imshow(image_fin[:,:,0], cmap=plt.cm.gray)
        for contour in contours:
            ax1.plot(contour[:, 1], contour[:, 0], linewidth=2)

        ax1.set_xticks([])
        ax1.set_yticks([])
        
        # load brightfield 
        path_image = experiments_folder_path+exp_name+".tif"
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        
        ax2.imshow(image_brightfield)
        for contour in contours:
            ax2.plot(contour[:, 1], contour[:, 0], linewidth=2)

        ax2.set_xticks([])
        ax2.set_yticks([])
        
        plt.title("Here are the detected boundaries of the canal")
        plt.show()
        
        user_input = int(input("Are you happy with the boundaries of the canal? (0=no, 1=yes) "))
        
        if user_input == 0:
            intensity_in_channel = int(input("Please enter the new value of minimum intensity in the channel ")) 
        else:
            user_ok = True
            # delete small contours
            newcontours = []
            for contour in contours:
                if len(contour) > image_threshold.shape[1]-100:
                    newcontours.append(contour)
    
    if len(newcontours) != 2:
        print("Problem:: the number of countours for top and bottom boundaries of the channel is not 2.")
        exit(0)
    # now we use max y value for bottom boundary and min y value for top boundary 
    # to define horizontal channel's boundaries
    y_contours = []
    for contour in newcontours:
        for i in range(contour.shape[0]):
            y_contours.append(contour[i,0])
    min_y = int(min(y_contours))
    max_y = int(max(y_contours)) 
    
    label_channel = np.zeros(image_threshold.shape)
    label_channel[min_y:max_y,:] = 1
    plt.imshow(label_channel)

    plt.show()
    
    # apply this on the images to collect the image series focussed on the channel
    images_transformed = []
    for image in images:
        images_transformed.append(image[min_y:max_y,:])
        
    return images_transformed, label_channel
    

def crop(image, label, image_fin, threshold=10, credible=15, already_crop = False):
    """
    Crop the image over the region of interest

    Args:
        image (np.array): The vessel image.
        label (np.array): The label of the image.
        image_fin (np.array): The last image of the video.
        threshold (int, optional): The intensity threshold you consider this is the blood vessel. Default : 150.
        credible (int, optional): The number of pixels on the line you consider the contour is credible. Default : 15.
        
    Returns:
        crop_image (np.array): The crop image of vessel.
        crop_label (np.array): The crop label of vessel.
    """
    
    # Locate the contours of the last blood vessel image
    image_threshold = image_fin[:,:,0] > threshold
    
    if already_crop:

        x_axis = np.arange(0,np.shape(image_fin)[1])
        contours = []
        first_contour = np.zeros((len(x_axis),2))
        first_contour[:,0] = 0 # y value
        first_contour[:,1] = x_axis
        
        last_contour = np.zeros((len(x_axis),2))
        last_contour[:,0] = np.shape(image_fin)[0]-1 # y value
        last_contour[:,1] = x_axis
        
        contours.append(first_contour) 
        contours.append(last_contour) 
    else:
        contours = ski.measure.find_contours(image_threshold)
        
    x_contours = []
    
    
    # Locate each contour point and add it to a list
    for contour in contours:
        
        for i in range(contour.shape[0]):
            x_contours.append(contour[i,0])
    
    
    # Compute the min and the max x-coordonate of contour
    min_x = int(min(x_contours))
    max_x = int(max(x_contours)) - 1
    
    # Consider credible if there is a certain number of pixels on the line (remove artefacts)
    while sum(image_threshold[min_x,:]) < credible:
        min_x += 1
        
    while sum(image_threshold[max_x,:]) < credible:
        max_x -= 1
    
    # Crop the images and labels
    crop_image = image[min_x:max_x+1,:]

    crop_label = label[min_x:max_x+1,:]

    return crop_image, crop_label

def save_crops(images):
    """
    Save crops images on computer

    Arg:
        images (list): List of np.array which represent the images of the video
    """
    
    for nb, frame in enumerate(images):
        crop_frame = crop(frame,images[0], images[-1])[0]
        frame_filename = os.path.join('Photos_croped',f"frame_{nb:04d}.tiff") # .tiff if you want to have tiff images
        cv2.imwrite(frame_filename, crop_frame)
    
def find_first_one(label, tolerance=1e-5):
    """
    Identify the first line where there is a 1
    
    Args:
        label (np.array): The label of a image
        tolerance (float, optional): tolerance if the type of label is float. Defaults to 1e-5.

    Returns:
        i (int): Number of the line
    """
    
    for i, row in enumerate(label):
        if np.any(np.abs(row - 1.0) < tolerance):
            return i
    return 1

def find_last_one(label, tolerance=1e-5):
    """
    Identifiate the last line xhere there is a 1
    
    Args:
        label (np.array): The label of a image
        tolerance (float, optional): tolerance if the type of label is float. Defaults to 1e-5.

    Returns:
        i (int): Number of the line
    """
    
    for i in range(len(label) - 1, -1, -1):
        if np.any(np.abs(label[i] - 1.0) < tolerance):
            return i
    return len(label) - 2
    
def global_analysis(experiments_folder_path,exp_name, folder_images, results_folder, begin_of_experience, min_intensity_in_vessel, intensity_front, intensity_background, max_area, nb_image_vertical, cut_horizon, extract_video, use_brightfield, already_cropped_to_roi = False, cut_right = 0, cut_left = 0, cut_up = 0, fps=3):
    """
    Automatic analyse and create a xlsx document(s) of the mean intensity above and below the blood vessel.

    Args:
        folder_images (str): The path of the image folder.
        results_folder (str): Path to save the results
        begin_of_experience (int): The frame representing the start of the experience.
        nb_image_vertical (int): The number of images we want with the vertical cutting.
        cut_horizon (bool): If we want or not a horizontal cutting.
        extract_video (bool): If we want the extraction of the annotate cut video.
        cut_right and cut_left (int): indicate the number of pixels you want to remove on both sides. 
        fps (int, optional): Number of fps you want to you video. Default : 3.
        
    Returns:
        I0_local (list): The initial intensity level in the blood vessel (locally).
        diam_local (list): The initial diameter of the blood vessel (locally).
    """
    
    ## new organisation
    # 1) Find top and bottom walls of the canal
    # 2) Use this information on all the images to zoom on the ROI
    # 3) load the contours of the vessel computed from the brightfield image
    # 4) Define the sections of the outer part of the blood vessel
    # 5) Compute the quantities of interest (mean intensity in sections, I0 and diam)
    
    # Determine the label of the first frame of experience
    intensities = get_series_intensities(folder_images, cut_right, cut_left, cut_up)
    # "intensities" contains a series of matrices with intensities for each image.
    # label here contains the label of the vessel on the first image (might be unnecessary to use).
        
    # Remove images before the experiment begins 
    intensities = intensities[begin_of_experience:]  # intensities contains the intensities for each image only inside the channel
    
    
    # define walls of the canal  
    intensities_croped, label_channel = define_canal_boundaries(intensities,intensities[-1], intensity_background,experiments_folder_path, exp_name, already_crop= already_cropped_to_roi)
    first_image = intensities_croped[0]
    label_channel_on_croped_image = np.ones(first_image[:,:,0].shape)
    # define walls of the vessels
    mask_vessel = define_vessel_mask(experiments_folder_path,exp_name,results_folder,intensities_croped,label_channel_on_croped_image,min_intensity_in_vessel,use_brightfield,label_channel,cut_left, cut_right)

    print("here 1")
    plt.imshow(mask_vessel)
    plt.show()
    
    # now we define the area in which we follow the evolution of fluorescence
    mask_ROI = mask_vessel.copy()
    
    first_one = find_first_one(mask_ROI) - 1 # - 9
    last_one = find_last_one(mask_ROI) + 1 # - 9
    for j in range (mask_ROI.shape[1]):
        one = np.where(mask_ROI[:,j] == 1)
        first_one_column = one[0][0] - first_one
        mask_ROI[first_one_column:one[0][0],j] = 1
        
        
        last_one_column = one[0][-1] + (mask_ROI.shape[0] - last_one)
        mask_ROI[one[0][-1]:last_one_column,j] = 1
    
    #mask_ROI = mask_ROI & (~mask_vessel)
    mask_ROI[:,:] = abs(1-(mask_vessel[:,:]))

    print("here 2")
    plt.imshow(mask_ROI)
    plt.show()
    
    if extract_video:
        # We create a frame with contours of the ROI : 1 if contour, else 0
        contours = ski.measure.find_contours(mask_ROI)
        contours_ROI = np.zeros(label_channel_on_croped_image.shape)
        for contour in contours:
            for i in range(len(contour[:,1])):
                contours_ROI[int(contour[i,0]),int(contour[i,1])] = 1
    print("ROI defined")
    
    
    ## Now we work 
    # Cut the first image and channel label vertically
    cut_channel_labels = cut_vertical(label_channel_on_croped_image,nb_image_vertical)
    cut_vessel_labels = cut_vertical(mask_vessel,nb_image_vertical)

    cut_images = cut_vertical(first_image[:,:,0], nb_image_vertical)
    
    # Have the intial mean intensity in blood vessel for each sub-image 
    I0_local = []
    for nb_image, label in enumerate(cut_vessel_labels):
        for prop in ski.measure.regionprops(label.astype(int),cut_images[nb_image].astype(int)):

            I0_local.append(prop.mean_intensity)

    
    # Have the initial image mean blood vessel diameter for each sub-image 
    diam_local = []
    for label in cut_vessel_labels:
        # Label is a matrice of 0 if this is not the blood vessel and 1 else so we compute the mean diameter with :
        diam_local.append(np.mean(np.sum(label, axis = 0))*500./131.)
        
    # save I0 and diam
    I0pd = pd.DataFrame(I0_local, columns=['average intensity'])
    dpd = pd.DataFrame(diam_local, columns=['diameter vessel']) 
    I0_filename = results_folder+'I0.csv'
    I0pd.to_csv(I0_filename, sep=';')
    diam_filename = results_folder+'diam.csv'
    dpd.to_csv(diam_filename, sep = ';')
        
    # define centroid in case horizontal cut
    label_mask_channel = ski.measure.label(label_channel_on_croped_image)
    properties_channel = ski.measure.regionprops(label_mask_channel)
    
    centroid_channel = int(properties_channel[0].centroid[0])

    # If we have a hozitontal cut
    if cut_horizon:
        data_upper = []
        data_lower = []
        new_video = []
        new_video_with_contours = []
        upper_region = True
        lower_region = True
        for frame_number, image in enumerate(intensities_croped):
            if extract_video:
                # Cut the images
                # horizontally
                
                upper_image = image[:centroid_channel,:]
                lower_image = image[centroid_channel:,:] 
                image_regions = np.copy(image)
                # Draw a white line which separate both sides.
                image_regions[centroid_channel,:] = 255 
                
                mask_channel_upper_zone = mask_ROI[:centroid_channel, :]
                mask_channel_lower_zone = mask_ROI[centroid_channel:, :]
                
                
                
                # vertically
                images_upper, image_regions = cut_vertical(upper_image, nb_image_vertical, image_regions)
                images_lower = cut_vertical(lower_image, nb_image_vertical)
                labels_upper = [cut_vertical(mask_channel_upper_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
                labels_lower = [cut_vertical(mask_channel_lower_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
                
                # Add the annotate image to the list
                new_video.append(image_regions)

                # plot ROI
                
                image_regions_contours = np.copy(image_regions)
                
                # Display the contours of the diffusion of the image
                image_regions_contours[contours_ROI != 0,1] = 255
                
                image_label, _ = labelisation(image[:,:,0],intensity_front,max_area)
                contours = ski.measure.find_contours(image_label)
                # Create a image with 0 if this is not the contour of the diffusion and 1 else
                contours_vessel = np.zeros(image_regions_contours.shape[0:2])
                for contour in contours:
                    for i in range(len(contour[:,1])):
                        contours_vessel[int(contour[i,0]),int(contour[i,1])] = 1
                
                # Display it on the image
                image_regions_contours[contours_vessel !=0,2] = 255
                
                # Add this annotate image to a list
                new_video_with_contours.append(image_regions_contours)
                            
            else :
                # Cut the images
                # horizontally
                
                upper_image = image[:centroid_channel,:]
                lower_image = image[centroid_channel:,:] 
                image_regions = np.copy(image)
                # Draw a white line which separate both sides.
                image_regions[centroid_channel,:] = 255 
                
                mask_channel_upper_zone = mask_ROI[:centroid_channel, :]
                mask_channel_lower_zone = mask_ROI[centroid_channel:, :]
                
                # vertically
                images_upper, image_regions = cut_vertical(upper_image, nb_image_vertical, image_regions)
                images_lower = cut_vertical(lower_image, nb_image_vertical)
                labels_upper = [cut_vertical(mask_channel_upper_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
                labels_lower = [cut_vertical(mask_channel_lower_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
            
            for nb_sousimage in range(nb_image_vertical):
                # Compute the properties of the image sub-regions 
                properties_up = ski.measure.regionprops(labels_upper[nb_sousimage], images_upper[nb_sousimage])

                # Split the properties on two tables : the upper wall and the lower wall

                if not properties_up:
                    upper_region = False
                else:
                    for prop in properties_up:
                        data_upper.append({
                            'sous_image': nb_sousimage,
                            'frame': frame_number,
                            'mean_intensity': prop.mean_intensity[0]
                        })

                properties_low = ski.measure.regionprops(labels_lower[nb_sousimage], images_lower[nb_sousimage])
                if not properties_low:
                    lower_region = False
                else:
                    for prop in properties_low:
                        data_lower.append({
                            'sous_image': nb_sousimage,
                            'frame': frame_number,
                            'mean_intensity': prop.mean_intensity[0]
                        })
                    
        # Organisation and extraction of the average intensity table for the lower and upper parts of the image 
        if upper_region:
            tab_upper = pd.DataFrame(data_upper)
            results_upper = tab_upper.pivot(index='sous_image', columns='frame', values='mean_intensity')
            filename_csv = results_folder+str("results_upper.csv")
            results_upper.to_csv(filename_csv, sep=';')
        else:
            print("There is no upper region. Probably this is because the upper boundary of the blood vessel touches the boundary of the channel in one point")
            
        if lower_region:
            tab_lower = pd.DataFrame(data_lower)
            results_lower = tab_lower.pivot(index='sous_image', columns='frame', values='mean_intensity')
            filename_csv = results_folder+str("results_lower.csv")
            results_lower.to_csv(filename_csv, sep=';')
        else:
            print("There is no bottom region. Probably this is because the upper boundary of the blood vessel touches the boundary of the channel in one point")
       
        if extract_video:
            # Extract the annotate video
            output_path = results_folder+str('delimited_regions.avi')
            
            # Number of frames per second
            fps = 3
            
            # Get the tuple of the images size 
            frame_size = (new_video[0].shape[1], new_video[0].shape[0])
            
            # initiate video playback
            init_video = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(output_path, init_video, fps, frame_size)
            
            # For each image, resize it and create the video
            for image in new_video:
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                if image.shape[1] != frame_size[0] or image.shape[0] != frame_size[1]:
                    resized_image = cv2.resize(image, frame_size)
                else:
                    resized_image = image
                video_writer.write(resized_image)
            
            # Close the video
            video_writer.release()
            
            # Extract the annotate video
            output_path = results_folder +str('delimited_regions_with_contours.avi')
            
            # Number of frames per second
            fps = 3
            
            # Get the tuple of the images size 
            frame_size = (new_video_with_contours[0].shape[1], new_video_with_contours[0].shape[0])
            
            # initiate video playback
            
            init_video = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(output_path, init_video, fps, frame_size)
            
            # For each image, resize it and create the video
            for image in new_video_with_contours:
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                if image.shape[1] != frame_size[0] or image.shape[0] != frame_size[1]:
                    resized_image = cv2.resize(image, frame_size)
                else:
                    resized_image = image
                video_writer.write(resized_image)
                
            # Close the video
            video_writer.release()

    
    # If we don't have a horizontal cut    
    else:
        data = []
        new_video = []
        new_video_with_contours = []
        labels = [cut_vertical(zone_interet, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
        for frame_number, image in enumerate(crop_images):
            if extract_video:
                # Cut the images vertically
                images, image_regions = cut_vertical(image, nb_image_vertical,image)
                
                # Add the annotate image to the list
                new_video.append(image_regions)
                
                # plot ROI
                image_regions_contours = np.copy(image_regions)
                
                # Display the contours of the diffusion of the image
                image_regions_contours[contours_ROI !=0,1] = 255
                
                image_label, _ = labelisation(image[:,:,0],100,100000)
                contours = ski.measure.find_contours(image_label)
                
                # Create a image with 0 if this is not the contour of the diffusion and 1 else
                contours_vessel = np.zeros(image_regions_contours.shape[0:2])
                for contour in contours:
                    for i in range(len(contour[:,1])):
                        contours_vessel[int(contour[i,0]),int(contour[i,1])] = 1
                        
                # Display it on the image
                image_regions_contours[contours_vessel !=0,2] = 255
                
                # Add this annotate image to a list
                new_video_with_contours.append(image_regions_contours)
                
                
            else :
                # Cut the images vertically
                images = cut_vertical(image, nb_image_vertical)
            
            for nb_sousimage in range(nb_image_vertical):
                # Compute the properties of the image sub-regions 
                properties = ski.measure.regionprops(labels[nb_sousimage], images[nb_sousimage])
                # Create the table of properties
                for prop in properties:
                    data.append({
                        'sous_image': nb_sousimage,
                        'frame': frame_number,
                        'mean_intensity': prop.mean_intensity[0]
                    })
                    
        # Organisation and extraction of the table of mean intensities
        tab = pd.DataFrame(data)
        result = tab.pivot(index='sous_image', columns='frame', values='mean_intensity')
        filename = results_folder + str('results.csv')
        result.to_csv(filename, sep=';')
        
        
        if extract_video:
            # Extract the annotate video
            output_path = results_folder + str('delimited_regions.avi')
            
            # Number of frames per second
            fps = 3
            
            # the frame size
            frame_size = (new_video[0].shape[1], new_video[0].shape[0])
            
            # initiate video playback
            init_video = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(output_path, init_video, fps, frame_size)
            
            # For each image, resize it and create the video
            for image in new_video:
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                if image.shape[1] != frame_size[0] or image.shape[0] != frame_size[1]:
                    resized_image = cv2.resize(image, frame_size)
                else:
                    resized_image = image
                video_writer.write(resized_image)
                
            # Close the video
            video_writer.release()
            
            # Extract the annotate video
            output_path = results_folder + str('delimited_regions_with_contours.avi')
            
            # Number of frames per second
            fps = 3
            
            # the frame size
            frame_size = (new_video_with_contours[0].shape[1], new_video_with_contours[0].shape[0])
            
            # initiate video playback
            init_video = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(output_path, init_video, fps, frame_size)
            
            # For each image, resize it and create the video
            for image in new_video_with_contours:
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                if image.shape[1] != frame_size[0] or image.shape[0] != frame_size[1]:
                    resized_image = cv2.resize(image, frame_size)
                else:
                    resized_image = image
                video_writer.write(resized_image)
                
            # Close the video
            video_writer.release()
    
    return I0_local, diam_local
 
