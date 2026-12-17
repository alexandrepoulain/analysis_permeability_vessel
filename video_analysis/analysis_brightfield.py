""" This file contains the functions to analyse brightfield images

"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
import skimage as ski
from skimage.filters.rank import entropy
from skimage.morphology import disk
from skimage.morphology import erosion, dilation, opening, closing, white_tophatimport scipy as sp
from skimage.filters import gaussian
from skimage.segmentation import active_contour
from scipy.interpolate import splrep, BSpline,splev, splprep
from analysis_vessel import plot_image
import csv

def open_brightfield_im(path_image):
    """open the brightfield image
    Args:
        path to the image
    return:
        Matrix of 
    
    """
    
    return ski.io.imread(path_image,as_gray=True)
    
def contours_binary(image, minlength_contour = 500):
    """Find the contours of the image
    return the contours that have a length > minlength_contour
    Args:
        - image
        - minlength_contour (int): min length for the contours to delete the small artefacts
    return
        - list of contours
    """

    contours = ski.measure.find_contours(image, 0.5)
    # Display the image and plot all contours found
    
    
    newcontours = []
    
    for contour in contours:
        if len(contour) > minlength_contour:
            newcontours.append(contour)
            
        
     
    return newcontours
    
def show_contours_binary(image):

    contours = ski.measure.find_contours(image, 0.5)
    # Display the image and plot all contours found
    fig, ax = plt.subplots()
    ax.imshow(image, cmap=plt.cm.gray)
    
    newcontours = []
    
    for contour in contours:
        if len(contour) > 700:
            newcontours.append(contour)
            

    for contour in newcontours:
        ax.plot(contour[:, 1], contour[:, 0], linewidth=2)
        
     

    ax.axis('image')
    ax.set_xticks([])
    ax.set_yticks([])
    plt.legend()
    plt.show()
    


def smooth_contours(contours, smoothing_level, nb_points = 100):
    """Function to reconstruct the smooth contour of the vessel
    Args:
        contours (list of arrays) contains the top and bottom countours of the vessels (idx 0 being bottom contour)
    """
    idx = 0
    contour_smooth_top = np.zeros((nb_points,2))
    contour_smooth_bottom = np.zeros((nb_points,2))
    for contour in contours:
        x = contour[:, 1]
        y = contour[:, 0]
        
        # test if arrays need to be flipped
        if x[0] > x[1]:
            x = np.flip(x)
            y = np.flip(y)
        
        """
        xy = np.zeros((len(x),2))
        xy[:,0] = x[:]
        xy[:,1] = y[:]
        
        xysorted = xy[xy[:, 0].argsort()]
        print(xysorted)
        exit(0)
        x = xysorted[:,0]
        y = xysorted[:,1]
        """
        tck, u_ticks = splprep([x, y], s=1, per=False)
        #spl = splrep(x, y, s=smoothing_level)
        xnew = np.linspace(min(x),max(x), nb_points)
        
        x2, y2 = splev(np.linspace(0, 1, 500), tck)
        
        plt.plot(x, y, 'r', linewidth=2)
        plt.plot(x2, y2, '-', label=f's={len(x)}')
        plt.show()
        #contour = savgol_filter(contour, nb_points, order_poly)
        
        if idx == 0: # save bottom contour 
            idx = 1
            contour_smooth_bottom[:,0] = xnew[:]
            contour_smooth_bottom[:,1] = y2[:]
        else: # save top contour
            contour_smooth_top[:,0] = xnew[:]
            contour_smooth_top[:,1] = y2[:]
    
    return contour_smooth_top, contour_smooth_bottom

def select_contours_vessel(contours,image):
    """This function allows the user to select the contours that correspond to the boundaries of the blood vessel. 
    Args: 
        The automatically detected boundaries
    Return: 
        The bottom and top boundaries of the vessel
        
    """
    idx = 0
    fig, ax = plt.subplots()
    ax.imshow(image, cmap=plt.cm.gray)
    for contour in contours:
        ax.plot(contour[:, 1], contour[:, 0], linewidth=2, label = idx)
        idx += 1
        

    ax.set_xticks([])
    ax.set_yticks([])
    plt.legend()
    print("Please memorize the label of top and bottom boundaries")
    plt.show()
    
    bot_val = int(input("What was the index of the bottom boundary of the vessel?"))
    top_val = int(input("What was the index of the top boundary of the vessel?"))
    return [contours[bot_val],contours[top_val]]
    
def create_top_bottom_boundaries(experiments_folder_path,exp_name, result_folder, cut_left, cut_right, sig = 5, disk_size = 15, thrshold = 0.5, label_channel = None):
    """Function to construct the contours of the vessel
    Args: 
        experiments_folder_path (str): path to the data folder
        exp_name (str): name of the experiment
        result_folder (str): path to the results folder
        sig (int): for the smoothing of the image
        disk_size (int): size of the disk used to close the holes of the images
        thrshold (int): threshold to binarize the image
    Return:
        no return but saves the contours in a csv file
    """

    print(thrshold)

    path_image = experiments_folder_path+exp_name+".tif"
    
    # open the image
    image = open_brightfield_im(path_image)
    

    # Use the mask of the channel to crop the image
    contours = ski.measure.find_contours(label_channel)
    y_contours = []
    for contour in contours:
        for i in range(contour.shape[0]):
            y_contours.append(contour[i,0])
    min_y = int(min(y_contours))
    max_y = int(max(y_contours)) 
    
    image = image[min_y:max_y,:]
    image = image[:,cut_left:-1-cut_right]    
    
    
    # smooth the image with Gaussian filter
    image_smth = ski.filters.gaussian(image, sigma=sig)
    # create a footprint for image closing
    footprint = disk(disk_size)
    # close holes in the images (as the vessel is composed of separated endothelial cells)
    closed = closing(image_smth, footprint)
    # show image to check
    plt.imshow(closed)
    plt.show()
    # define threshold to binarize the image 
    thresh = thrshold
    binary = closed > thresh
    
    # find the contours
    contours = contours_binary(binary)
    # select the contours of interest
    contours = select_contours_vessel(contours,image)
    # check to verify the contours
    fig, ax = plt.subplots()
    ax.imshow(image, cmap=plt.cm.gray)
    for contour in contours:
        ax.plot(contour[:, 1], contour[:, 0], linewidth=2)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.show()
    
    return contours
