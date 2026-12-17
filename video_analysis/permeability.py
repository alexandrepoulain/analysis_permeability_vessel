import numpy as np
import matplotlib.pyplot as plt
import cv2
import skimage as ski
import os
import pandas as pd
from natsort import natsorted
from analysis_vessel import find_first_one, find_last_one, cut_vertical, labelisation
from tqdm import tqdm

class Permeability(): 
    """This class defines the permeability experiment. 
    The attributes are: 
    - images(list of np.ndarray): the sequence of images
    - begin_exp(int): the starting frame for the analysis
    - the boundary of the canal
    - the boundary of the vessel
    

    """
    def __init__(self, experiments_folder_path, exp_name, results_folder, checks = True, save_checks = True):
        
        self.images = []
        self.begin_exp = 0
        self.experiments_folder_path = experiments_folder_path
        self.exp_name = exp_name
        self.images_croped = [] 
        self.label_channel = []
        self.bright_img = 0
        self.results_folder = results_folder
        self.mask_vessel = []
        self.plot_checks = checks
        self.save_plot_checks = save_checks
        self.cut_right = 0
        self.cut_left = 0
        self.cut_up = 0
        self.cut_down = 0
        self.position_bottom_channel = 0
        self.position_top_channel = 0
        self.size_image_origin = []
        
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

    def decomposition_video(self,path_video, path_folder_images):
        """
        Converts the video into images and extracts them into a folder (Photos) on tiff format

        Args:
            path_video (str): The path of the video
            path_folder_images (str): The path to the images folder
        """
        # Load the video
        video = cv2.VideoCapture(path_video)
        if not video.isOpened():
            print("ERROR : This video is not open")
            return

        extracted_count = 0
        while True:
            ret, frame = video.read()
            if not ret: # control problems
                break
            # Save frame
            frame_filename = os.path.join(path_folder_images,f"frame_{extracted_count:04d}.tiff") # .tiff if you want to have tiff images
            cv2.imwrite(frame_filename, frame)
            extracted_count += 1
        
        # Stop the reading
        video.release()
        print('Extraction finish.') 
        
        
    def get_series_intensities(self,folder_images, cut_right, cut_left, cut_up, cut_down, begin_exp):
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
                paths.append(opening)
                
        # List of images (= list of color intensity (matrix) of every frame)
        images = []
        initial = 1
        for filename in paths:
            image =  ski.io.imread(filename)[:,:,0]
            if initial:
                self.size_image_origin = np.shape(image)
                initial = 0
            # if we need to cut on the right or the left of the image
            if cut_right != 0 or cut_left != 0 :
                # iterate on the images
                
                if cut_right != 0 and cut_left != 0 :
                    image = image[:,cut_left:-cut_right].copy()   
                elif cut_right==0 :
                    image = image[:,cut_left:].copy()   
                else:
                    image = image[:,:-cut_right].copy()   
                
                
            if cut_up != 0:
                image = image[cut_down:-cut_up,:].copy()  
                
            images.append(image)

        self.images = images[begin_exp:]
        self.begin_exp = begin_exp

        self.cut_right = cut_right
        self.cut_left = cut_left
        self.cut_up = cut_up
        self.cut_down = cut_down
        
        
    def define_canal_boundaries(self, intensity_in_channel, already_crop = False):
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
        
        # Locate the contours of the cahnnel on the last blood vessel image
        image_fin = self.images[-1]
        image_threshold = image_fin[:,:] > intensity_in_channel
        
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
            # load brightfield 
            path_image = self.experiments_folder_path+ self.exp_name+".tif"
            from analysis_brightfield import open_brightfield_im
            # open the image
            image_brightfield = open_brightfield_im(path_image)
            self.bright_img = image_brightfield.copy()

            
            if self.plot_checks:
                # plot contours of the channel
                print("Check if the value of the parameter above allows to catch correctly the boundary of the canal")
                
                plt.imshow(image_brightfield)
                for contour in contours:
                    
                    contour_real = np.copy(contour)
                    contour_real[:,1] = self.cut_left + contour_real[:,1]
                    contour[:,1] = self.cut_left + contour[:,1]
                    # if contour top
                    if np.mean(contour_real[:,0]) > self.size_image_origin[0]/2.:
                        contour_real[:,0] = np.max(contour_real[:,0])
                    else: # contour bottom
                        contour_real[:,0] = np.min(contour_real[:,0])
                    plt.plot(contour_real[:, 1], contour_real[:, 0], linewidth=2)
                    plt.plot(contour[:, 1], contour[:, 0], linewidth=2)
                plt.show()
                
            # save figures for latter analysis
            if self.save_plot_checks:
                plt.imshow(image_brightfield)
                for contour in contours:
                    contour_real = np.copy(contour)
                    # if contour top
                    if np.mean(contour_real[:,0]) > self.size_image_origin[0]/2.:
                        contour_real[:,0] = np.max(contour_real[:,0])
                    else: # contour bottom
                        contour_real[:,0] = np.min(contour_real[:,0])
                    plt.plot(contour_real[:, 1], contour_real[:, 0], linewidth=2)
                plt.savefig(self.results_folder + "contour_canal.png")

                
        # delete small contours
        newcontours = []
        for contour in contours:
            if len(contour) > image_threshold.shape[1]/2.:#-(self.cut_right + self.cut_left):
                newcontours.append(contour)
        
        if len(newcontours) != 2:
            raise ValueError("The number of countours for top and bottom boundaries of the channel is not 2.")
        # now we use max y value for bottom boundary and min y value for top boundary 
        # to define horizontal channel's boundaries
        y_contours = []
        for contour in newcontours:
            for i in range(contour.shape[0]):
                y_contours.append(contour[i,0])
        min_y = int(min(y_contours))
        max_y = int(max(y_contours)) 
        
        

        self.position_bottom_channel = min_y
        self.position_top_channel = max_y
        
        # apply this on the images to collect the image series focussed on the channel
        
        
        return max_y, min_y

    def crop_images_on_canal(self):

        image_threshold = self.images[-1]
        min_y = self.position_bottom_channel 
        max_y = self.position_top_channel

        label_channel = np.zeros(image_threshold.shape)
        label_channel[min_y:max_y,:] = 1
        
        images_transformed = []
        for image in self.images:
            images_transformed.append(image[min_y:max_y,:])
            
        self.images_croped  = images_transformed 
        self.label_channel = label_channel

    def show_and_save_brightfield(self):

        path_image = self.experiments_folder_path+ self.exp_name+".tif"
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        self.bright_img = image_brightfield.copy()
        
        plt.imshow(self.bright_img)

        plt.savefig(self.results_folder+"img_brightfield.png")
        plt.show()

    def show_and_save_brightfield_croped(self):

        path_image = self.experiments_folder_path+ self.exp_name+".tif"
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        self.bright_img = image_brightfield.copy()

        min_y = self.position_bottom_channel 
        max_y = self.position_top_channel
        
        image_brightfield = image_brightfield[min_y:max_y,:]
        
        plt.imshow(image_brightfield, cmap="gray")

        plt.savefig(self.results_folder+"img_brightfield_croped.png")
        plt.show()  

    def plot_canal_boundaries(self):
        """This function implements a visual check of the canal boundaries.
        It plots the boundaries of the canall on top of the brightfield image
        
        """
        path_image = self.experiments_folder_path+ self.exp_name+".tif"
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        self.bright_img = image_brightfield.copy()
        
        plt.imshow(self.bright_img)
        contour_bottom = [self.position_bottom_channel] * self.images[0].shape[1]
        contour_top = [self.position_top_channel] * self.images[0].shape[1]
        plt.plot(range(0,len(contour_bottom)),contour_bottom, linewidth=2)
        plt.plot(range(0,len(contour_bottom)),contour_top, linewidth=2)
        plt.show()
        
        
    def define_vessel_mask(self,min_intensity_in_vessel,cut_left, cut_right, results_folder):
        """This function defines the mask for the blood vessel. 
        The boundary of the vessel can be computed by 2 different methods:
            1) from the brightfield image
            2) from the inetensity image using the first stable image
            
        Parameters:
        
        
        Output:
            - The mask of the blood vessel
        """
        # if we use the brightfield image
        
        # load brightfield 
        path_image = self.experiments_folder_path + self.exp_name+".tif"
        
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        
        
        # Use the mask of the channel to crop the image
        first_image = self.images[0]
        contours = ski.measure.find_contours(self.label_channel)
        y_contours = []
        for contour in contours:
            for i in range(contour.shape[0]):
                y_contours.append(contour[i,0])
        min_y = int(min(y_contours))
        max_y = int(max(y_contours)) 
        
        image_brightfield = image_brightfield[min_y:max_y,:]
        image_brightfield = image_brightfield[:,cut_left:-1-cut_right]    
        
        image_debut = self.images_croped[0]

        mask_vessel = image_debut[:,:] > min_intensity_in_vessel
        inverse_mask_vessel = image_debut[:,:] <= min_intensity_in_vessel
        
        label = ski.measure.label(mask_vessel)
        label_inverse = ski.measure.label(inverse_mask_vessel)
        
        for prop in ski.measure.regionprops(label):
            if prop.area < 1000:
                # We remove the anomalies 
                label[label == prop.label] = 0
            else:
                label[label == prop.label] = 1
                
        for prop in ski.measure.regionprops(label_inverse):
            if prop.area < 1000:
                # We remove the anomalies 
                label_inverse[label_inverse == prop.label] = 1
            else:
                # We remove the anomalies 
                label_inverse[label_inverse == prop.label] = 0
                
        mask_vessel = label | label_inverse
        if self.plot_checks:
            plt.imshow(mask_vessel)
            plt.show()
        
        countours_vessel = ski.measure.find_contours(mask_vessel, 0.5)

        if self.plot_checks:
            fig, (ax1, ax2) = plt.subplots(2, sharex = True)
            ax1.imshow(image_brightfield, cmap="gray")
            
            for contour in countours_vessel:
                contour_real = np.copy(contour)
                contour_real[:,1] = self.cut_left + contour_real[:,1]
                ax1.plot(contour_real[:, 1], contour_real[:, 0], linewidth=3)
            ax1.set_xticks([])
            ax1.set_yticks([])
        
            #print(len(countours_vessel))
    
            ax2.imshow(image_debut)
            for contour in countours_vessel:
                ax2.plot(contour[:, 1], contour[:, 0], linewidth=3)
            ax2.set_xticks([])
            ax2.set_yticks([])
            plt.savefig(results_folder + "boundary_vessel.png")
            plt.show()

            
        # save figures for latter analysis
        if self.save_plot_checks:
            fig, (ax1, ax2) = plt.subplots(2, sharex = True)
            ax1.imshow(image_brightfield, cmap = "gray")
            
            for contour in countours_vessel:
                contour_real = np.copy(contour)
                contour_real[:,1] = self.cut_left + contour_real[:,1]
                ax1.plot(contour_real[:, 1], contour_real[:, 0], linewidth=3)
            ax1.set_xticks([])
            ax1.set_yticks([])
        
            #print(len(countours_vessel))
    
            ax2.imshow(image_debut)
            for contour in countours_vessel:
                ax2.plot(contour[:, 1], contour[:, 0], linewidth=3)
            ax2.set_xticks([])
            ax2.set_yticks([])
            plt.savefig(self.results_folder + "boundary_vessel.png")
            
        self.mask_vessel = mask_vessel


    def compute_vessel_mask_last_image(self,min_intensity_in_vessel,cut_left, cut_right, results_folder):
        """This function defines the mask for the blood vessel. 
        The boundary of the vessel can be computed by 2 different methods:
            1) from the brightfield image
            2) from the inetensity image using the first stable image
            
        Parameters:
        
        
        Output:
            - The mask of the blood vessel
        """
        # if we use the brightfield image
        
        # load brightfield 
        path_image = self.experiments_folder_path + self.exp_name+".tif"
        
        from analysis_brightfield import open_brightfield_im
        # open the image
        image_brightfield = open_brightfield_im(path_image)
        
        
        # Use the mask of the channel to crop the image
        first_image = self.images[-1]
        contours = ski.measure.find_contours(self.label_channel)
        y_contours = []
        for contour in contours:
            for i in range(contour.shape[0]):
                y_contours.append(contour[i,0])
        min_y = int(min(y_contours))
        max_y = int(max(y_contours)) 
        
        image_brightfield = image_brightfield[min_y:max_y,:]
        image_brightfield = image_brightfield[:,cut_left:-1-cut_right]    
        
        image_debut = self.images_croped[-1]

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

        if self.plot_checks:
            plt.imshow(mask_vessel)
            plt.show()
        
        countours_vessel = ski.measure.find_contours(mask_vessel, 0.5)
        
        
        if self.plot_checks:
            plt.figure()
            plt.imshow(mask_vessel != self.mask_vessel)
            plt.show()
        
    def compute_mask_close_bound(self):
    
        # now we define the area in which we follow the evolution of fluorescence
        mask_ROI = self.mask_vessel.copy()
        
        first_one = find_first_one(mask_ROI)  # - 9
        last_one = find_last_one(mask_ROI) # - 9
        
        for j in range (mask_ROI.shape[1]):
            one = np.where(mask_ROI[:,j] == 1)
            first_one_column = one[0][0] - first_one
            mask_ROI[first_one_column:one[0][0],j] = 1
            
            
            last_one_column = one[0][-1] + (mask_ROI.shape[0] - last_one)
            mask_ROI[one[0][-1]:last_one_column,j] = 1
        
        #mask_ROI = mask_ROI & (~mask_vessel)
        mask_ROI[:,:] = abs(1-(self.mask_vessel[:,:]))

        # We now define a small ROI close to the boundary of the vessel (to compute second Pd)
        mask_ROI_close_bound = mask_ROI.copy()

        index_col = 0
        for col in mask_ROI.T:
            # find index of first 0
            first_index = (col==0).argmax(axis=0)

            #find index of last zero
            idx = 0
            for elem in col:
                if elem==0:
                    index_last = idx
                idx+=1

            newcol = col.copy()

            newcol[first_index-10: first_index] = 0
            newcol[index_last: index_last+10] = 0

            mask_ROI_close_bound[:,index_col] = newcol

            index_col+=1
        
    
        return mask_ROI_close_bound


        

    def run_analysis(self, nb_image_vertical, cut_horizon, intensity_front, max_area, extract_video, dynamic_boundary = False):
        """This method runs the analysis of the video based on the masks for the channel 
        and the vessel

        """
        mask_ROI = self.mask_vessel.copy()
        # now we define the area in which we follow the evolution of fluorescence
        
        first_one = find_first_one(mask_ROI) - 1 # - 9
        last_one = find_last_one(mask_ROI) + 1 # - 9
        
        for j in range (mask_ROI.shape[1]):
            one = np.where(mask_ROI[:,j] == 1)
            first_one_column = one[0][0] - first_one
            mask_ROI[first_one_column:one[0][0],j] = 1
            
            
            last_one_column = one[0][-1] + (mask_ROI.shape[0] - last_one)
            mask_ROI[one[0][-1]:last_one_column,j] = 1
        
        #mask_ROI = mask_ROI & (~mask_vessel)
        mask_ROI[:,:] = abs(1-(self.mask_vessel[:,:]))

        # We now define a small ROI close to the boundary of the vessel (to compute second Pd)
        mask_ROI_close_bound = mask_ROI.copy()

        index_col = 0
        for col in mask_ROI.T:
            # find index of first 0
            first_index = (col==0).argmax(axis=0)

            #find index of last zero
            idx = 0
            for elem in col:
                if elem==0:
                    index_last = idx
                idx+=1

            newcol = col.copy()

            newcol[first_index-5: first_index] = 0
            newcol[index_last: index_last+5] = 0

            mask_ROI_close_bound[:,index_col] = newcol

            index_col+=1
        
        mask_ROI_close_bound = (mask_ROI_close_bound != mask_ROI)

        if self.plot_checks:
            print("The ROI for the computation of the second permeability coefficient")

            plt.imshow(mask_ROI_close_bound)
            plt.show()

        first_image = self.images_croped[0]
        label_channel_on_croped_image = np.ones(first_image[:,:].shape)
        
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
        cut_vessel_labels = cut_vertical(self.mask_vessel,nb_image_vertical)
    
        cut_images = cut_vertical(first_image[:,:], nb_image_vertical)

        
        # Have the intial mean intensity in blood vessel for each sub-image 
        I0_local = []
        for nb_image, label in enumerate(cut_vessel_labels):
            for prop in ski.measure.regionprops(label.astype(int),cut_images[nb_image].astype(int)):
                I0_local.append(prop.intensity_mean)
        
        
        # Have the initial image mean blood vessel diameter for each sub-image 
        diam_local = []
        for label in cut_vessel_labels:
            # Label is a matrice of 0 if this is not the blood vessel and 1 else so we compute the mean diameter with :
            diam_local.append(np.mean(np.sum(label, axis = 0))*500./131.) # coeff
            
        # save I0 and diam
        I0pd = pd.DataFrame(I0_local, columns=['average intensity'])
        dpd = pd.DataFrame(diam_local, columns=['diameter vessel']) 
        I0_filename = self.results_folder+'I0.csv'
        I0pd.to_csv(I0_filename, sep=';')
        diam_filename = self.results_folder+'diam.csv'
        dpd.to_csv(diam_filename, sep = ';')

        # define centroid in case horizontal cut        
        label_mask_channel = ski.measure.label(label_channel_on_croped_image)
        properties_channel = ski.measure.regionprops(label_mask_channel)
        
        centroid_channel = int(properties_channel[0].centroid[0])
        
        # If we have a hozitontal cut
        if cut_horizon:
            data_upper = []
            data_lower = []

            data_upper_close_bound = []
            data_lower_close_bound = []
            
            new_video = []
            new_video_with_contours = []
            upper_region = True
            lower_region = True
            print("Now running the computation of mean intensity in the ROI for all frames")
            for frame_number, image in enumerate(tqdm(self.images_croped)):
                if dynamic_boundary:
                    # recompute masks for each frame
                    print("here")
            
            
                # Cut the images
                # horizontally
                upper_image = image[:centroid_channel,:]
                lower_image = image[centroid_channel:,:] 
                image_regions = np.copy(image)
                # Draw a white line which separate both sides.
                image_regions[centroid_channel,:] = 255 
                    
                mask_channel_upper_zone = mask_ROI[:centroid_channel, :]
                mask_channel_lower_zone = mask_ROI[centroid_channel:, :]

                mask_vessel_close_bound_upper = mask_ROI_close_bound[:centroid_channel, :]
                mask_vessel_close_bound_lower = mask_ROI_close_bound[centroid_channel:, :]
                    
                # vertically
                images_upper, image_regions = cut_vertical(upper_image, nb_image_vertical, image_regions)
                images_lower = cut_vertical(lower_image, nb_image_vertical)
                labels_upper = [cut_vertical(mask_channel_upper_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
                labels_lower = [cut_vertical(mask_channel_lower_zone, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]

                labels_upper_close_bound = [cut_vertical(mask_vessel_close_bound_upper, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
                labels_lower_close_bound = [cut_vertical(mask_vessel_close_bound_lower, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]

                if extract_video:
                    # Add the annotate image to the list
                    new_video.append(image_regions)
    
                    # plot ROI
                    image_regions_contours = np.copy(image_regions)
                    
                    # Display the contours of the diffusion of the image
                    image_regions_contours[contours_ROI != 0] = 255
                    
                    image_label, _ = labelisation(image[:,:],intensity_front,max_area)
                    contours = ski.measure.find_contours(image_label)
                    # Create a image with 0 if this is not the contour of the diffusion and 1 else
                    contours_vessel = np.zeros(image_regions_contours.shape[0:2])
                    for contour in contours:
                        for i in range(len(contour[:,1])):
                            contours_vessel[int(contour[i,0]),int(contour[i,1])] = 1
                    
                    # Display it on the image
                    image_regions_contours[contours_vessel !=0] = 255
                    
                    # Add this annotate image to a list
                    new_video_with_contours.append(image_regions_contours)
                    
                    
                
                for nb_sousimage in range(nb_image_vertical):
                    # Compute the properties of the image sub-regions 
                    properties_up = ski.measure.regionprops(labels_upper[nb_sousimage], images_upper[nb_sousimage])
                    properties_up_close_bound = ski.measure.regionprops(labels_upper_close_bound[nb_sousimage], images_upper[nb_sousimage])

                    # Split the properties on two tables : the upper wall and the lower wall
    
                    if not properties_up:
                        upper_region = False
                    else:
                        for prop in properties_up:
                            data_upper.append({
                                'sous_image': nb_sousimage,
                                'frame': frame_number,
                                'mean_intensity': prop.intensity_mean
                            })

                    if not properties_up_close_bound:
                        upper_region = False
                    else:
                        for prop in properties_up_close_bound:
                            data_upper_close_bound.append({
                                'sous_image': nb_sousimage,
                                'frame': frame_number,
                                'mean_intensity': prop.intensity_mean
                            })
    
                    properties_low = ski.measure.regionprops(labels_lower[nb_sousimage], images_lower[nb_sousimage])
                    properties_low_close_bound = ski.measure.regionprops(labels_lower_close_bound[nb_sousimage], images_lower[nb_sousimage])

                    if not properties_low:
                        lower_region = False
                    else:
                        for prop in properties_low:
                            data_lower.append({
                                'sous_image': nb_sousimage,
                                'frame': frame_number,
                                'mean_intensity': prop.intensity_mean
                            })

                    if not properties_low_close_bound:
                        lower_region = False
                    else:
                        for prop in properties_low_close_bound:
                            data_lower_close_bound.append({
                                'sous_image': nb_sousimage,
                                'frame': frame_number,
                                'mean_intensity': prop.intensity_mean
                            })
                        
            # Organisation and extraction of the average intensity table for the lower and upper parts of the image 
            if upper_region:
                tab_upper = pd.DataFrame(data_upper)
                results_upper = tab_upper.pivot(index='sous_image', columns='frame', values='mean_intensity')
                filename_csv = self.results_folder+str("results_upper.csv")
                results_upper.to_csv(filename_csv, sep=';')

                tab_upper_close_bound = pd.DataFrame(data_upper_close_bound)
                results_upper_close_bound = tab_upper_close_bound.pivot(index='sous_image', columns='frame', values='mean_intensity')
                filename_csv = self.results_folder+str("results_upper_close_bound.csv")
                results_upper_close_bound.to_csv(filename_csv, sep=';')
                
                
            else:
                print("There is no upper region. Probably this is because the upper boundary of the blood vessel touches the boundary of the channel in one point")
                
            if lower_region:
                tab_lower = pd.DataFrame(data_lower)
                results_lower = tab_lower.pivot(index='sous_image', columns='frame', values='mean_intensity')
                filename_csv = self.results_folder+str("results_lower.csv")
                results_lower.to_csv(filename_csv, sep=';')

                tab_lower_close_bound = pd.DataFrame(data_lower_close_bound)
                results_lower_close_bound = tab_lower_close_bound.pivot(index='sous_image', columns='frame', values='mean_intensity')
                filename_csv = self.results_folder+str("results_lower_close_bound.csv")
                results_lower_close_bound.to_csv(filename_csv, sep=';')
            else:
                print("There is no bottom region. Probably this is because the upper boundary of the blood vessel touches the boundary of the channel in one point")
           
            if extract_video:
                # Extract the annotate video
                output_path = self.results_folder+str('delimited_regions.avi')
                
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
                output_path = self.results_folder +str('delimited_regions_with_contours.avi')
                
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
            labels = [cut_vertical(mask_ROI, nb_image_vertical)[i].astype(int) for i in range(nb_image_vertical)]
            for frame_number, image in enumerate(self.images_croped):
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
            filename = self.results_folder + str('results.csv')
            result.to_csv(filename, sep=';')
            
            
            if extract_video:
                # Extract the annotate video
                output_path = self.results_folder + str('delimited_regions.avi')
                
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
                output_path = self.results_folder + str('delimited_regions_with_contours.avi')
                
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
 
