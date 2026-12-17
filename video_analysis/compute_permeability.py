#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import skfda
from skfda.misc.hat_matrix import (
    LocalLinearRegressionHatMatrix)
from skfda.preprocessing.smoothing import KernelSmoother

import scipy as scp
from scipy.signal import savgol_filter



def smooth_curves(fd, result_path, plot_indic = False):
    """Function to smooth the curves of the permeability and returns both the smoothen curves and their derivaatives
    
    """
    
    fd_sm = KernelSmoother(kernel_estimator= LocalLinearRegressionHatMatrix(bandwidth = 12),).fit_transform(fd)
    
    if plot_indic:
        fig = fd.plot()
        plt.title("raw diffusion curves")
        plt.xlabel("Time in s")
        plt.ylabel("Intensity (red level from 0 to 255)")
        plt.savefig(result_path +str("raw_diffusion_curves.tiff"))

        
        fd_sm.plot()
        plt.title("smoothen diffusion curves")
        plt.xlabel("Time in s")
        plt.ylabel("Intensity (red level from 0 to 255)")
        plt.savefig(result_path +str("smoothen_diffusion_curves.tiff"))


        fig = fd_sm.derivative(order = 1).plot()
        plt.title("curves derivative")
        plt.xlabel("Time in s")
        plt.ylabel("derivative magnitude (Intensity/s)")
        plt.savefig(result_path +str("curves_derivative.tiff"))
    
    return fd_sm, fd_sm.derivative(order=1)
    
def compute_permeability_newcoeff(result_path, path_excel_file, diam_file, I0_file, dt = 1./3):
    """
        Computes the permeability coefficient following
        Pd = d/4*1/I_0*(d_t I(t))_0, 
        where d = is the vessel diameter, I_0 is the average intensity in the vessel region, 
        I(t) is avreage intensity in the region of interest
        
        Args:
            - path_excel_file: path the csv file (str)
            - dt: time spacing between two frames in ms (float)
            - diam: vessel diameter in mu_m (float)
            - I_0: average intensity in vessel
        return:
            - list of permeability coeff
    """
    data_diff = pd.read_csv(path_excel_file, sep = ";") # read csv file

    mtx_data = data_diff.to_numpy()
    nb_row, nb_col = mtx_data.shape

    grid_points = np.linspace(0, nb_col*dt, nb_col-1)

    #print(grid_points)
    fd = skfda.representation.grid.FDataGrid(mtx_data[:,1:],grid_points=grid_points) 

    diam = pd.read_csv(diam_file, sep = ";") # read diameter vessel for each section
    I0 = pd.read_csv(I0_file, sep = ";") # read I0 for each section

    data_smoothen, derivativ_curves = smooth_curves(fd,result_path, plot_indic = True)

    permea = []
    for index in range(0,nb_row): # iterate on lines
    
        #print("intensity vessel: " + str(I0.iat[index,1]))
        #print("diam vessel: " + str(diam.iat[index,1]))
        permea.append(derivativ_curves.data_matrix[index,0][0] * 1./I0.iat[index,1] * (diam.iat[index,1])/4.) # use the formula to compute permeability 
        #print(mtx_data[index,1] )
        #print(mtx_data[index,0] )
        #permea.append((mtx_data[index,2] - mtx_data[index,1])/dt * 1./I0.iat[index,1] * (diam.iat[index,1])/4.) 
    return permea


def compute_permeability_oldcoeff(result_path, path_excel_file, diam_file, I0_file, dt = 1./3):
    """
        Computes the permeability coefficient following
        Pd = d/4*1/I_0*(d_t I(t))_0, 
        where d = is the vessel diameter, I_0 is the average intensity in the vessel region, 
        I(t) is avreage intensity in the region of interest
        
        Args:
            - path_excel_file: path the csv file (str)
            - dt: time spacing between two frames in ms (float)
            - diam: vessel diameter in mu_m (float)
            - I_0: average intensity in vessel
        return:
            - list of permeability coeff
    """
    data_diff = pd.read_csv(path_excel_file, sep = ";") # read csv file

    mtx_data = data_diff.to_numpy()
    nb_row, nb_col = mtx_data.shape

    grid_points = np.linspace(0, nb_col*dt, nb_col-1)

    #print(grid_points)
    fd = skfda.representation.grid.FDataGrid(mtx_data[:,1:],grid_points=grid_points) 

    diam = pd.read_csv(diam_file, sep = ";") # read diameter vessel for each section
    I0 = pd.read_csv(I0_file, sep = ";") # read I0 for each section

    data_smoothen, derivativ_curves = smooth_curves(fd,result_path, plot_indic = True)

    permea = []
    for index in range(0,nb_row): # iterate on lines
    
        #print("intensity vessel: " + str(I0.iat[index,1]))
        #print("diam vessel: " + str(diam.iat[index,1]))
        permea.append(derivativ_curves.data_matrix[index,0][0] * 1./I0.iat[index,1] * (diam.iat[index,1])/4.) # use the formula to compute permeability 
        #print(mtx_data[index,1] )
        #print(mtx_data[index,0] )
        #permea.append((mtx_data[index,2] - mtx_data[index,1])/dt * 1./I0.iat[index,1] * (diam.iat[index,1])/4.) 
    return permea


def compute_permea(side, I0_file, diam_file, results_folder, frame_rate, index_time_comput, size_canal, window_size, poly_order):


    

    # for the diameter of the 

    #diam = pd.read_csv(diam_file, sep = ";") # read diameter vessel for each section
    #I0 = pd.read_csv(I0_file, sep = ";") # read I0 for each section



    
    if side == "lower":
        excel_file = results_folder + "results_lower.csv"
        excel_file_close_bound = results_folder + "results_lower_close_bound.csv"
    elif side == "upper":
        excel_file = results_folder + "results_upper.csv"
        excel_file_close_bound = results_folder + "results_upper_close_bound.csv"
    
    df = pd.read_csv(excel_file, sep = ";", index_col = "sous_image") # read csv file
    df_np = df.to_numpy()
    df_close_bound = pd.read_csv(excel_file_close_bound, sep = ";", index_col = "sous_image") # read csv file
    df_close_bound_np = df_close_bound.to_numpy()
    tt = np.linspace(0,df_np.shape[1]*frame_rate, df_np.shape[1])


    nb_row, nb_col = df_np.shape

    #print(grid_points)
    fd = skfda.representation.grid.FDataGrid(df_np[:,1:],grid_points=tt) 

    for line in fd:
        print(line)
    
    permea = []
    permea_second_method = []
    fig, (ax1,ax2, ax3) = plt.subplots(nrows=1, ncols=3)
    index = 0
    for line in df_np:
        # non regularized
        ax1.plot(tt,line)
        ax1.set_title("Raw diffusion curves")
        # regularized using Savitzky-Golay Algo
        smoothed_curve = savgol_filter(line, window_size, poly_order)
        ax2.plot(tt,smoothed_curve)
        ax2.set_title("Smoothed diffusion curves")
        # compute permeability with first method
        permea.append((smoothed_curve[10]-smoothed_curve[0])/(tt[10]) * 1./I0.iat[index,1] * (diam.iat[index,1])/4.)
        
        # compute permeability with second method
        line_close_bound = df_close_bound_np[index,:]
        smoothed_curve_close_bound = savgol_filter(line_close_bound, window_size, poly_order)
        ax3.plot(tt,smoothed_curve_close_bound)
        ax3.set_title("Diffusion curve close to the vessel")
        permea_second_method.append(
            (smoothed_curve[index_time_comput]-smoothed_curve[index_time_comput-10])/(tt[index_time_comput]-tt[index_time_comput-10]) 
            * (size_canal**2 - np.pi*(diam.iat[index,1]/2.)**2)/(np.pi*(diam.iat[index,1]))
            *1./(I0.iat[index,1] - smoothed_curve_close_bound[index_time_comput] )) # this does not work if the vessel is not a cylinder
        """
        if smoothed_curve[index_time_comput]-smoothed_curve[index_time_comput-10]<0:
            plt.figure()
            plt.plot(tt,smoothed_curve)
            plt.show()
        """
        index += 1
    plt.savefig(results_folder + "curves_" + side + ".png")
    plt.show()

    permeapd = pd.DataFrame(permea, columns=['permeability'])
    csv_filename = results_folder + "permeability_standard_method_" + side + ".csv"
    permeapd.to_csv(csv_filename, sep=';')
    
    permeapd = pd.DataFrame(permea_second_method, columns=['permeability'])
    csv_filename = results_folder + "permeability_second_method_"+side+".csv"
    permeapd.to_csv(csv_filename, sep=';')
    
    return permea, permea_second_method



def compute_permea_with_spline_regul(side, I0_file, diam_file, results_folder, frame_rate, time_comput, size_canal, nb_basis_functions):
    """This function computes the two permeability coefficients using a
    regularization of the diffusion curves using Bsplines. From the regularization,
    the derivative in time of the intensity is computed.

    Args:
       - side (str): "lower" or "upper" part of the vessel.
       - I0_file (str): path and name for the excel file containing
                        the average intensity within the vessel.
       - diam_file (str): path and name for the excel file containing
                          the diameter of the vessel.
       - results_folder (str): path for the folder to save the results.
       - frame_rate (int): number of frames per seconds (often 3).
       - time_compute (int): time in seconds at which we compute
                      the time derivative of the intensity for the second method.
       - size_canal (float): size of the canal in mu meter.
       - nb_basis_functions (int): number of basis functions used for the regularization with Bplines.

    Return: None (but save results in excel files)
    """


    # As for the article the intensity within the vessel is saturated, we assume that the
    # intnstity I_0 is given by the calibration curves.
    # For a concentration of 100 mu g/ml, assumed to be homogeneously distributed within the vessel
    # and constant in time, we have I0 = 897.37

    I0_const = 897.37

    size_canal = 1000.**2

    print()
    
    diam = pd.read_csv(diam_file, sep = ";") # read diameter vessel for each section
    

    if side == "lower":
        excel_file = results_folder + "results_lower.csv"
        excel_file_close_bound = results_folder + "results_lower_close_bound.csv"
    elif side == "upper":
        excel_file = results_folder + "results_upper.csv"
        excel_file_close_bound = results_folder + "results_upper_close_bound.csv"
    
    df = pd.read_csv(excel_file, sep = ";", index_col = "sous_image") # read csv file
    df_np = df.to_numpy()
    df_close_bound = pd.read_csv(excel_file_close_bound, sep = ";", index_col = "sous_image") # read csv file
    df_close_bound_np = df_close_bound.to_numpy()

    dt = 1./float(frame_rate) # the number of seconds per image

    nb_row, nb_col = df_np.shape
    tt = np.linspace(0,nb_col*dt, nb_col-1)

    fd = skfda.representation.grid.FDataGrid(df_np[:,1:],grid_points=tt) # transform raw data to skfda format FDataGrid

    basis = skfda.representation.basis.BSplineBasis(n_basis=nb_basis_functions) # the Bpline basis
    regul_data = fd.to_basis(basis) # use the regularizing basis to approximate the data

    deriv_regul_data = regul_data.derivative(order=1).copy()


    df_close = skfda.representation.grid.FDataGrid(df_close_bound_np[:,1:],grid_points=tt)
    regul_data_close = df_close.to_basis(basis)

    
    # save the images
    plt.rcParams['figure.figsize'] = [15, 7.5]
    
    fig, (ax1,ax2,ax3) = plt.subplots(nrows=1, ncols=3)
    fd.plot(axes =ax1)
    ax1.set_title("Raw data")
    regul_data.plot(axes = ax2)
    ax2.set_title("Smoothed curve")
    regul_data_close.plot(axes=ax3)
    ax3.set_title("Smooth curve close")
    plt.savefig(results_folder + "curves_" + side + ".png")

    permea_original_method = []
    permea_second_method = []
    fig, (ax1,ax2, ax3) = plt.subplots(nrows=1, ncols=3)
    # now for each curve, compute the two permeability coefficients (old and new)
    for index in range(0,nb_row): # iterate on lines
        raw_curve = fd[index]
        smooth_curve = regul_data[index]
        derive_curve = deriv_regul_data[index]
        smooth_curve_close = regul_data_close[index]

        coeff_1 = derive_curve(0).squeeze() * 1./I0_const * (diam.iat[index,1])/4.
        coeff_2 =  derive_curve(time_comput).squeeze() * (size_canal - np.pi*(diam.iat[index,1]/2.)**2)/(np.pi*(diam.iat[index,1]))*1./(I0_const - smooth_curve_close(time_comput).squeeze())     
        permea_original_method.append(coeff_1)
        permea_second_method.append(coeff_2)
    
    return permea_original_method, permea_second_method

