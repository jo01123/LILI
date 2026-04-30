
#####################################################
# This is a reproduction of experiments conducted in:
# https://github.com/m-chaves/LIME
#####################################################

import numpy as np
import matplotlib.pyplot as plt 
from PIL import Image
import cv2
from scipy.spatial import distance_matrix
from tqdm import tqdm

from utils.models import transform_lama_size
from utils.explanations import explain_lime_inpaint
from utils.results_io import save_lime_explanation
from utils.lime_original.wrappers.scikit_image import SegmentationAlgorithm


input_shape = 304


def get_replace_image(image, replace_color, norm_image, segments):
    """
    This function takes and image, a replacement color and segments (superpixels) related to that image, and returns the replacement image necessary for LIME. For instance if the replacement color is the mean then the replacement image consists on a each superpixels colored with the average color in the original image superpixel. 

        Inputs:
            image: a 3 channel image (can be rbg or normalized)
            replace_color: Defines the color that would replace a superpixel when it is "turned of" by the LIME algorithm. It can be a tuple of 3 numbers from 0 to 255 corresponding to rgb, "mean", "mean of pixels", "neighbors", "neighbors median", "median color", "borders" or "border superpixels". If it is a tuple it will apply an specific color, if it is "mean" it will apply the mean of the superpixel, if it is "mean of pixels" it will use the mean color for all pixels,  "neighbors" it will apply the mean color the superpixel's neighbors, "neighbors median" uses the median color among the mean color of the superpixel's neighbors, "median color" takes the median color among the mean color of the superpixels, "border" takes de median color among the colors of the pixels in the border of the image, "border superpixels" takes the median among the mean color of the superpixels in the border. 
            norm_image: Boolean. True if the image is normalized, False if it is in rgb.
            segments: superpixels derived from SegmentationAlgorithm for that specific image.            

        Outputs:
            replace_image: image necessary for LIME. For instance if the replacement color is the mean then the replacement image consists on a each superpixels colored with the average color in the original image superpixel. 
        """    
    
    # Create replacement image
    replace_image = image.copy()

    # Replacing with the mean of the superpixel
    if replace_color == "mean" or replace_color == "median color":
        for seg in np.unique(segments):
            replace_image[segments == seg] = (
                np.mean(image[segments == seg][:, 0]),
                np.mean(image[segments == seg][:, 1]),
                np.mean(image[segments == seg][:, 2]))
    
    #Replace with the mean of the image
    if replace_color == "mean of pixels":
        replace_image[:] = img.mean(axis=(0,1))
    
    # Replacing with median color of superpixels, or median color of the border pixels, or the median color of the superpixels in the border
        
    if replace_color == "median color":        
        # Get the colors from the superpixels
        colors = []
        for seg in np.unique(segments):
            colors.append([replace_image[segments == seg][0, 0],
            replace_image[segments == seg][0, 1],
            replace_image[segments == seg][0, 2]])
    
    if replace_color == "border":
        #Get the colors from the border of the image
        colors = np.concatenate([*img[[0,-1],1:-1], *img[:,[0,-1]]])
    
    if replace_color == "border superpixels":
        # Matrix identifying the borders
        border_matrix = np.zeros([input_shape, input_shape])
        border_matrix[[0,-1]] = 1
        border_matrix[:,[0,-1]] = 1
        # Get the superpixels that are in the border
        superpix_border = np.unique((segments + 1) * border_matrix) - 1
        superpix_border = superpix_border[1:]
        # Get the mean color of each superpixels in the border
        colors = []
        for sup in superpix_border:
            colors.append((
                np.mean(image[segments == sup][:, 0]),
                np.mean(image[segments == sup][:, 1]),
                np.mean(image[segments == sup][:, 2])))
        colors = np.uint8(colors)

    if replace_color == "median color" or replace_color == "border" or replace_color == "border superpixels":
        # Distance matrix
        dist_matrix = distance_matrix(colors, colors)
        # Sum by rows and get the argmin
        color_position = np.argmin(np.sum(dist_matrix, axis = 0))
        # Replace with the color with the minimal distances
        replace_image[:] = tuple(colors[color_position])


    # Replacing with the mean or median color of its neighbors superpixels
    if replace_color == "neighbors" or replace_color == "neighbors median":
        kernel = np.ones((3, 3), 'uint8')
        for seg in np.unique(segments):
            # Binary matrix identifying a superpixel
            superpix = (segments == seg).astype(np.uint8)
            # Dilate the superpixel
            dilate_img = cv2.dilate(superpix, kernel, iterations=1)
            # Take the outer edge of the superpixel
            border_superpix = dilate_img-superpix 
            # Identify the neighbors of the segment
            neighbors = np.array([i for i in np.unique(border_superpix * (segments+1)) if i !=0]) - 1
            
            if replace_color == "neighbors":
                # Create a boolean matrix to identify the pixels that belong to the neighbors
                neighbors_matrix = np.zeros(input_shape*input_shape,  dtype=bool).reshape(input_shape,input_shape)
                for nei in neighbors:
                    neighbors_matrix += (segments == nei)
                # Use the mean color of the neighbors to color the superpixel
                replace_image[segments == seg] = (
                    np.mean(image[neighbors_matrix][:, 0]),
                    np.mean(image[neighbors_matrix][:, 1]),
                    np.mean(image[neighbors_matrix][:, 2]))
            
            if replace_color == "neighbors median":    
                # Get the mean color for each neighbor superpixel
                colors = []
                for nei in neighbors:
                    colors.append((
                        np.mean(image[segments == nei][:, 0]),
                        np.mean(image[segments == nei][:, 1]),
                        np.mean(image[segments == nei][:, 2])))
                colors = np.uint8(colors)
                # Distance matrix of the colors
                dist_matrix = distance_matrix(colors, colors)
                # Sum by rows and get the argmin
                color_position = np.argmin(np.sum(dist_matrix, axis = 0))
                # Use the median color of the neighbors to color the superpixel
                replace_image[segments == seg] = colors[color_position]

    # Replacing with a specific color
    if len(replace_color) == 3:
        #Normalize hiden color if necesary 
        if norm_image:
            replace_color = tuple(2*i/255-1 for i in replace_color)
        #Replace with the specific color
        replace_image[:] = replace_color

    return replace_image

img = 'img/m-chaves/ILSVRC2017_test_00000028.JPEG'
img = Image.open(img)
img = transform_lama_size(img)

SEED = 42
segmentation_fn = SegmentationAlgorithm('quickshift', kernel_size=4, max_dist=200, ratio=0.2, rng=SEED)
segments = segmentation_fn(img)

methods = ["mean", # mean of the superpixel
           "mean of pixels", # mean color for all pixels
           "neighbors", # mean color the superpixel's neighbors 
           "neighbors median", # median color among the mean color of the superpixel's neighbors
           "median color", #  median color among the mean color of the superpixels
           "border", # median color among the colors of the pixels in the border of the image
           "border superpixels", # median among the mean color of the superpixels in the border
           (0,0,0)] # apply an specific color
    
for method in tqdm(methods):
    replacement_img = get_replace_image(img, method, norm_image=False, segments=segments)
    expl = explain_lime_inpaint(img, batch_predict_wrapped, 
                             top_labels=1, num_samples=1000, 
                             weighted=True, 
                             batch_size=50, 
                             expand_mask_by=0,
                             batch_inpaint=None,
                             replacement_img=replacement_img,
                             seed=SEED)
    save_lime_explanation(expl, f'lime_results/deterministic/{method if method != (0,0,0) else 'black'}')