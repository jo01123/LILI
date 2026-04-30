import cv2
import numpy as np
from torchvision import transforms
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.colors import ListedColormap


from .explanations import compute_gradients

def remove_ticks_and_spines(axes):
    if isinstance(axes, np.ndarray):
        for ax in axes.flatten():
            remove_ticks_and_spines(ax)
    else:
        axes.set_xticks([])
        axes.set_yticks([])
        for s in axes.spines:
            axes.spines[s].set_visible(False)


def create_transparency_adaptive_cmap(cmap=plt.cm.viridis, strength=.12):
    """
    Creates a colormap that is more transparent for lower values, but has a
    higher alpha for higher values; up to intransparent for the highest value.

    cmap=plt.cm.viridis:
        colormap instance of plt.cm or string with colormap name
    strength=.12:
        value from the intervall [0;oo). 
        Higher strength is more transparency lower values.
    """
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    adaptive_cmap = cmap(np.arange(cmap.N))
    # Set alpha (do not start at 0 (completely transparent))
    adaptive_cmap[:,-1] = np.linspace(1e-3, 1, cmap.N)**strength 
    return ListedColormap(adaptive_cmap)


def get_hmap_overlay(img, hmap):
    return cv2.addWeighted(cv2.applyColorMap(255-hmap, cv2.COLORMAP_JET), 0.5, img, 0.5, 0)


def draw_boundaries(img, segments, color=(1, 1, 0), mode='thick'):
    return (mark_boundaries(np.array(img), segments, color=color, mode=mode) * 255).astype('uint8')

def plot_segment_ids(segments, plot=all, ax=plt):
    segments_ids = np.unique(segments)
    if plot is not all:
        segments_ids = set(segments_ids) & set(plot)
    centers = np.array([np.mean(np.nonzero(segments==i),axis=1) for i in segments_ids])
    ax.scatter(centers[:,1], centers[:,0], c='red',s=10)
    for i, txt in enumerate(segments_ids):   
        ax.annotate(txt, (centers[i,1]+4, centers[i,0]),color='red')


def plot_image_segmentation(axis,
                            image,
                            segments,
                            title=None,
                            show_seg_ids=True,
                            boundaries_mode='thick',
                            boundaries_color=(1, 1, 0)
                            ):
    """
    This functions plots the superpixels over an image.
    
    INPUT:
        - axis: the axis on which to plot
        - image: the image to plot
        - segments: the superpixels ids
        - title: title of the figure
        - show_seg_ids: if True, display the superpixel ids in red
    """      
    if show_seg_ids: plot_segment_ids(segments, ax=axis)
    if title is not None: axis.set_title(title,fontsize=25)
    axis.imshow(draw_boundaries(np.array(image), segments, mode=boundaries_mode, color=boundaries_color))
    remove_ticks_and_spines(axis)
    

def plot_lime_explanation(explanation, 
                          label=None, 
                          num_features=10,
                          segment_ids=False, 
                          mark_bounds=False, 
                          ax=None, 
                          ax_colorbar=None, 
                          cbar=True,
                          cbar_format='%.2f',
                          cbar_shrink=1,
                          alpha=None):
    if ax is None:
        ax = plt.subplots()[1]
    if alpha is None:
        alpha = .6 - .1*(num_features is None)
    if label is None:
        label = explanation.top_labels[0]
    hmap = np.zeros(explanation.image.shape[:2], dtype='float')
    max_abs_weight = 0
    image = explanation.image
    for segment_id, weight in explanation.local_exp[label][:num_features]:
        assert segment_id in explanation.segments
        is_segment = explanation.segments == segment_id
        hmap[is_segment] = weight
        if num_features:
            image = mark_boundaries(image, is_segment)
        if abs(weight) > max_abs_weight:
            max_abs_weight = abs(weight)
    if mark_bounds and not num_features:
        image = mark_boundaries(image, explanation.segments)
    ax.imshow(image)
    im = ax.imshow(np.ma.masked_where(hmap == 0, hmap), 
                   cmap='PiYG', # 'PRGn' # 'seismic_r', 'RdYlGn'
                   alpha=alpha, 
                   vmax=max_abs_weight, 
                   vmin=-max_abs_weight) 
    if cbar:
        if cbar_format:
            cbar = plt.colorbar(im, cax=ax_colorbar, format=cbar_format, shrink=cbar_shrink)
            unique_labels = sorted([label.get_text() for label in cbar.ax.get_ymajorticklabels()], key=lambda v:float(v))
            cbar.set_ticks(list(map(float, unique_labels)))
            cbar.set_ticklabels(unique_labels)
        else:
            cbar = plt.colorbar(im, cax=ax_colorbar, shrink=cbar_shrink)
    if segment_ids:
        plot_segment_ids(explanation.segments, 
                         plot=[id for id,weight in explanation.local_exp[label][:num_features]],
                         ax=ax)
    remove_ticks_and_spines(ax)


def plot_gradients(img,  
                   grad,
                   ax=plt,
                   cmap=create_transparency_adaptive_cmap(),
                   cmap_strength=.12,
                   alpha=.95,
                   colorbar=False):
    """
    Plots the aggregated gradients as specified by
        utils.explanations.compute_gradients(img, layer=layer, class_idx=class_idx, return_aggregated=True)

    Params:
        colorbar=False
            displays a colorbar if True. Note: For a transparency adaptive 
            cmap (default) it works only in combination with alpha=None.
    """
    img = transforms.Resize(tuple(reversed(grad.shape)))(img)
    ax.imshow(img)
    im = ax.imshow(grad, alpha=alpha, cmap=cmap)
    if colorbar: plt.colorbar(im)
