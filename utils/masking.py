import cv2
from cv2 import findContours
import numpy as np

from .lime_original.wrappers.scikit_image import SegmentationAlgorithm

def create_segments(img, seed, kernel_size=4, ratio=.02, max_dist=200):
    """
    Segmentation with LIME default parametern
    """
    segmentation_fn = SegmentationAlgorithm('quickshift', kernel_size=kernel_size,
                                            max_dist=max_dist, ratio=ratio, rng=seed)
    segments = segmentation_fn(img)
    segments_ids = np.unique(segments)
    for i,id in enumerate(segments_ids):
        segments[segments == id] = i
    return segments

def expand_mask(mask, n_pixel):
    mask = mask.astype('uint8')
    contours, hierarchy = findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    expanded_mask = mask.copy()
    for c in contours:
        for indices in c:
            assert len(indices) == 1
            y,x = indices[0]
            expanded_mask[x-n_pixel:x+n_pixel, y-n_pixel:y+n_pixel] = 1
    return expanded_mask