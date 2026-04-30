import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from os import listdir
from os.path import join, isdir
from scipy.special import softmax
from torchvision import models, transforms
from tqdm import tqdm

from utils.models import inception_v3_imagenet
from utils.results_io import load_json, load_lime_explanation


RESULTS_PATH = './lime_results/imagenet_test_images1000'

DEVICE = 'cuda' #'cpu'
assert DEVICE == 'cpu' or torch.cuda.is_available()
BATCH_SIZE = 1000

BOUNDING_BOX_AS_SQUARE = False
ALPHAS = np.arange(0, 1, .05) # like an Agarwal (Explaining Image Classifiers by Removing Input Features Using Generative Models)


metadata = load_json(join(RESULTS_PATH, 'metadata.json'))
classes, preprocess, model = inception_v3_imagenet('cpu')
# the normal preprocessing method crops the image. We don't want that
# Further we need the image here to be squeezed to square size
prepro_no_crop = transforms.Compose([
    transforms.Resize((preprocess.crop_size[0], preprocess.crop_size[0]), 
                      interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(), 
    transforms.Normalize(mean=preprocess.mean, std=preprocess.std) 
])

def load_expl_attr_map(path, image):
    def get_attribution_map(explanation, target_class):
        attribution_map = np.full_like(explanation.segments, np.nan, dtype=np.float64) #np.empty_like(explanation.segments, dtype=np.float64)
        for s, w in explanation.local_exp[target_class]:
            attribution_map[explanation.segments == s] = w
        assert not (attribution_map == np.nan).any()
        return attribution_map
    explanation = load_lime_explanation(path, image=image)
    target_class = explanation.top_labels[0] 
    attribution_map = get_attribution_map(explanation, target_class)
    return explanation, target_class, attribution_map


def get_bounding_boxes(attribution_maps, thresholds, batch_size):
    """
    attribution_maps: one attribution map (used for all thresholds) or a batch
    thresholds: the thresholds for the batch (batch size)
    """
    if attribution_maps.ndim == 2:
        attribution_maps = np.stack([attribution_maps]*batch_size)
    binary_maps = (attribution_maps > thresholds.reshape(-1, 1, 1)).astype(np.uint8)
    xywh = []
    for m in binary_maps:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        assert contours # possibly empty of binary_maps is unary (all true or all falls)
        # Get the smallest rectangle containing all salient regions
        x, y, w, h = cv2.boundingRect(contours[0])
        for cnt in contours[1:]:
            _x, _y, _w, _h = cv2.boundingRect(cnt)
            x = min(x, _x)
            y = min(y, _y)
            w = max(w, _x + _w - x)
            h = max(h, _y + _h - y)
        
        if BOUNDING_BOX_AS_SQUARE:
            d = abs(w - h)
            if w > h:
                y = max(0, y - d//2)
                h = w
            else:
                x = max(0, x - d//2)
                w = h

        xywh.append((x, y, w, h))
    return np.array(xywh).T

def saliency_metric_batch(images, attribution_maps, target_classes, thresholds, probability_original=None):
    """
    images: one image (used for all thresholds) or a batch of images
    attribution_maps: one attribution map (used for all thresholds) or a batch
    target_classes: one target class (used for all thresholds) or a batch
    thresholds: the thresholds for the batch (batch size)
    """
    assert len(thresholds)
    batch_size = len(thresholds)

    def evaluate_crop(crops):
        # the normal preprocessing method crops the image. We don't want that
        input_batch = torch.stack([prepro_no_crop(Image.fromarray(c) if isinstance(c, np.ndarray) else c) for c in crops])
        with torch.no_grad():
            output = model(input_batch)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        t = [target_classes]*batch_size if isinstance(target_classes, int) else target_classes
        return np.array([p[c] for c, p in zip(t, probabilities)])

    x, y, w, h = get_bounding_boxes(attribution_maps, thresholds, batch_size)
    a = (w * h) / (images.shape[-2] * images.shape[-3]) # area fraction
    a_tilde = np.maximum(a, 0.05)
    
    cropped_images = []
    for img, xi, yi, hi, wi in zip(images if images.ndim == 4 else [images]*batch_size, x, y, h, w):
        cropped = img[yi:yi+hi, xi:xi+wi]  # Crop the image, no resize necessary, because it is done as part of the InceptionV3 `preprocess`
        cropped_images.append(cropped)

    p_c = evaluate_crop(cropped_images)
    s = np.log(a_tilde) - np.log(p_c)
    if probability_original is not None:
        m = np.log(a_tilde) - np.log(p_c / probability_original)
        return s, m
    return s

def compute_all_thresholds(result_list, results_own_list, explanation, target_class, attribution_map, probability_original):
    for i in range(0, len(ALPHAS), BATCH_SIZE):
        s, m = saliency_metric_batch(
            explanation.image, 
            attribution_map,
            target_class, 
            thresholds=ALPHAS[i:i+BATCH_SIZE]*attribution_map.max(), # we consider only positive contributions
            probability_original=probability_original
        )
        result_list.extend(s)
        results_own_list.extend(m)


def save_results_df(results, path):
    columns = pd.MultiIndex.from_product([['default'], [0], ALPHAS]).union(
                pd.MultiIndex.from_product([inpaint_methods, metadata['N_PIXEL_EXPANSIONS'], ALPHAS]))[::-1]
    columns.names = ['method', 'n pixel mask expansion', 'alpha']
    index = pd.MultiIndex.from_tuples(images) 
    results = pd.DataFrame(results, index=index, columns=columns)
    results.to_csv(path)
        

################################################
# Run evaluation 
################################################
results = []
results_own_metric = []
images = []
inpaint_methods = ['LaMa', 'DeepFill']
for img_name in tqdm(listdir(RESULTS_PATH)):
    img_dir = join(RESULTS_PATH, img_name)
    if not isdir(img_dir) or img_name.startswith('stability'):
        continue

    img = np.array(Image.open(join(img_dir, 'image.png')))
    logits = np.load(join(img_dir, 'logits.npy'))
    propabilities = softmax(logits)
    p = propabilities.max()

    # LIME default explanation
    results.append([])
    results_own_metric.append([])
    expl_default, target_class, attribution_map = load_expl_attr_map(join(img_dir, 'default'), image=img)
    compute_all_thresholds(results[-1],
                           results_own_metric[-1],
                           expl_default,
                           target_class,
                           attribution_map,
                           probability_original=p)
    images.append((img_name, classes[target_class]))

    # explanations with inpainting
    for method in inpaint_methods:
        inpaint_path = join(img_dir, method)
        for expand_n in sorted(listdir(inpaint_path)):
            compute_all_thresholds(results[-1],
                                   results_own_metric[-1],
                                   *load_expl_attr_map(join(inpaint_path, expand_n), image=img),
                                   probability_original=p)

save_results_df(results, path=join(RESULTS_PATH, 'saliency_metric.csv'))
save_results_df(results_own_metric, path=join(RESULTS_PATH, 'saliency_metric_own.csv'))
