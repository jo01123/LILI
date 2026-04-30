import numpy as np

from .lime_original.lime_image import LimeImageExplainer
from .masking import expand_mask

def __get_explainer(explainer, weight_if_new_instance, seed):
    kernel = None if weight_if_new_instance else lambda d, kernel_width: np.ones_like(d) # None for default kernel, constant weight for no weighting
    if explainer is None: explainer = LimeImageExplainer(kernel=kernel, random_state=seed)
    return explainer

def explain_lime_default(img, classifier_fn, top_labels, num_samples, weighted, batch_size, seed=42, explainer=None):
    """
    img: the image to explain
    classifier_fn: batch predict function of the classifier to explain: 
                   maps NumPy arrays (batch_size, height, width, 3) to class probabilities
    num_samples: number of images (perturbed samples) that will be sent to classification function
    top_labels: provide explanations for the top N classes (by top probability)
    weighted:bool if the perturbed samples should be weighted based in proximity to the original image
    seed: the random state (deterministic for explainer=None)
    explainer=None: LimeImageExplainer the explainer to use or None if a new explainer should be instanciated. 
                    Note: the explanations differ if an explainer is used multiple times. 
    """
    explainer = __get_explainer(explainer, weighted, seed)    
    explanation = explainer.explain_instance(img, 
                                             classifier_fn, # classification function
                                             top_labels=top_labels,
                                             num_samples=num_samples, 
                                             batch_size=batch_size,
                                             random_seed=seed,
                                             progress_bar=False)
    return explanation

def explain_lime_inpaint(img, classifier_fn, top_labels, num_samples, weighted, batch_size, batch_inpaint, expand_mask_by, seed=42, explainer=None, replacement_img=None):
    """
    img:                the image to explain
    classifier_fn:      batch predict function of the classifier to explain: 
                        Maps NumPy arrays (batch_size, height, width, 3) to class probabilities
    num_samples:        number of images (perturbed samples) that will be sent to classification function
    top_labels:         provide explanations for the top N classes (by top probability)
    weighted:bool       if the perturbed samples should be weighted based in proximity to the original image
    batch_inpaint:      inpainting function to draw perturbed samples from:
                        Maps `images` and `masks` (lists of NumPy arrays) to a batch of inpainted NumPy images 
    expand_mask_by:     the number of pixels the masked image parts should be expanded before inpainting
    seed:               the random state (deterministic for explainer=None)
    explainer=None:     LimeImageExplainer the explainer to use or None if a new explainer should be instanciated. 
                        Note: the explanations differ if an explainer is used multiple times. 
    replacement_img=None: if batch_inpaint is None and replacement_img given, this is a static  alternative to inpainting
                    
    """
    explainer = __get_explainer(explainer, weighted, seed)

    def generate_perturbations_batched(masks):
        return batch_inpaint([img]*len(masks), masks)

    return explainer.explain_instance(img, classifier_fn,
                                      perturbation_fn_batched=generate_perturbations_batched 
                                                              if replacement_img is None else None,
                                      expand_mask_by=expand_mask_by,
                                      fudged_image=replacement_img,
                                      top_labels=top_labels, 
                                      num_samples=num_samples,
                                      batch_size=batch_size,
                                      random_seed=seed,
                                      progress_bar=False) 


def compute_gradients(model, img, layer=None, class_idx=max, return_aggregated=True):
    """
    Params:
        img:torch.FloatTensor()
            the preprocessed image of shape (3, height, width)
        layer=None:
            if None computes the gradients with respect to the input,
            else computes the gradients w.r.t the output of the specified layer
        class_idx=max:
            if class_idx=max the gradients of the top-1 output logit is computed,
            else it has to be an index of a class for which to compute the gradients
        return_aggregated=True:
            if True the result is aggregated by taking the element-wise L2 norm across 
                all feature maps (channels). A tensor of shape (height, width) is returned.
            if False the gradients of all channels are returned, 
                a tensor of shape (height, width) is returned.
    """
    if layer is not None:
        gradients = None
        def hook(module, grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0].detach()    
        gradient_handle = layer.register_full_backward_hook(hook)

    input_batch = img.unsqueeze(0).to(model.device)
    input_batch.requires_grad = True
    logits = model(input_batch)[0]
    logit = logits.max() if class_idx is max else logits[class_idx]
    logit.backward()

    if layer is None:
        gradients = input_batch.grad
    else: 
        gradient_handle.remove()
    gradients = gradients[0] # single elem batch
    gradients = gradients.norm(dim=0) if return_aggregated else gradients
    return logits.detach().cpu(), gradients.detach().cpu()

