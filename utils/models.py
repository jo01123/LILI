import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
from simple_lama_inpainting import SimpleLama
from simple_lama_inpainting.utils.util import prepare_img_and_mask

from utils.generative_inpainting_pytorch.utils.tools import get_config
from utils.generative_inpainting_pytorch.trainer import Trainer


def lama(device): 
    return SimpleLama(torch.device(device))
load_lama = lama

def load_imagenet_classes():
    # Download txt from https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
    with open('imagenet_classes.txt') as f:  
        return [line.strip() for line in f.readlines()]

def inception_v3_imagenet(device):
    classes = load_imagenet_classes()
    weights = models.Inception_V3_Weights.IMAGENET1K_V1
    model = models.inception_v3(weights=weights)
    model.device = torch.device(device)
    model.to(model.device)
    model.eval()
    preprocess = weights.transforms()
    return classes, preprocess, model

def lama_batch_predict(lama, images, masks):
    """
    Makes use of the internal workings of the SimpleLama implementation 
    to enable batch predictions.
    Params:
        lama:SimpleLama
            the LaMa model as given by the SimpleLama implementation
        images: 
            - an interable of 3 channel images as  NumPy arrays in [0,255]
            - or a single 3 channel image as NumPy array in [0,255]
        masks:
            - an interable of binary masks as NumPy array
    Returns a NumPy float array in [0,1] of shape (batch_size, height, width, 3)
    """
    if isinstance(images, np.ndarray) and images.ndim == 3:
        images = [images]*len(masks)
    img_batch = torch.FloatTensor(np.stack(images)).permute(0, 3, 1, 2).to(lama.device) / 255
    s = list(img_batch.shape)
    s[1] = 1
    mask_batch = torch.FloatTensor(np.stack(masks).reshape(*s)).to(lama.device)
    mask_batch = (mask_batch > 0) * 1
    with torch.inference_mode():
        inpainted = lama.model(img_batch, mask_batch)
    return inpainted.permute(0, 2, 3, 1).detach().cpu().numpy()

class DeepFill:
    def __init__(self, device):
        config = get_config('utils/generative_inpainting_pytorch/configs/config.yaml')
        self.device = torch.device(device)
        config['cuda'] = device == 'cuda'
        def load_weights(path, device):
            model_weights = torch.load(path)
            return {
                k: v.to(self.device)
                for k, v in model_weights.items()
            }
        weight_path = 'utils/generative_inpainting_pytorch/torch_model.p'
        model = Trainer(config)
        model.load_state_dict(load_weights(weight_path, self.device), strict=False)
        model.eval()
        self.model = model

    def __call__(self, batch_imgs, batch_masks):
        """
        batch_imgs:  torch.FloatTensor of shape (batch_size, 3, height, width)
                     Values in range 0-255.
        batch_masks: torch.FloatTensor of shape (batch_size, 1, height, width),
                     Values in {0, 1} with 1 for masked/inpainting area.

        returns a NumPy array of inpainted images of shape 
        (batch_size, height, width, 3)
        """
        batch_imgs = batch_imgs.to(self.device)
        batch_masks = batch_masks.to(self.device)
        x = (batch_imgs / 127.5 - 1) * (1 - batch_masks)
        with torch.no_grad():
            _, result, _ = self.model.netG(x, batch_masks)
        return self.__class__.postprocess(batch_imgs, batch_masks, result)

    def postprocess(imgs, masks, inpaints):
        inpaints = (inpaints + 1) * 127.5
        x = (1 - masks) * imgs + masks * inpaints
        return torch.clip(x , 0, 255).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)


def preprocess_inception_v3_no_crop(batch, device=None):
    if isinstance(batch, Image.Image):
        batch = torch.FloatTensor(np.array(batch)/255).permute(2, 0, 1)
    elif 'int' in str(batch.dtype):
        batch = batch / 255
    if isinstance(batch, np.ndarray):
        batch = torch.FloatTensor(batch).permute(*((0, 3, 1, 2) if batch.ndim == 4 else (2, 0, 1)))
    if device is not None:
        batch = batch.to(device)
    return transforms.Compose([
        transforms.Resize([299]), # preprocess.crop_size (preprocess.resize_size)
        transforms.CenterCrop([299]), # preprocess.crop_size 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # preprocess.mean, preprocess.std
    ])(batch)  

def transform_lama_size(img):
    # For the Lama inpainting we need a size that is a multiple of 8
    # we take the next multiple of 8 that is greater than or equal to 299, which is the size used for the InceptionV3 model
    size = int(np.ceil(299 / 8) * 8)
    return np.array(transforms.Compose([
            transforms.Resize(size), 
            transforms.CenterCrop(size)
    ])(img))

def batch_predict(batch, model, preprocess):
    batch = torch.stack([preprocess(Image.fromarray(img) if isinstance(img, np.ndarray) else img) for img in batch], dim=0)
    batch = batch.to(model.device)
    with torch.no_grad(): logits = model(batch)
    propabilities = torch.nn.functional.softmax(logits, dim=1)
    return propabilities.detach().cpu().numpy()


def predict(img, preprocess, model):
    if isinstance(img, str):
        img = Image.open(img)
    batch = torch.unsqueeze(preprocess(img), 0)
    with torch.no_grad(): output = model(batch)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    return probabilities
