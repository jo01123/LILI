from os import listdir, makedirs
from os.path import join
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from time import time
from tqdm import tqdm


from utils.models import (inception_v3_imagenet, DeepFill, load_lama, transform_lama_size,
                          batch_predict, lama_batch_predict, preprocess_inception_v3_no_crop)
from utils.explanations import explain_lime_default, explain_lime_inpaint, compute_gradients as compute_gradients_func
from utils.results_io import save_lime_explanation, dump_json

RESULTS_PATH = './lime_results/imagenet_test_images1000'
IMAGE_DIR = 'img/imagenet/test_images'
DEVICE = 'cuda'

class ExperimentSetup:
    def __init__(self, image_dir=IMAGE_DIR, 
                       results_path=RESULTS_PATH,
                       max_amount_images=100,
                       num_samples=1000,
                       n_pixel_expansions=[0,3,5,9],
                       n_explanations_per_image=1,
                       track_execution_times=False,
                       compute_gradients=False,
                       device=DEVICE,
                       seed=24,
                       verbosity=1):
        """
        image_dir: directory where the images to explain are stored
        results_path: directory where the explanations will be stored
        max_amount_images: maximum amount of images to explain (None for using all images of the folder)
        num_samples: number of perturbed images that will be sent to classification function
        n_pixel_expansions: list of the number of pixels by which the mask will be expanded
        n_explanations_per_image: number of explanations to generate per image and method (for stability experiments)
        compute_gradients: True to compute the gradients w.r.t. the input
        track_execution_times: whether to track the execution times of the explanations
        seed=24: 
        device: 'cuda' or 'cpu'
        """
        assert device == 'cpu' or torch.cuda.is_available()
        makedirs(results_path, exist_ok=True)
        self.verbosity = verbosity
        self.seed = seed
        self.device = device

        self.image_dir = image_dir
        self.results_path = results_path
        self.image_names = listdir(image_dir)
        rng = np.random.RandomState(seed)
        rng.shuffle(self.image_names)
        self.image_names = self.image_names[max_amount_images if isinstance(max_amount_images, slice) else slice(max_amount_images)]

        self.max_amount_images = max_amount_images
        self.num_samples = num_samples
        self.batch_size = 300
        self.explain_top_n = 1
        self.weight_perturbations = {'default':True, 'LaMa':True, 'DeepFill':True}
        self.n_pixel_expansions = n_pixel_expansions
        self.n_explanations_per_image = n_explanations_per_image

        self.track_execution_times = track_execution_times
        self.compute_gradients = compute_gradients
        self.gradient_layer = None # None for computing gradients w.r.t. input # model.Mixed_5c.branch_pool # #.Mixed_7c.branch_pool # .Mixed_7c.branch3x3dbl_3b

        # The model to explain
        self.classes, self.preprocess, self.model = inception_v3_imagenet(DEVICE) 
        # Inpainting models for explain_lime_inpaint
        self.lama = load_lama(DEVICE) 
        self.deepFill = DeepFill(DEVICE)  

        def slice_to_dict(s):
            if isinstance(self.max_amount_images, slice):
                return dict(start=s.start, stop=s.stop, step=s.step)
            return s
        self.metadata = dict(
            seed=self.seed,
            device=self.device,
            batch_size=self.batch_size,
            IMAGE_DIR=self.image_dir,
            image_names=self.image_names,
            MAX_AMOUNT_IMAGES=slice_to_dict(self.max_amount_images),
            NUM_SAMPLES=self.num_samples,
            N_PIXEL_EXPANSIONS=self.n_pixel_expansions,
            EXPLAIN_TOP_N=self.explain_top_n,
            N_EXPLANATIONS=self.n_explanations_per_image,
            gradient_layer=self.gradient_layer,
        )
        if self.track_execution_times:
            self.metadata['explanation_execution_times'] = {
                'default':[],
                'LaMa':{n:[] for n in self.n_pixel_expansions},
                'DeepFill':{n:[] for n in self.n_pixel_expansions}
            }

        
    def run(self, explainer=None):
        """
        explainer: dict with keys 'default', 'LaMa' and 'DeepFill' and the corresponding explainer objects,
                   or None for using a new explainer for each explanation 
        """
        try:
            for img_name in (tqdm(self.image_names) if self.verbosity else self.image_names):
                if self.verbosity > 1:
                    print('--------------------------------------------')
                    print(img_name)
                    print('--------------------------------------------')
                
                path, img = self.setup_image(img_name)

                # LIME default explanation
                if self.verbosity > 1: print('Explain default')
                self.generate_explanations(img, path, 'default', explain_lime_default, explainer=explainer['default'] if explainer else None)

                # Compute and save prediction logits and gradients w.r.t. gradient_layer
                if self.compute_gradients:
                    if self.verbosity > 1: print('Gradients')
                    img_incept_size = preprocess_inception_v3_no_crop(img) # , self.model.device
                    #logits, grad = compute_gradients_func(self.model, img_incept_size.unsqueeze(0), layer=self.gradient_layer, class_idx=max, return_aggregated=True)
                    logits, grad = compute_gradients_func(self.model, img_incept_size, layer=self.gradient_layer, class_idx=max, return_aggregated=True)
                    if self.gradient_layer:
                        grad = transforms.Resize(tuple(reversed(img_incept_size.size)))(grad.unsqueeze(0))[0]
                    np.save(join(path, 'gradients.npy'), grad.numpy(), allow_pickle=False)
                    np.save(join(path, 'logits.npy'), logits.numpy(), allow_pickle=False)
                
                # Explantions by inpainting
                if self.verbosity > 1: print('Explain by inpainting')
                for n_pixel_expansion in self.n_pixel_expansions:
                    def gen_expl(method_name, batch_inpaint):
                        self.generate_explanations(
                            img, path, method_name, explain_lime_inpaint,
                            explainer=explainer[method_name] if explainer else None,
                            subdir=f'expand{n_pixel_expansion}',
                            batch_inpaint=batch_inpaint, 
                            expand_mask_by=n_pixel_expansion
                        )

                    if self.verbosity > 2: print(f'{n_pixel_expansion=}: 1. LaMa,', end=' ')
                    gen_expl('LaMa', self.lama_batched)

                    if self.verbosity > 2: print('2. DeepFill')
                    gen_expl('DeepFill', self.deepfill_batched)
                
        except Exception as e:
            raise e
        finally:
            self.save_metadata()

    def generate_explanations(self, img, img_results_path, method_name, expl_func, explainer, subdir=None, **expl_kwargs):
        """
        expl_func: `explain_lime_default` or `explain_lime_inpaint`
        """
        path = join(img_results_path, method_name)
        if subdir: path = join(path, subdir)

        r = range(self.n_explanations_per_image)
        for i in (tqdm(r) if self.verbosity > 2 else r):
            if self.track_execution_times: 
                t = time()
            expl = expl_func(img, self.batch_predict_wrapped, 
                             self.explain_top_n, self.num_samples, 
                             weighted=self.weight_perturbations[method_name], 
                             batch_size=self.batch_size,
                             **expl_kwargs, 
                             seed=self.seed, 
                             explainer=explainer)
            if self.track_execution_times:
                t = time() - t
                l = self.metadata['explanation_execution_times'][method_name]
                if 'expand_mask_by' in expl_kwargs: l = l[expl_kwargs['expand_mask_by']]
                l.append(t)
            save_lime_explanation(expl, join(path, f'{i:0>3}') if self.n_explanations_per_image > 1 else path,
                                  save_image=False, save_segments=i==0 or explainer is None) # stability experiments compute same segments for all images (save only once)

    def save_metadata(self):
        dump_json(self.metadata, join(self.results_path, 'metadata.json'))
    
    def batch_predict_wrapped(self, batch):
        batch = preprocess_inception_v3_no_crop(batch, self.model.device) # .to(self.model.device)
        with torch.no_grad(): logits = self.model(batch)
        propabilities = torch.nn.functional.softmax(logits, dim=1)
        return propabilities.detach().cpu().numpy()

    def lama_batched(self, images, masks):
        return np.clip(lama_batch_predict(self.lama, images, masks)*255, 0, 255).astype('uint8')

    def deepfill_batched(self, images, masks):
        return self.deepFill(torch.FloatTensor(np.stack(images)).permute(0, 3, 1, 2),
                        torch.FloatTensor(np.stack(masks)).reshape(len(masks), 1, *masks[0].shape))

    def setup_image(self, img_name):
        path = join(self.results_path, img_name.replace('.JPEG', ''))
        makedirs(path, exist_ok=True)
        img = np.array(transform_lama_size(Image.open(join(self.image_dir, img_name)).convert('RGB')))
        Image.fromarray(img).save(join(path, 'image.png'))
        return path, img
