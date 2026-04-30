from os import listdir, makedirs
from os.path import join
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from utils.lime_original.lime_image import LimeImageExplainer
from utils.explanations import explain_lime_default, explain_lime_inpaint
from utils.results_io import save_lime_explanation, load_lime_explanation, savefig, dump_json

######################
# Stability experiments with constant superpixels and only varying masking
######################
from utils.experiment_setup import ExperimentSetup, RESULTS_PATH
setup = ExperimentSetup(results_path=join(RESULTS_PATH, 'stability'),
                        max_amount_images=slice(100, 200),
                        n_pixel_expansions=[5],
                        n_explanations_per_image=10 # The number of explanations to compare stability
                        )

expl_default = LimeImageExplainer(random_state=setup.seed)
expl_lama = LimeImageExplainer(random_state=setup.seed)
expl_deepfill = LimeImageExplainer(random_state=setup.seed)

setup.run(explainer=dict(default=expl_default, LaMa=expl_lama, DeepFill=expl_deepfill))
