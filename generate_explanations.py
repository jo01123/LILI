from os import listdir, makedirs
from os.path import join
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from time import time
from tqdm import tqdm


from utils.models import (inception_v3_imagenet, DeepFill, load_lama, 
                          batch_predict, lama_batch_predict, 
                          preprocess_inception_v3_no_crop)
from utils.explanations import explain_lime_default, explain_lime_inpaint, compute_gradients
from utils.results_io import save_lime_explanation, dump_json

################################################
# Configs
################################################
from utils.experiment_setup import ExperimentSetup

setup = ExperimentSetup(track_execution_times=True, compute_gradients=True)
setup.run()
