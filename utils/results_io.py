from os.path import join
from os import makedirs
import numpy as np
from PIL import Image
from json import load, dump

from .lime_original.lime_image import ImageExplanation

IMAGE_NAME = 'image.png'
SEGMENTS_PATH = 'segments.npy'
SAMPLES_PROBA_PATH = 'samples_proba.npy'
JSON_PATH = 'data.json'

def load_json(path):
    with open(path, 'r') as f:
        return load(f)

def dump_json(data, path):
    if not path.lower().endswith('.json'):
        path += '.json'
    with open(path, 'w') as f:
        dump(data, f)

def save_lime_explanation(explanation, path, save_image=True, save_segments=True):
    makedirs(path, exist_ok=True)
    if save_image: Image.fromarray(explanation.image).save(join(path, IMAGE_NAME))
    if save_segments: np.save(join(path, SEGMENTS_PATH), explanation.segments, allow_pickle=False)
    np.save(join(path, SAMPLES_PROBA_PATH), explanation.samples_proba, allow_pickle=False)
    def cast(d, map_values):
        return {int(k):map_values(d[k]) for k in d}
    data = dict(intercept=cast(explanation.intercept, float), 
                local_exp=cast(explanation.local_exp, 
                               lambda weights:list(map(lambda t : (int(t[0]), float(t[1])), weights))),
                local_pred=cast(explanation.local_pred, lambda p: list(map(float,p))),
                score=cast(explanation.score, float),
                top_labels=list(map(int, explanation.top_labels)))
    dump_json(data, join(path, JSON_PATH))


def load_lime_explanation(path, image=None):
    if image is None: 
        image = np.array(Image.open(join(path, IMAGE_NAME)))
    segments = np.load(join(path, SEGMENTS_PATH))
    samples_proba = np.load(join(path, SAMPLES_PROBA_PATH))
    data = load_json(join(path, JSON_PATH))
    def cast_int_key(d):
        return {int(k):d[k] for k in d}
    explanation = ImageExplanation(image, segments)
    explanation.intercept = cast_int_key(data['intercept']) # surrogate model intercept
    explanation.local_exp = cast_int_key(data['local_exp']) # surrogate model coefficients
    explanation.local_pred = cast_int_key(data['local_pred']) # the prediction of the explanation model on the original instance
    explanation.score = cast_int_key(data['score'])
    explanation.top_labels = data['top_labels']
    explanation.samples_proba = samples_proba
    return explanation

def load_explanations(path):
    img_names = list(filter(lambda p: isdir(join(path, p)) and not p.startswith('stability'), listdir(path)))
    metadata = load_json(join(path, 'metadata.json'))
    e = metadata['N_PIXEL_EXPANSIONS']
    explanations = {'default':[], 
                    'LaMa':{n:[] for n in e}, 
                    'DeepFill':{n:[] for n in e},
                    'logits':[], 
                    'gradients':[]}

    for img_name in img_names:
        img_dir = join(path, img_name)
        if not isdir(img_dir) or img_name.startswith('stability'): 
            continue
        img = Image.open(join(img_dir, 'image.png'))
        def load_expl(path):
            return load_lime_explanation(path, image=np.array(img))
        explanations['gradients'].append(np.load(join(img_dir, 'gradients.npy')))
        explanations['logits'].append(np.load(join(img_dir, 'logits.npy')))
        explanations['default'].append(load_expl(join(img_dir, 'default')))
        
        for n in sorted(metadata['N_PIXEL_EXPANSIONS']):
            expand_n = f'expand{n}'
            explanations['LaMa'][n].append(load_expl(join(img_dir, 'LaMa', expand_n)))
            explanations['DeepFill'][n].append(load_expl(join(img_dir, 'DeepFill', expand_n)))
        assert explanations['default'][-1].top_labels[0] == explanations['LaMa'][n][-1].top_labels[0] == explanations['DeepFill'][n][-1].top_labels[0]
    return explanations


def savefig(filepath, tight_layout=True, default_ending='.eps', endings=['.png', '.svg', '.eps']):
    is_eps = filepath.lower().split('.')[-1] == 'eps'
    if not any(filepath.lower().endswith(ending) for ending in endings):
        filepath += default_ending
        is_eps = default_ending.lower() == 'eps'
    if tight_layout: 
        plt.tight_layout()
        plt.savefig(filepath, dpi=240, transparent=not is_eps, bbox_inches='tight')
    else:
        plt.savefig(filepath, dpi=240, transparent=not is_eps)
    plt.show()