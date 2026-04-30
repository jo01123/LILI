# LILI

Code related to **Inpainting Insights: Elevating Visual XAI with Photorealistic Perturbations**.

<img src="example_explanations.png" style="background-color:white; max-width:600px;">
<!--![](example_explanations.png)-->

## Setup

Create a new virtual environment (e.g., https://docs.python.org/3/tutorial/venv.html)
```
python -m venv .venv
```

After activating the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Unix or MacOS), install the required packages. 
```
pip install -r requirements.txt
```

To use GPU, ensure that PyTorch is configured accordingly. 


## Running experiments

Shared configurations for the experiment setups can be specified in `utils./experiment_setup`.

* The stability experiments can be further configured and executed using `stability_experiments.py` module.
* The main experiments can be further configured and executed using `generate_explanations.py`.
* The reproducted experiments from https://github.com/m-chaves/LIME can be executed using `deterministic_replacements.py`.

Once the explanations are generated (`generate_explanations.py`), we can compute the saliency metric scores by executing `compute_saliency_metric.py`.


## Evaluation und visualization of results

All the tables and figures are generated using the notebooks `examples-and-figures.ipynb` and `evaluation.ipynb`.
