![Vision & Language · Image classification   /   English to Hindi translation](docs/header.svg)

![Python](https://img.shields.io/badge/Python-1354a8?style=flat-square) ![TensorFlow](https://img.shields.io/badge/TensorFlow-076880?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-623bac?style=flat-square) ![Jupyter](https://img.shields.io/badge/Jupyter-1354a8?style=flat-square)

# Machine learning projects

Two experiments, each with a self-contained Python baseline and an exploratory notebook. Start with the baseline to check the model on CPU without downloading a dataset.

| Project | Design decision | Explore |
| --- | --- | --- |
| [Brain tumor classification](brain-tumor-classification/) | Freeze an EfficientNetB3 backbone and train a four-class head. Preserve the class order alongside the model. | [Model](brain-tumor-classification/train.py) · [Notebook](brain-tumor-classification/experiment.ipynb) |
| [English → Hindi](english-hindi-translation/) | Use a causal decoder and ignore padding when computing loss. Build the character vocabulary from the training split. | [Model](english-hindi-translation/train.py) · [Notebook](english-hindi-translation/experiment.ipynb) |

```mermaid
flowchart LR
  A[RGB images] --> B[EfficientNetB3] --> C[Four class scores]
  D[Parallel sentences] --> E[Character IDs] --> F[Transformer] --> G[Next character scores]
```

<details>
<summary>How to interpret the checks</summary>

The [workflow](.github/workflows/verify.yml) validates notebook structure and executes the synthetic examples. These checks cover shapes, probability normalization, a training step and decoder masking. They do not measure clinical performance or translation quality. There are no bundled datasets or trained weights.

Notebook outputs have been cleared to keep local paths, historical predictions and image samples out of the rendered projects. The original commits remain available in Git. The standalone scripts use simpler dependencies and different training configurations from the experiments.

</details>
