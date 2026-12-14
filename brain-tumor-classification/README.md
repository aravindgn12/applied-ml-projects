# Brain tumor classification

[Baseline](train.py) · [Exploratory notebook](experiment.ipynb) · [Project index](../)

The notebook explores glioma, meningioma, no tumor and pituitary image labels. It uses EfficientNetB3, a dense classification head, checkpointing and evaluation plots. The standalone script uses a smaller head to demonstrate the data and training interfaces.

**Educational use only.** This project has no clinical validation. Never use its output for diagnosis or treatment.

## Run the CPU check

From this directory on Linux x86-64 with Python 3.11 or 3.12, run the following.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

The check uses random weights and one synthetic RGB image. It verifies an output shape of `(1, 4)` and a probability sum of one. It requires no patient images or model download.

## Train on your own dataset

Use permissioned, de-identified images. Split by patient before organizing images so that related scans cannot appear on both sides. Supply four identically named class folders in both splits, each with at least one JPEG or PNG.

```text
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Validation/
    └── (same four directories)
```

Run `python train.py --data data`. Keras downloads ImageNet weights on first use. Images are resized to 300 × 300. EfficientNet applies its own scaling. The script trains a dropout and softmax head for one epoch, then writes `artifacts/classifier.keras` and `artifacts/classes.json`. Use the saved alphabetical label order to interpret scores.

```mermaid
flowchart LR
  A[RGB 300 x 300] --> B[Frozen EfficientNetB3] --> C[Global average pooling] --> D[Dropout] --> E[Softmax]
```

<details>
<summary>Research limits and original dependencies</summary>

The notebook refers to `aipilot` helpers and a local `preprocess` module that are absent from this repository. Its Grad-CAM example also refers to a different convolutional layer and image size. Inspect those cells before reuse. The baseline omits Grad-CAM and uses separate training and validation folders. Evaluate on a held-out patient cohort with per-class recall, precision and a confusion matrix before drawing conclusions.

</details>
