# English → Hindi translation

[Baseline](train.py) · [Exploratory notebook](experiment.ipynb) · [Project index](../)

The notebook explores a sequence-to-sequence Transformer, tokenization and beam search. The standalone baseline uses PyTorch's built-in Transformer and Unicode characters so the training loop can run without external language models.

## Run the CPU check

From this directory on Linux with Python 3.11 or 3.12, run the following.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python train.py
```

The script performs one optimizer step on three inline pairs and checks that changing a future target token leaves earlier predictions unchanged.

## Train on parallel text

Place UTF-8 `train.csv` and `val.csv` under `data/`. Use two columns in English, Hindi order with no header. Quote fields containing commas. Each field must contain 1–126 characters after trimming. Keep the validation examples separate from training.

```csv
hello,नमस्ते
thank you,धन्यवाद
water,पानी
```

```bash
python train.py --data data
```

This runs one epoch and reports validation cross-entropy per non-padding target token, including the end marker. The script saves the model state and character mapping to `artifacts/translator.pt`. Unseen validation characters map to an unknown token.

```mermaid
flowchart LR
  A[English IDs] --> B[Encoder]
  B --> C[Masked decoder]
  D[Shifted Hindi IDs] --> C
  C --> E[Next token logits] --> F[Cross entropy]
```

<details>
<summary>Differences from the notebook</summary>

The notebook uses legacy torchtext fields, spaCy, Indic NLP and a local `transformer.py` that is absent from the repository. Its beam search is exploratory. The smaller baseline uses two encoder and two decoder layers with four heads and learned positions. It trains with teacher forcing and has no translation-serving endpoint. A quality study would require a separate test corpus, decoded sentences and a stated evaluation method.

</details>
