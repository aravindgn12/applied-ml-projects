"""Small character-level translation baseline with explicit causal and padding masks."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

PAD, START, END, UNKNOWN = range(4)
LIMIT = 128
EXAMPLES = [("hello", "नमस्ते"), ("thank you", "धन्यवाद"), ("water", "पानी")]


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        pairs = []
        for line, row in enumerate(csv.reader(source), 1):
            if len(row) != 2 or any(not s.strip() or len(s) > LIMIT - 2 for s in row):
                raise ValueError(f"Expected two nonempty fields of at most 126 characters on row {line}")
            pairs.append(tuple(s.strip() for s in row))
    if not pairs:
        raise ValueError("Empty corpus")
    return pairs


def vocabulary(pairs):
    chars = sorted({c for pair in pairs for sentence in pair for c in sentence})
    return {char: index for index, char in enumerate(chars, 4)}


def encode(sentences, vocab):
    rows = [torch.tensor([START, *(vocab.get(c, UNKNOWN) for c in line), END]) for line in sentences]
    return pad_sequence(rows, batch_first=True, padding_value=PAD)


class Translator(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 64, padding_idx=PAD)
        self.position = nn.Embedding(LIMIT, 64)
        self.transformer = nn.Transformer(64, 4, 2, 2, 128, batch_first=True)
        self.output = nn.Linear(64, size)

    def embed(self, ids):
        return self.embedding(ids) + self.position(torch.arange(ids.size(1), device=ids.device))

    def forward(self, source, target):
        n = target.size(1)
        causal = torch.ones(n, n, dtype=torch.bool, device=target.device).triu(1)
        hidden = self.transformer(
            self.embed(source), self.embed(target), tgt_mask=causal,
            src_key_padding_mask=source.eq(PAD), memory_key_padding_mask=source.eq(PAD),
            tgt_key_padding_mask=target.eq(PAD))
        return self.output(hidden)


def epoch(model, pairs, vocab, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    for i in range(0, len(pairs), 16):
        source, target = (encode(column, vocab) for column in zip(*pairs[i:i + 16]))
        labels = target[:, 1:]
        logits = model(source, target[:, :-1])
        loss = loss_fn(logits.transpose(1, 2), labels)
        tokens = labels.ne(PAD).sum().item()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        if optimizer is not None:
            optimizer.zero_grad()
            (loss / tokens).backward()
            optimizer.step()
        count += tokens
        total += loss.item()
    return total / count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Directory with train.csv and val.csv")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(2)
    train = read_pairs(args.data / "train.csv") if args.data else EXAMPLES
    vocab = vocabulary(train)
    model = Translator(len(vocab) + 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    epoch(model, train, vocab, optimizer)
    with torch.no_grad():
        if args.data:
            print("Validation loss per character", epoch(model, read_pairs(args.data / "val.csv"), vocab))
            Path("artifacts").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "vocabulary": vocab}, "artifacts/translator.pt")
        else:
            model.eval()
            source = encode(["hello"], vocab)
            target = encode(["पानी"], vocab)
            original = model(source, target)
            target[0, -1] = UNKNOWN
            torch.testing.assert_close(original[:, :-1], model(source, target)[:, :-1])
            print("Toy update and decoder mask check passed")
