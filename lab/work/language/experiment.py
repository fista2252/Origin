"""Train, generate, and evaluate small standalone character language models."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 95
CONTEXT = 16
SUPPORT = 4096
QUERY = 65536
SOURCE = (98, 2852, 120)
TARGET = {"austen": (158, 1342), "carroll": (11, 12), "shelley": (84, 18247)}
MODEL_SPEC = {"context": CONTEXT, "vocab": VOCAB, "embedding": 24, "hidden": 160}
PUNCTUATION = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "--", "–": "-", "…": "..."}
)


class CharacterModel(nn.Module):
    def __init__(self, context: int, vocab: int, embedding: int, hidden: int):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocab, embedding)
        self.feature_layers = nn.Sequential(
            nn.Linear(context * embedding, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, vocab)

    def features(self, context):
        return self.feature_layers(self.embedding(context).flatten(1))

    def forward(self, context):
        return self.head(self.features(context))


def normalize(text):
    text = unicodedata.normalize("NFKD", text.translate(PUNCTUATION))
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"[^ -~]+", " ", text)
    return re.sub(r" +", " ", text)


def book(book_id: int, data: Path):
    path = data / f"{book_id}.txt"
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    if not path.exists():
        with urllib.request.urlopen(url, timeout=30) as response:
            path.write_bytes(response.read(2_000_000))
    raw = path.read_bytes()
    separated = re.search(
        r"(?ims)^\*\*\* START OF THE PROJECT GUTENBERG EBOOK[^\n]*\n"
        r"(.*?)^\*\*\* END OF THE PROJECT GUTENBERG EBOOK",
        raw.decode("utf-8-sig"),
    )
    if separated is None:
        raise ValueError(f"Missing Gutenberg content markers in {path}")
    text = normalize(separated[1]).strip()
    tokens = np.frombuffer(text.encode("ascii"), dtype=np.uint8).copy() - 32
    return tokens, {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "characters": len(tokens)}


def save_model(model, path):
    arrays = {
        name: value.detach().cpu().numpy()
        for name, value in model.state_dict().items()
    }
    np.savez(path, spec=json.dumps(MODEL_SPEC), **arrays)


def load_model(path, device):
    with np.load(path, allow_pickle=False) as artifact:
        model = CharacterModel(**json.loads(artifact["spec"].item()))
        model.load_state_dict(
            {name: torch.from_numpy(artifact[name]) for name in model.state_dict()}
        )
    return model.eval().to(device)


def examples(tokens, device):
    tokens = torch.tensor(tokens, dtype=torch.long, device=device)
    return tokens.unfold(0, CONTEXT + 1, 1).contiguous()


@torch.inference_mode()
def bpc(model, rows):
    total = 0.0
    for batch in rows.split(1024):
        total += F.cross_entropy(model(batch[:, :-1]), batch[:, -1], reduction="sum").item()
    return total / (len(rows) * math.log(2))


def train_source(source, path, device, steps):
    started = time.perf_counter()
    training = torch.cat([examples(sequence, device) for sequence in source])
    model = CharacterModel(**MODEL_SPEC).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0003)
    for step in range(steps):
        indices = torch.randint(training.shape[0], (256,), device=device)
        batch = training[indices]
        loss = F.cross_entropy(model(batch[:, :-1]), batch[:, -1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 400 == 0:
            print(f"Source step {step + 1}/{steps}, batch bpc {loss.item() / math.log(2):.3f}", flush=True)
    save_model(model, path)
    elapsed = time.perf_counter() - started
    return model.eval(), {"seconds": elapsed, "steps": steps, "sampled_targets": steps * 256}


@torch.inference_mode()
def head_statistics(model, rows):
    features = torch.cat([model.features(batch[:, :-1]) for batch in rows.split(1024)])
    probabilities = model.head(features).softmax(1).cpu().double()
    labels = F.one_hot(rows[:, -1].cpu(), VOCAB).double()
    features = features.cpu().double()
    features = torch.cat([features, torch.ones(len(features), 1, dtype=features.dtype)], dim=1)
    feature_covariance = features.T @ features / len(rows)
    class_fisher = probabilities.mean(0).diag() - probabilities.T @ probabilities / len(rows)
    gradient = features.T @ (labels - probabilities) / len(rows)
    feature_eigenvalues, feature_vectors = torch.linalg.eigh(feature_covariance)
    class_eigenvalues, class_vectors = torch.linalg.eigh(class_fisher)
    baseline_curvature = feature_eigenvalues.clamp_min(0)[:, None] * class_eigenvalues.clamp_min(0)
    gradient = feature_vectors.T @ gradient @ class_vectors
    return feature_vectors, class_vectors, baseline_curvature, gradient


@torch.inference_mode()
def generated_model(source, stats, damping):
    feature_vectors, class_vectors, baseline_curvature, gradient = stats
    update = feature_vectors @ (gradient / (baseline_curvature + damping)) @ class_vectors.T
    model = copy.deepcopy(source)
    model.head.weight.add_(update[:-1].T.to(model.head.weight))
    model.head.bias.add_(update[-1].to(model.head.bias))
    return model


def train_adam(source, train, validation, lr, epochs, head_only, seed):
    model = copy.deepcopy(source)
    model.requires_grad_(True)
    if head_only:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    scores = {}
    for epoch in range(1, max(epochs) + 1):
        indices = torch.randperm(len(train), generator=rng).to(train.device)
        for batch in train[indices].split(256):
            loss = F.cross_entropy(model(batch[:, :-1]), batch[:, -1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if validation is not None and epoch in epochs:
            scores[epoch] = bpc(model, validation)
    return model, scores


def adaptation(source, full, method, seed, damping_grid=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)):
    start = time.perf_counter()
    # Drop the first context-width rows to keep the support validation text disjoint.
    train = full[:len(full) * 3 // 4 - CONTEXT]
    validation = full[len(full) * 3 // 4:]
    if method == "generated":
        stats = head_statistics(source, train)
        selected = min(damping_grid, key=lambda damping: bpc(generated_model(source, stats, damping), validation))
        selection = {"damping": selected}
    else:
        epochs = (1, 2, 4, 8, 16)
        trials = []
        for lr in (0.0003, 0.001, 0.003):
            _, scores = train_adam(source, train, validation, lr, epochs, method == "head_adam", seed)
            trials.extend((score, lr, epoch) for epoch, score in scores.items())
        _, lr, epoch = min(trials)
        selection = {"lr": lr, "epochs": epoch}
    selection_seconds = time.perf_counter() - start
    if method == "generated":
        result = generated_model(source, head_statistics(source, full), selection["damping"])
    else:
        result, _ = train_adam(source, full, None, selection["lr"], (selection["epochs"],), method == "head_adam", seed)
    if full.is_cuda:
        torch.cuda.synchronize(full.device)
    return result, dict(
        selection,
        selection_seconds=selection_seconds,
        refit_seconds=time.perf_counter() - start - selection_seconds,
    )


def ngram_keys(tokens, context):
    endings = np.arange(CONTEXT, len(tokens))
    response = tokens[endings]
    keys = [np.zeros(len(endings), dtype=np.int64)]
    for depth in range(1, context + 1):
        keys.append(keys[-1] + (VOCAB ** (depth - 1)) * tokens[endings - depth].astype(np.int64))
    return keys, response


def ngram_counts(sequences, depth=4):
    all_keys = [ngram_keys(sequence, depth) for sequence in sequences]
    tables = []
    for order in range(depth + 1):
        width = np.concatenate([keys[order] for keys, _ in all_keys])
        outcomes = np.concatenate([keys[order] * VOCAB + response for keys, response in all_keys])
        tables.append((np.unique(width, return_counts=True), np.unique(outcomes, return_counts=True)))
    return tables


def lookup(table, keys):
    values, counts = table
    index = np.minimum(np.searchsorted(values, keys), len(values) - 1)
    return np.where(values[index] == keys, counts[index], 0)


def ngram_bpc(tokens, source, support, source_scale):
    context = len(support) - 1
    width, response = ngram_keys(tokens, context)
    prediction = np.full(len(response), 1 / VOCAB)
    for order in range(context + 1):
        outcomes = width[order] * VOCAB + response
        denominators = lookup(support[order][0], width[order]).astype(np.float64)
        numerators = lookup(support[order][1], outcomes).astype(np.float64)
        if source_scale:
            denominators += source_scale * lookup(source[order][0], width[order])
            numerators += source_scale * lookup(source[order][1], outcomes)
        smooth = 4
        prediction = (numerators + smooth * prediction) / (denominators + smooth)
    return float(-np.log2(prediction).mean())


def query_slice(tokens):
    start = (len(tokens) - QUERY) // 2
    return tokens[start:start + QUERY + CONTEXT], start


def support_slice(tokens):
    start = len(tokens) // 8
    return tokens[start:start + SUPPORT + CONTEXT], start


def run(args, device):
    args.data.mkdir(parents=True, exist_ok=True)
    args.result.mkdir(parents=True, exist_ok=True)
    base_path = args.result / "source.npz"
    source_books = {book_id: book(book_id, args.data) for book_id in SOURCE}
    source_tokens = [tokens for tokens, _ in source_books.values()]
    if args.reuse_source:
        source = load_model(base_path, device)
        source_record = json.loads((args.result / "source.json").read_text(encoding="utf-8"))
    else:
        source, source_record = train_source(source_tokens, base_path, device, args.steps)
        source_record["books"] = {book_id: meta for book_id, (_, meta) in source_books.items()}
        source_record["device"] = str(device)
        (args.result / "source.json").write_text(json.dumps(source_record, indent=2), encoding="utf-8")
    if args.train_only:
        return
    start = time.perf_counter()
    source_ngrams = ngram_counts(source_tokens)
    ngram_setup = time.perf_counter() - start
    record = {
        "source_model": source_record,
        "device": str(device),
        "seed": args.seed,
        "parameters": sum(weight.numel() for weight in source.parameters()),
        "neural_artifact_bytes": base_path.stat().st_size,
        "context": CONTEXT,
        "ngram": {
            "source_setup_seconds": ngram_setup,
            "source_lookup_array_bytes": sum(
                keys.nbytes + counts.nbytes for group in source_ngrams for keys, counts in group
            ),
        },
        "tasks": {},
    }
    for name, (support_id, query_id) in TARGET.items():
        if args.target and name != args.target:
            continue
        support_tokens, support_meta = book(support_id, args.data)
        query_tokens, query_meta = book(query_id, args.data)
        support_tokens, support_start = support_slice(support_tokens)
        query_tokens, query_start = query_slice(query_tokens)
        support = examples(support_tokens, device)
        query = examples(query_tokens, device)
        assert len(support) == SUPPORT and len(query) == QUERY
        base = bpc(source, query)
        task = {
            "support_book": {"id": support_id, "offset": support_start, **support_meta},
            "query_book": {"id": query_id, "offset": query_start, **query_meta},
            "support_characters": len(support),
            "query_characters": len(query),
            "source_bpc": base,
        }
        for method in ("generated", "head_adam", "full_adam"):
            adapted, configuration = adaptation(source, support, method, args.seed)
            if method == "generated":
                path = args.result / f"{name}.npz"
                save_model(adapted, path)
                reloaded = load_model(path, device)
                with torch.inference_mode():
                    torch.testing.assert_close(reloaded(query[:128, :-1]), adapted(query[:128, :-1]), rtol=0, atol=0)
                adapted = reloaded
                configuration["reloaded_logits_exact"] = True
                configuration["artifact_bytes"] = path.stat().st_size
            configuration["query_bpc"] = bpc(adapted, query)
            task[method] = configuration
        start = time.perf_counter()
        prefix = support_tokens[:len(support) * 3 // 4]
        suffix = support_tokens[len(support) * 3 // 4:]
        support_train_ngrams = ngram_counts([prefix])
        scale = min(
            (0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
            key=lambda weight: ngram_bpc(suffix, source_ngrams, support_train_ngrams, weight),
        )
        selection_seconds = time.perf_counter() - start
        start = time.perf_counter()
        support_ngrams = ngram_counts([support_tokens])
        task["ngram"] = {
            "order": 5,
            "selection_seconds": selection_seconds,
            "refit_seconds": time.perf_counter() - start,
            "source_scale": scale,
            "support_lookup_array_bytes": sum(
                keys.nbytes + counts.nbytes for group in support_ngrams for keys, counts in group
            ),
            "query_bpc": ngram_bpc(query_tokens, source_ngrams, support_ngrams, scale),
            "support_only_query_bpc": ngram_bpc(query_tokens, source_ngrams, support_ngrams, 0.0),
        }
        record["tasks"][name] = task
        print(name, {method: round(task[method]["query_bpc"], 4) for method in ("generated", "head_adam", "full_adam", "ngram")}, f"source {base:.4f}", flush=True)
        (args.result / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


@torch.inference_mode()
def predict(model, prompt, steps):
    normalized = normalize(prompt)
    context = normalized.rjust(CONTEXT)[-CONTEXT:]
    if steps == 0:
        tokens = torch.tensor([[ord(c) - 32 for c in context]])
        indices = model(tokens).softmax(1)[0].topk(5)
        print(json.dumps({chr(index.item() + 32): value.item() for value, index in zip(*indices)}))
        return
    generator = torch.Generator().manual_seed(1)
    for _ in range(steps):
        tokens = torch.tensor([[ord(c) - 32 for c in context[-CONTEXT:]]])
        next_sample = torch.multinomial(model(tokens).softmax(1)[0], 1, generator=generator)
        context += chr(next_sample.item() + 32)
    print(normalized + context[-steps:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--result", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=8675309)
    parser.add_argument("--target", choices=tuple(TARGET))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--reuse-source", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--prompt", default="At the edge of the")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.predict:
        predict(load_model(args.predict, "cpu"), args.prompt, args.sample)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        run(args, device)


if __name__ == "__main__":
    main()
