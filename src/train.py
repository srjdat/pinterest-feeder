"""Train, evaluate, and score Pinterest Feeder models with frozen CLIP features."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

from model import PinterestFeeder


CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
RUNS = Path("training/runs")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def make_split(rows):
    names = sorted(row["image_filename"] for row in rows)
    random.Random(42).shuffle(names)
    historical = json.loads(Path("previous_validation_filenames.json").read_text())
    # Freeze the original 600-image split even when additional images are installed.
    split_path = RUNS / "fixed_split.json"
    if split_path.exists():
        saved = json.loads(split_path.read_text())
        validation = saved["validation"]
        assert historical == saved["historical"]
        assert set(saved["baseline_images"]).issubset(names)
    else:
        assert len(names) == 600
        validation = names[480:]
        saved = {
            "baseline_images": sorted(names),
            "validation": validation,
            "historical": historical,
        }
        write_json(split_path, saved)
    reserved = set(validation) | set(historical)
    assert reserved.issubset(names)
    training = sorted(set(names) - reserved)
    return {"train": training, "validation": validation, "historical": historical}


@torch.no_grad()
def extract(args):
    RUNS.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("data.json").read_text())
    names = [row["image_filename"] for row in rows]
    actual = [
        str(path) for path in Path("data").iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    assert len(names) == len(set(names)) and names == actual
    for row in rows:
        assert len(row["queries"]) == len(set(row["queries"])) == len(row["label"]) == 7
        assert all(isinstance(query, str) and query.strip() for query in row["queries"])
        assert row["label"] == [1, 1, 1, 0, 0, 0, 0]
    split = make_split(rows)
    hashes = {name: sha256(Path(name)) for name in names}
    assert len(set(hashes.values())) == len(hashes)
    dataset_hash = sha256(Path("data.json"))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Extracting {len(rows)} images on {device}; split sizes: "
          f"{ {key: len(value) for key, value in split.items()} }", flush=True)
    processor = CLIPProcessor.from_pretrained(
        CLIP_ID, revision=CLIP_REVISION, local_files_only=True
    )
    preprocessing = {
        "image": processor.image_processor.to_dict(),
        "tokenizer": str(processor.tokenizer),
    }
    cache_key = hashlib.sha256(json.dumps({
        "model": CLIP_ID, "revision": CLIP_REVISION,
        "preprocessing": preprocessing, "dtype": "float32",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    }, sort_keys=True, default=str).encode()).hexdigest()
    cache_path = RUNS / f"clip_features_{cache_key[:16]}.pt"
    cache = (
        torch.load(cache_path, map_location="cpu", weights_only=True)
        if cache_path.exists() else {"images": {}, "texts": {}}
    )
    image_features, text_features = cache["images"], cache["texts"]
    missing_images = [name for name in names if hashes[name] not in image_features]
    queries = sorted({query for row in rows for query in row["queries"]})
    missing_queries = [query for query in queries if query not in text_features]
    print(f"Cache misses: {len(missing_images)} images, {len(missing_queries)} texts", flush=True)
    if missing_images or missing_queries:
        model = CLIPModel.from_pretrained(
            CLIP_ID, revision=CLIP_REVISION, local_files_only=True
        ).to(device).eval()
    for count, batch in enumerate(chunks(missing_images, args.image_batch)):
        images = []
        for name in batch:
            with Image.open(name) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        features = model.get_image_features(**inputs).pooler_output.cpu().clone()
        if count == 0:
            single = model.get_image_features(pixel_values=inputs["pixel_values"][:1]).pooler_output.cpu()
            torch.testing.assert_close(single, features[:1], atol=1e-4, rtol=1e-3)
        for name, feature in zip(batch, features):
            image_features[hashes[name]] = feature.clone()
        if count % 5 == 0:
            print(f"Images: {min((count + 1) * args.image_batch, len(missing_images))}/{len(missing_images)}", flush=True)
    for count, batch in enumerate(chunks(missing_queries, args.text_batch)):
        inputs = processor(text=batch, padding=True, return_tensors="pt").to(device)
        assert inputs.input_ids.shape[1] <= model.config.text_config.max_position_embeddings
        features = model.get_text_features(**inputs).pooler_output.cpu().clone()
        if count == 0:
            single_inputs = processor(text=batch[0], return_tensors="pt").to(device)
            single = model.get_text_features(**single_inputs).pooler_output.cpu()
            torch.testing.assert_close(single, features[:1], atol=1e-4, rtol=1e-3)
        for query, feature in zip(batch, features):
            text_features[query] = feature.clone()
        if count % 10 == 0:
            print(f"Texts: {min((count + 1) * args.text_batch, len(missing_queries))}/{len(missing_queries)}", flush=True)
    for feature in list(image_features.values()) + list(text_features.values()):
        assert feature.shape == (512,) and feature.dtype == torch.float32
        assert torch.isfinite(feature).all() and not feature.requires_grad
    temporary = cache_path.with_suffix(".tmp")
    torch.save(cache, temporary)
    temporary.replace(cache_path)
    pairs = [
        {"image_filename": row["image_filename"], "category": row["category"],
         "query": query, "label": label}
        for row in rows for query, label in zip(row["queries"], row["label"])
    ]
    features = torch.stack([
        torch.cat((image_features[hashes[pair["image_filename"]]], text_features[pair["query"]]))
        for pair in pairs
    ])
    dataset = {
        "features": features, "pairs": pairs, "split": split,
        "dataset_sha256": dataset_hash, "cache": str(cache_path),
        "clip_revision": CLIP_REVISION,
    }
    path = RUNS / f"dataset_{dataset_hash[:16]}.pt"
    torch.save(dataset, path)
    write_json(RUNS / "active_dataset.json", {"path": str(path), "sha256": dataset_hash})
    print(f"Saved {features.shape} features to {path}", flush=True)


@dataclass
class Config:
    architecture: str = "raw"
    hidden: int = 64
    dropout: float = 0.0
    lr: float = 0.0001
    weight_decay: float = 0.01
    batch_size: int = 64
    epochs: int = 150
    patience: int = 12
    seed: int = 42


class Similarity(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(50.0))
        self.bias = nn.Parameter(torch.tensor(-10.0))

    def forward(self, features):
        image, text = features.split(512, dim=-1)
        return F.cosine_similarity(image, text, dim=-1).unsqueeze(-1) * self.scale + self.bias


class Interaction(nn.Module):
    def __init__(self, hidden, dropout, include_raw=True):
        super().__init__()
        self.include_raw = include_raw
        self.similarity = Similarity()
        self.network = nn.Sequential(
            nn.Linear(2048 if include_raw else 1024, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Start with the useful zero-shot similarity signal and learn a residual.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        image, text = features.split(512, dim=-1)
        image = F.normalize(image, dim=-1) * (512 ** 0.5)
        text = F.normalize(text, dim=-1) * (512 ** 0.5)
        interaction = [image * text, (image - text).abs()]
        if self.include_raw:
            interaction.extend([image, text])
        return self.similarity(features) + self.network(torch.cat(interaction, dim=-1))


class KernelEnsemble(nn.Module):
    """Blend a training-only kernel ridge model with neural interaction models."""

    def __init__(self, config, supports, coefficients):
        super().__init__()
        self.config = config
        self.neural_models = nn.ModuleList([
            make_model(Config(**member)) for member in config["members"]
        ])
        self.register_buffer("supports", supports)
        self.register_buffer("coefficients", coefficients)

    @staticmethod
    def kernel(features, supports, config):
        image, text = [F.normalize(part, dim=-1) for part in features.split(512, dim=-1)]
        support_image, support_text = [
            F.normalize(part, dim=-1) for part in supports.split(512, dim=-1)
        ]
        image_similarity = image @ support_image.T
        text_similarity = text @ support_text.T
        image_kernel = torch.exp(config["image_gamma"] * (image_similarity - 1))
        text_kernel = torch.exp(config["text_gamma"] * (text_similarity - 1))
        product = F.normalize(image * text, dim=-1)
        support_product = F.normalize(support_image * support_text, dim=-1)
        product_kernel = torch.exp(0.8 * (product @ support_product.T - 1))
        cosine = (image * text).sum(-1, keepdim=True)
        support_cosine = (support_image * support_text).sum(-1)
        return (
            image_kernel * text_kernel
            + config["product_weight"] * product_kernel
            + 0.1 * image_kernel + 0.5 * cosine * support_cosine
        )

    def forward(self, features):
        shape = features.shape[:-1]
        flat = features.reshape(-1, 1024)
        kernel_scores = self.kernel(flat, self.supports, self.config) @ self.coefficients
        neural_scores = torch.stack([
            member(flat).flatten() for member in self.neural_models
        ]).mean(0)
        mix = self.config["neural_weight"]
        logits = (1 - mix) * kernel_scores * self.config["scale"] + mix * neural_scores
        return logits.reshape(*shape, 1)


def make_model(config):
    if config.architecture == "raw":
        return PinterestFeeder(1024) if config.hidden == 64 else nn.Sequential(
            nn.Linear(1024, config.hidden), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden, 1),
        )
    if config.architecture == "cosine":
        return Similarity()
    if config.architecture in ("interaction", "product"):
        return Interaction(config.hidden, config.dropout, config.architecture == "interaction")
    raise ValueError(config.architecture)


def load_checkpoint(checkpoint, config_path=None):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") == "pinterest-feeder-kernel-ensemble-v1":
        weights = state["state_dict"]
        model = KernelEnsemble(state["config"], weights["supports"], weights["coefficients"])
        model.load_state_dict(weights)
        return model.eval()
    if set(state) == {"layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"}:
        # The two legacy checkpoints use the same class with 64 or 256 hidden units.
        hidden_size, input_size = state["layer1.weight"].shape
        model = PinterestFeeder(input_size, hidden_size=hidden_size)
        model.load_state_dict(state)
        return model.eval()
    if config_path is None:
        candidate = checkpoint.parent / "config.json"
        config_path = candidate if candidate.exists() else None
    config = Config(**json.loads(config_path.read_text())) if config_path else Config()
    model = make_model(config)
    model.load_state_dict(state)
    return model.eval()


def load_dataset():
    active = json.loads((RUNS / "active_dataset.json").read_text())
    assert active["sha256"] == sha256(Path("data.json"))
    dataset = torch.load(active["path"], map_location="cpu", weights_only=True)
    assert dataset["dataset_sha256"] == active["sha256"]
    return dataset


def split_indices(dataset):
    sets = {key: set(names) for key, names in dataset["split"].items()}
    assert not (sets["train"] & (sets["validation"] | sets["historical"]))
    return {
        key: torch.tensor([
            index for index, pair in enumerate(dataset["pairs"])
            if pair["image_filename"] in names
        ])
        for key, names in sets.items()
    }


def metrics(logits, labels):
    predictions = logits >= 0
    actual = labels == 1
    tp = int((predictions & actual).sum())
    fp = int((predictions & ~actual).sum())
    tn = int((~predictions & ~actual).sum())
    fn = int((~predictions & actual).sum())
    return {
        "bce": F.binary_cross_entropy_with_logits(logits, labels).item(),
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "false_positive_rate": fp / max(1, fp + tn),
        "false_negative_rate": fn / max(1, fn + tp),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "pairs": len(labels),
    }


@torch.no_grad()
def evaluate(model, dataset, indices, output):
    model.eval()
    features = dataset["features"]
    labels = torch.tensor([pair["label"] for pair in dataset["pairs"]], dtype=torch.float32)
    results = {}
    for key, ids in indices.items():
        logits = torch.cat([model(features[batch]).flatten() for batch in ids.split(256)])
        targets = labels[ids]
        result = metrics(logits, targets)
        result["by_category"] = {}
        pairs = [dataset["pairs"][index] for index in ids.tolist()]
        for category in sorted({pair["category"] for pair in pairs}):
            mask = torch.tensor([pair["category"] == category for pair in pairs])
            result["by_category"][category] = metrics(logits[mask], targets[mask])
        results[key] = result
        pair_losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        errors = [
            {**pair, "probability": logits[index].sigmoid().item(), "loss": pair_losses[index].item()}
            for index, pair in enumerate(pairs)
        ]
        write_json(output / f"{key}_predictions.json", sorted(errors, key=lambda row: -row["loss"]))
    write_json(output / "metrics.json", results)
    return results


def train(config, output):
    output.mkdir(parents=True, exist_ok=False)
    dataset = load_dataset()
    indices = split_indices(dataset)
    write_json(output / "config.json", asdict(config))
    write_json(output / "split.json", dataset["split"])
    write_json(output / "dataset.json", {
        key: dataset[key] for key in ("dataset_sha256", "cache", "clip_revision")
    })
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = make_model(config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    features = dataset["features"]
    labels = torch.tensor([pair["label"] for pair in dataset["pairs"]], dtype=torch.float32)
    train_ids, val_ids = indices["train"], indices["validation"]
    best_loss = float("inf")
    best_eligible_loss = float("inf")
    best_epoch = -1
    history = []
    start = time.monotonic()
    checkpoint = output / "best.pth"
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        shuffled = train_ids[torch.randperm(len(train_ids))]
        for batch in shuffled.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(features[batch]).flatten(), labels[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            train_loss = F.binary_cross_entropy_with_logits(model(features[train_ids]).flatten(), labels[train_ids]).item()
            val_loss = F.binary_cross_entropy_with_logits(model(features[val_ids]).flatten(), labels[val_ids]).item()
        row = {
            "epoch": epoch, "train_bce": train_loss, "val_bce": val_loss,
            "online_train_bce": epoch_loss / len(train_ids), "elapsed_s": time.monotonic() - start,
        }
        history.append(row)
        with (output / "history.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        if train_loss < 0.18 and val_loss < 0.30 and val_loss < best_eligible_loss:
            best_eligible_loss = val_loss
            torch.save(model.state_dict(), output / "target.pth")
        if epoch % 10 == 0 or (train_loss < 0.18 and val_loss < 0.30):
            print(f"{output.name} epoch {epoch}: train {train_loss:.5f}, validation {val_loss:.5f}", flush=True)
        if epoch - best_epoch >= config.patience:
            break
    chosen = output / "target.pth" if (output / "target.pth").exists() else checkpoint
    model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True))
    results = evaluate(model, dataset, indices, output)
    summary = {
        "checkpoint": str(chosen), "best_validation_bce": best_loss,
        "epochs": len(history), "elapsed_s": time.monotonic() - start,
        "train_bce": results["train"]["bce"], "val_bce": results["validation"]["bce"],
        "historical_bce": results["historical"]["bce"],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


@torch.no_grad()
def assemble(args):
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = load_dataset()
    indices = split_indices(dataset)
    train_ids = indices["train"]
    supports = dataset["features"][train_ids]
    training_pairs = [dataset["pairs"][index] for index in train_ids.tolist()]
    targets = torch.tensor([pair["label"] * 2.0 - 1.0 for pair in training_pairs])
    config = {
        "image_gamma": args.image_gamma, "text_gamma": args.text_gamma,
        "product_weight": args.product_weight, "ridge": args.ridge,
        "scale": args.scale, "neural_weight": args.neural_weight,
        "members": [
            json.loads((checkpoint.parent / "config.json").read_text())
            for checkpoint in args.members
        ],
    }
    matrix = KernelEnsemble.kernel(supports, supports, config)
    coefficients = torch.linalg.solve(matrix + args.ridge * torch.eye(len(supports)), targets)
    model = KernelEnsemble(config, supports, coefficients)
    for member, checkpoint in zip(model.neural_models, args.members):
        member.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    checkpoint = args.output / "best.pth"
    torch.save({
        "format": "pinterest-feeder-kernel-ensemble-v1",
        "config": config, "state_dict": model.state_dict(),
        "clip_model": CLIP_ID, "clip_revision": CLIP_REVISION,
        "dataset_sha256": dataset["dataset_sha256"],
    }, checkpoint)
    write_json(args.output / "config.json", config)
    write_json(args.output / "split.json", dataset["split"])
    write_json(args.output / "members.json", [
        {"path": str(path), "sha256": sha256(path)} for path in args.members
    ])
    write_json(args.output / "dataset.json", {
        key: dataset[key] for key in ("dataset_sha256", "cache", "clip_revision")
    })
    restored = load_checkpoint(checkpoint)
    torch.testing.assert_close(restored(dataset["features"][:16]), model(dataset["features"][:16]))
    results = evaluate(restored, dataset, indices, args.output)
    summary = {
        "checkpoint": str(checkpoint),
        "train_bce": results["train"]["bce"], "val_bce": results["validation"]["bce"],
        "historical_bce": results["historical"]["bce"],
    }
    write_json(args.output / "summary.json", summary)
    print(summary, flush=True)
    return summary


def train_full(args):
    """Reproduce the winning three-member ensemble with the current dataset."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or RUNS / f"ensemble_{stamp}"
    export = args.checkpoint or Path("models") / f"pinterest_feeder_ensemble_{stamp}.pth"
    if export.exists():
        raise FileExistsError(f"Checkpoint already exists: {export}")
    output.mkdir(parents=True, exist_ok=False)

    # Always refresh the dataset metadata so newly installed images or queries
    # are picked up. Unchanged image and text features are read from the cache.
    extract(args)
    configurations = [
        Config(architecture="interaction", hidden=256, dropout=0.3,
               lr=0.001, patience=20, seed=args.seed),
        Config(architecture="interaction", hidden=128, dropout=0.2,
               lr=0.0003, patience=15, seed=args.seed),
        Config(architecture="interaction", hidden=128, dropout=0.5,
               lr=0.001, patience=20, seed=args.seed),
    ]
    checkpoints = []
    for number, config in enumerate(configurations, start=1):
        print(f"Training ensemble member {number}/{len(configurations)}", flush=True)
        result = train(config, output / f"member_{number}")
        checkpoints.append(Path(result["checkpoint"]))

    summary = assemble(argparse.Namespace(
        output=output / "ensemble", members=checkpoints,
        image_gamma=0.5, text_gamma=1.0, product_weight=0.4,
        ridge=0.05, scale=4.0, neural_weight=0.5,
    ))
    source = Path(summary["checkpoint"])
    export.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation ensures even a concurrent run cannot overwrite a model.
    with source.open("rb") as original, export.open("xb") as destination:
        shutil.copyfileobj(original, destination)
    if sha256(source) != sha256(export):
        raise RuntimeError(f"Export verification failed: {export}")
    summary["exported_checkpoint"] = str(export)
    summary["sha256"] = sha256(export)
    summary["targets_met"] = summary["train_bce"] < 0.18 and summary["val_bce"] < 0.30
    write_json(output / "summary.json", summary)
    print(f"Training complete. Train BCE: {summary['train_bce']:.6f}; "
          f"validation BCE: {summary['val_bce']:.6f}")
    print(f"Both loss targets met: {summary['targets_met']}")
    print(f"New checkpoint: {export}")
    print(f"Run results: {output}")


@torch.no_grad()
def evaluate_heldout(checkpoints, output):
    """Score a fixed retrieval query pool on the original held-out images."""
    output.mkdir(parents=True, exist_ok=False)
    review = json.loads((RUNS / "heldout_queries.json").read_text())
    names = sorted(
        path.name for path in Path("tests").iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    queries = review["queries"]
    assert all(set(row["matches"]).issubset(names) and row["matches"] for row in queries)
    processor = CLIPProcessor.from_pretrained(
        CLIP_ID, revision=CLIP_REVISION, local_files_only=True
    )
    clip = CLIPModel.from_pretrained(
        CLIP_ID, revision=CLIP_REVISION, local_files_only=True
    ).eval()
    images = []
    for name in names:
        with Image.open(Path("tests") / name) as image:
            images.append(image.convert("RGB"))
    image_features = clip.get_image_features(
        **processor(images=images, return_tensors="pt")
    ).pooler_output
    text_features = clip.get_text_features(
        **processor(text=[row["query"] for row in queries], padding=True, return_tensors="pt")
    ).pooler_output
    features = torch.cat((
        image_features[None].expand(len(queries), -1, -1),
        text_features[:, None].expand(-1, len(names), -1),
    ), dim=-1)
    targets = torch.tensor([
        [float(name in row["matches"]) for name in names] for row in queries
    ])
    summary = {}
    for checkpoint in checkpoints:
        model = load_checkpoint(checkpoint)
        logits = model(features).squeeze(-1)
        result = metrics(logits.flatten(), targets.flatten())
        rankings = []
        for query, scores, labels in zip(queries, logits, targets):
            order = scores.argsort(descending=True)
            relevance = labels[order]
            relevant_count = int(labels.sum())
            precision = relevance.cumsum(0) / torch.arange(1, len(names) + 1)
            ranks = torch.nonzero(relevance).flatten() + 1
            rankings.append({
                "query": query["query"],
                "average_precision": float((precision * relevance).sum() / relevant_count),
                "recall_at_3": float(relevance[:3].sum() / relevant_count),
                "recall_at_5": float(relevance[:5].sum() / relevant_count),
                "reciprocal_rank": 1 / int(ranks[0]),
                "top_5": [
                    {"filename": names[index], "relevant": bool(labels[index]),
                     "probability": scores[index].sigmoid().item()}
                    for index in order[:5].tolist()
                ],
            })
        for metric_name in ("average_precision", "recall_at_3", "recall_at_5", "reciprocal_rank"):
            result[metric_name] = float(np.mean([row[metric_name] for row in rankings]))
        result["rankings"] = rankings
        summary[str(checkpoint)] = result
    write_json(output / "metrics.json", summary)
    write_json(output / "queries.json", review)
    write_json(output / "image_hashes.json", {
        name: sha256(Path("tests") / name) for name in names
    })
    print({key: {k: v for k, v in value.items() if k != "rankings"} for key, value in summary.items()})


@torch.no_grad()
def score_image(checkpoint, image_path, queries):
    """Return a relevance score for each query against a local image."""
    model = load_checkpoint(checkpoint)
    clip = CLIPModel.from_pretrained(
        CLIP_ID, revision=CLIP_REVISION, local_files_only=True
    ).eval()
    processor = CLIPProcessor.from_pretrained(
        CLIP_ID, revision=CLIP_REVISION, local_files_only=True
    )
    with Image.open(image_path) as image:
        image_features = clip.get_image_features(
            **processor(images=image.convert("RGB"), return_tensors="pt")
        ).pooler_output
    text_features = clip.get_text_features(
        **processor(text=queries, padding=True, return_tensors="pt")
    ).pooler_output
    features = torch.cat((image_features.expand(len(queries), -1), text_features), dim=-1)
    scores = model(features).flatten().sigmoid().tolist()
    print(json.dumps(dict(zip(queries, scores)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.set_defaults(
        seed=43, image_batch=16, text_batch=64, output=None, checkpoint=None,
    )
    subcommands = parser.add_subparsers(dest="command")
    full = subcommands.add_parser(
        "full", help="train and export the complete ensemble (default with no command)"
    )
    full.add_argument("--seed", type=int, default=43)
    full.add_argument("--image-batch", type=int, default=16)
    full.add_argument("--text-batch", type=int, default=64)
    full.add_argument("--output", type=Path, help="new run directory")
    full.add_argument("--checkpoint", type=Path, help="new exported checkpoint filename")
    cache = subcommands.add_parser("extract")
    cache.add_argument("--image-batch", type=int, default=16)
    cache.add_argument("--text-batch", type=int, default=64)
    baseline = subcommands.add_parser("evaluate")
    baseline.add_argument("--checkpoint", type=Path, required=True)
    baseline.add_argument("--config", type=Path)
    baseline.add_argument("--output", type=Path, required=True)
    heldout = subcommands.add_parser("heldout")
    heldout.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    heldout.add_argument("--output", type=Path, required=True)
    ensemble = subcommands.add_parser("assemble")
    ensemble.add_argument("--output", type=Path, required=True)
    ensemble.add_argument("--members", type=Path, nargs="+", required=True)
    ensemble.add_argument("--image-gamma", type=float, default=0.5)
    ensemble.add_argument("--text-gamma", type=float, default=1.0)
    ensemble.add_argument("--product-weight", type=float, default=0.4)
    ensemble.add_argument("--ridge", type=float, default=0.05)
    ensemble.add_argument("--scale", type=float, default=4.0)
    ensemble.add_argument("--neural-weight", type=float, default=0.5)
    score = subcommands.add_parser("score")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--image", type=Path, required=True)
    score.add_argument("--query", action="append", required=True)
    fit = subcommands.add_parser("train")
    fit.add_argument("--output", type=Path, required=True)
    for key, value in asdict(Config()).items():
        fit.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.command in (None, "full"):
        train_full(args)
    elif args.command == "extract":
        extract(args)
    elif args.command == "evaluate":
        model = load_checkpoint(args.checkpoint, args.config)
        dataset = load_dataset()
        args.output.mkdir(parents=True, exist_ok=False)
        results = evaluate(model, dataset, split_indices(dataset), args.output)
        print({key: {metric: value[metric] for metric in ("bce", "accuracy")} for key, value in results.items()})
    elif args.command == "heldout":
        evaluate_heldout(args.checkpoint, args.output)
    elif args.command == "assemble":
        assemble(args)
    elif args.command == "score":
        score_image(args.checkpoint, args.image, args.query)
    else:
        config = Config(**{key: getattr(args, key) for key in asdict(Config())})
        train(config, args.output)


if __name__ == "__main__":
    main()
