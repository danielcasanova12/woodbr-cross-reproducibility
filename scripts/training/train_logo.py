#!/usr/bin/env python3
"""Leave-one-genus-out open-set experiment for WoodBR-Cross.

For each held-out genus, one known fold is test, the next fold is calibration,
and the remaining three folds train. The held-out genus is excluded from every
fit, validation, and calibration set.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, platform, random, re, time, traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset"
INPUT = BASE / "inputs"
OUT = BASE / "logo"
MANIFEST = INPUT / "image_manifest.csv"
TRAINING_SEED = 20261007
PARTITION_SEED = 1907
IMAGE_SIZE = 448
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FILL = tuple(int(round(x * 255)) for x in MEAN)
TARGETS = [0.90, 0.95, 0.99]
METHODS = ["msp", "energy"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MULTISPECIES_GENERA = {"Anadenanthera", "Hymenaea", "Parkia", "Peltogyne", "Tachigali"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_torch_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def safe(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")


class WoodImages(Dataset):
    def __init__(self, records, class_index, augment=False):
        self.records = records
        self.class_index = class_index
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(DATA / r["image_path"]) as source:
            im = source.convert("RGB")
        if self.augment:
            im = im.rotate(90 * random.randrange(4))
            if random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))
        w, h = im.size
        scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        im = im.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), FILL)
        canvas.paste(im, ((IMAGE_SIZE - nw) // 2, (IMAGE_SIZE - nh) // 2))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        x.sub_(torch.from_numpy(MEAN[:, None, None])).div_(
            torch.from_numpy(STD[:, None, None])
        )
        # Inference also visits the held-out genus, which intentionally has no
        # output class. Training still requires every label to be in the map.
        if self.augment:
            label = self.class_index[r["genus"]]
        else:
            label = self.class_index.get(r["genus"], -1)
        return x, label


class VoucherBalancedSampler(Sampler):
    def __init__(self, records, classes, seed):
        self.classes = list(classes)
        self.seed = seed
        self.epoch = 0
        by = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(records):
            by[r["genus"]][r["voucher_id"]].append(i)
        self.by = by
        self.n = len(records)

    def __len__(self):
        return self.n

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.n):
            g = rng.choice(self.classes)
            v = rng.choice(sorted(self.by[g]))
            yield rng.choice(self.by[g][v])


def forward(model, x):
    m = model
    x = m.conv1(x)
    x = m.bn1(x)
    x = m.relu(x)
    x = m.maxpool(x)
    x = m.layer1(x)
    x = m.layer2(x)
    x = m.layer3(x)
    x = m.layer4(x)
    h = torch.flatten(m.avgpool(x), 1)
    return m.fc(h)


def build_model(classes, pretrained):
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, len(classes))
    return m.to(DEVICE, memory_format=torch.channels_last)


def infer(model, records, classes, class_index, batch_size):
    model.eval()
    loader = DataLoader(
        WoodImages(records, class_index, False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )
    output = []
    with torch.inference_mode():
        for x, _ in loader:
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda",
            ):
                z = forward(model, x)
            output.append(z.float().cpu().numpy())
    return (
        np.concatenate(output, axis=0)
        if output
        else np.empty((0, len(classes)), dtype=np.float32)
    )


def specimen_f1(records, logits, classes):
    by = defaultdict(list)
    true = {}
    for i, r in enumerate(records):
        by[r["voucher_id"]].append(i)
        true[r["voucher_id"]] = r["genus"]
    y, pred = [], []
    for v, ids in by.items():
        z = logits[ids]
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        y.append(classes.index(true[v]))
        pred.append(int(p.mean(axis=0).argmax()))
    return float(
        f1_score(
            y, pred, labels=list(range(len(classes))), average="macro", zero_division=0
        )
    )


def split_validation(train_vouchers, genus, component, seed):
    by_genus = defaultdict(lambda: defaultdict(list))
    for v in train_vouchers:
        by_genus[genus[v]][component[v]].append(v)
    fit, val = set(), set()
    rng = random.Random(seed)
    for g in sorted(by_genus):
        comps = sorted(by_genus[g])
        if len(comps) < 2:
            fit.update(v for c in comps for v in by_genus[g][c])
            continue
        rng.shuffle(comps)
        n_val = max(1, int(round(0.15 * len(comps))))
        n_val = min(n_val, len(comps) - 1)
        val_comps = set(comps[:n_val])
        val.update(v for c in val_comps for v in by_genus[g][c])
        fit.update(v for c in comps if c not in val_comps for v in by_genus[g][c])
    if fit & val or not fit or not val:
        raise RuntimeError("invalid internal validation split")
    return fit, val


def train_model(
    model_id,
    records,
    fit_vouchers,
    val_vouchers,
    genus,
    classes,
    class_index,
    batch_size,
    resume=False,
):
    info_path = OUT / "model_info" / f"{model_id}.json"
    ckpt_path = OUT / "checkpoints" / f"{model_id}.pt"
    train_ckpt_path = OUT / "checkpoints" / f"{model_id}.train.pt"
    score_path = OUT / "scores" / f"{model_id}.json"
    if not resume:
        train_ckpt_path.unlink(missing_ok=True)
    if resume and info_path.exists() and ckpt_path.exists():
        previous = json.loads(info_path.read_text())
        if previous.get("status") == "complete" and score_path.exists():
            return previous
        if previous.get("status") == "trained":
            return previous
    start = time.time()
    fit_records = [r for r in records if r["voucher_id"] in fit_vouchers]
    val_records = [r for r in records if r["voucher_id"] in val_vouchers]
    dataset = WoodImages(fit_records, class_index, True)
    sampler = VoucherBalancedSampler(fit_records, classes, TRAINING_SEED + 17)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )
    torch.manual_seed(TRAINING_SEED)
    np.random.seed(TRAINING_SEED)
    random.seed(TRAINING_SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(TRAINING_SEED)
        torch.backends.cudnn.benchmark = True
    model = build_model(classes, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    info_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "training_logs" / f"{model_id}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best, best_epoch, bad_epochs = -1.0, 0, 0
    start_epoch, elapsed_prior = 0, 0.0
    if resume and train_ckpt_path.exists():
        state = torch.load(train_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scaler.load_state_dict(state["scaler_state"])
        start_epoch = int(state["epoch"])
        best = float(state["best"])
        best_epoch = int(state["best_epoch"])
        bad_epochs = int(state["bad_epochs"])
        elapsed_prior = float(state.get("elapsed_seconds", 0.0))
        if int(state.get("batch_size", batch_size)) != batch_size:
            raise RuntimeError(f"resume batch size mismatch for {model_id}")
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch_cpu"])
        if DEVICE.type == "cuda" and state.get("rng_torch_cuda") is not None:
            torch.cuda.set_rng_state_all(state["rng_torch_cuda"])
        # Discard a log row if an interruption occurred after logging but before checkpoint replacement.
        if log_path.exists():
            kept = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    if int(json.loads(line)["epoch"]) <= start_epoch:
                        kept.append(line)
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
            log_path.write_text(
                "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8"
            )
    elif log_path.exists():
        log_path.write_text("", encoding="utf-8")
    log_mode = "a" if start_epoch else "w"
    with log_path.open(log_mode, encoding="utf-8") as log:
        for epoch in range(start_epoch, 50):
            sampler.set_epoch(epoch)
            model.train()
            loss_sum = 0.0
            batches = 0
            for x, y in loader:
                x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=DEVICE.type,
                    dtype=torch.float16,
                    enabled=DEVICE.type == "cuda",
                ):
                    z = forward(model, x)
                    loss = nn.functional.cross_entropy(z, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.detach().cpu())
                batches += 1
            val_logits = infer(model, val_records, classes, class_index, batch_size)
            score = specimen_f1(val_records, val_logits, classes)
            rec = {
                "epoch": epoch + 1,
                "loss": loss_sum / max(1, batches),
                "val_macro_f1": score,
                "seconds": time.time() - start,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{model_id} epoch={epoch+1}/50 val_macro_f1={score:.4f}", flush=True)
            if score > best + 1e-6:
                best = score
                best_epoch = epoch + 1
                bad_epochs = 0
                atomic_torch_save(
                    {
                        "state_dict": {
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                        "classes": classes,
                        "model_id": model_id,
                        "seed": TRAINING_SEED,
                        "best_epoch": best_epoch,
                        "best_val_macro_f1": best,
                    },
                    ckpt_path,
                )
            else:
                bad_epochs += 1
            elapsed = elapsed_prior + time.time() - start
            state = {
                "model_state": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "elapsed_seconds": elapsed,
                "batch_size": batch_size,
                "rng_python": random.getstate(),
                "rng_numpy": np.random.get_state(),
                "rng_torch_cpu": torch.get_rng_state(),
                "rng_torch_cuda": (
                    torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None
                ),
            }
            atomic_torch_save(state, train_ckpt_path)
            if bad_epochs >= 8:
                break
    info = {
        "model_id": model_id,
        "status": "trained",
        "device": str(DEVICE),
        "architecture": "ResNet-50 IMAGENET1K_V2; all layers fine-tuned",
        "input_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "max_epochs": 50,
        "patience": 8,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best,
        "fit_vouchers": len(fit_vouchers),
        "validation_vouchers": len(val_vouchers),
        "fit_images": len(fit_records),
        "validation_images": len(val_records),
        "classes": classes,
        "seconds": elapsed_prior + time.time() - start,
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": file_hash(ckpt_path),
    }
    info_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    train_ckpt_path.unlink(missing_ok=True)
    del model, optimizer, loader, dataset, scaler
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return info


def score_model(
    model_id,
    classes,
    records,
    vouchers_to_score,
    by_voucher,
    genus,
    species,
    class_index,
    batch_size,
):
    ckpt = torch.load(
        OUT / "checkpoints" / f"{model_id}.pt", map_location="cpu", weights_only=False
    )
    model = build_model(classes, False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    score_records = [r for r in records if r["voucher_id"] in vouchers_to_score]
    logits = infer(model, score_records, classes, class_index, batch_size)
    indexes = defaultdict(list)
    for i, row in enumerate(score_records):
        indexes[row["voucher_id"]].append(i)
    scores = {}
    for v, ids in indexes.items():
        z = logits[ids]
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        mean_p = p.mean(axis=0)
        lse = np.logaddexp.reduce(z, axis=1).mean()
        pred = classes[int(mean_p.argmax())]
        scores[v] = {
            "msp": float(mean_p.max()),
            "energy": float(lse),
            "predicted_genus": pred,
            "true_genus": genus[v],
            "true_species": species[v],
            "images": len(ids),
        }
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return scores


def calibration_threshold(values, target):
    arr = np.sort(np.asarray(values, dtype=np.float64))
    idx = min(len(arr) - 1, max(0, math.floor((1.0 - target) * len(arr))))
    return float(arr[idx])


def hierarchical_unknown_ci(groups, seed, replicates=2000):
    genera = sorted(g for g, vouchers in groups.items() if vouchers)
    rng = np.random.default_rng(seed)
    draw_g = rng.integers(0, len(genera), size=(replicates, len(genera)))
    genus_boot = np.empty((len(genera), replicates), dtype=np.float64)
    for gi, g in enumerate(genera):
        vouchers = sorted(groups[g])
        rates = np.asarray([np.mean(groups[g][v]) for v in vouchers], dtype=np.float64)
        pick = rng.integers(0, len(vouchers), size=(replicates, len(vouchers)))
        genus_boot[gi] = rates[pick].mean(axis=1)
    out = genus_boot[draw_g, np.arange(replicates)[:, None]].mean(axis=1)
    return np.quantile(out, [0.025, 0.975])


def hierarchical_known_ci(groups, seed, metric, replicates=2000):
    genera = sorted(g for g, vouchers in groups.items() if vouchers)
    rng = np.random.default_rng(seed)
    draw_g = rng.integers(0, len(genera), size=(replicates, len(genera)))
    num = np.empty((len(genera), replicates), dtype=np.float64)
    den = np.empty((len(genera), replicates), dtype=np.float64)
    for gi, g in enumerate(genera):
        vouchers = sorted(groups[g])
        stats = np.asarray(
            [
                [
                    sum(x[0] for x in groups[g][v]),
                    sum(x[1] for x in groups[g][v]),
                    len(groups[g][v]),
                ]
                for v in vouchers
            ],
            dtype=np.float64,
        )
        pick = rng.integers(0, len(vouchers), size=(replicates, len(vouchers)))
        sampled = stats[pick].sum(axis=1)
        if metric == "acceptance":
            num[gi], den[gi] = sampled[:, 0], sampled[:, 2]
        elif metric == "correct":
            num[gi], den[gi] = sampled[:, 1], sampled[:, 2]
        else:
            num[gi], den[gi] = sampled[:, 1], sampled[:, 0]
    draw_rows = np.arange(replicates)[:, None]
    out = num[draw_g, draw_rows].sum(axis=1) / np.maximum(
        1.0, den[draw_g, draw_rows].sum(axis=1)
    )
    return np.quantile(out, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--limit-models",
        type=int,
        default=0,
        help="Run the first N folds; the full run resumes completed models.",
    )
    args = parser.parse_args()
    if not MANIFEST.exists() or not DATA.exists():
        raise FileNotFoundError(
            f"Missing dataset or manifest. Expected {DATA} and {MANIFEST}"
        )
    rows = read_csv(MANIFEST)
    genus = {r["voucher_id"]: r["genus"] for r in rows}
    species = {r["voucher_id"]: r["species"] for r in rows}
    component = {r["voucher_id"]: r["component_id"] for r in rows}
    by_voucher = defaultdict(list)
    component_vouchers = defaultdict(set)
    component_genera = defaultdict(set)
    component_species = defaultdict(set)
    for r in rows:
        by_voucher[r["voucher_id"]].append(r)
        c = r["component_id"]
        component_vouchers[c].add(r["voucher_id"])
        component_genera[c].add(r["genus"])
        component_species[c].add((r["genus"], r["species"]))
    for c in component_vouchers:
        if len(component_genera[c]) != 1:
            raise RuntimeError(
                f"duplicate component crosses genus labels: {c}/{component_genera[c]}"
            )
        if len(component_species[c]) != 1:
            raise RuntimeError(
                f"duplicate component crosses species labels; inspect before LOSO: {c}/{component_species[c]}"
            )
    vouchers = sorted(by_voucher)
    held_genera = sorted(set(genus.values()))
    components = sorted(component_vouchers)
    y = [next(iter(component_genera[c])) for c in components]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=PARTITION_SEED)
    fold_map = {}
    for fold, (_, test_ix) in enumerate(
        sgkf.split(np.zeros(len(components)), y, groups=components)
    ):
        for ix in test_ix:
            c = components[int(ix)]
            for v in component_vouchers[c]:
                fold_map[v] = fold
    if set(fold_map) != set(vouchers):
        raise RuntimeError("some voucher was not assigned to a fold")
    class_set = sorted(set(genus.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    fold_rows = [
        {
            "voucher_id": v,
            "genus": genus[v],
            "species": species[v],
            "duplicate_component": component[v],
            "fold": fold_map[v],
            "partition_seed": PARTITION_SEED,
        }
        for v in vouchers
    ]
    write_csv(OUT / "logo_partition_manifest.csv", fold_rows)
    experiment_cfg = {
        "status": "running",
        "design": "leave-one-genus-out for all 14 Fabaceae genera",
        "independent_calibration": "test fold f; calibration fold (f+1)%5 from the same model; train on remaining three known folds",
        "unknown_genus_excluded_from_training_validation_calibration": True,
        "known_fold_assignment": "StratifiedGroupKFold by genus, groups=duplicate_component, seed=1907",
        "models_planned": len(held_genera) * 5,
        "outer_folds_per_genus": 5,
        "held_genera": held_genera,
        "architecture": "ResNet-50 IMAGENET1K_V2; all layers fine-tuned",
        "image_size": IMAGE_SIZE,
        "batch_size": args.batch_size,
        "normalization": "ImageNet mean/std; aspect-preserving resize and mean-filled square padding",
        "augmentation": [
            "90-degree rotations",
            "horizontal/vertical flips p=.5",
            "brightness/contrast +/-15%",
        ],
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "epochs": 50,
        "early_stopping": "patience 8 by specimen macro-F1 on internal validation",
        "calibration_targets": TARGETS,
        "threshold_direction": "higher score means known; accept score >= threshold",
        "methods": {
            "msp": "maximum of mean per-image softmax probabilities per voucher",
            "energy": "mean image logsumexp logits, T=1; higher is known",
        },
        "training_seed": TRAINING_SEED,
        "partition_seed": PARTITION_SEED,
        "source_manifest_sha256": file_hash(MANIFEST),
        "training_script_sha256": file_hash(Path(__file__)),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "cuda_runtime": torch.version.cuda,
            "device": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else str(DEVICE)
            ),
        },
    }
    (OUT / "logo_config.json").write_text(
        json.dumps(experiment_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    model_specs = []
    for g in held_genera:
        unknown = {v for v in vouchers if genus[v] == g}
        known = set(vouchers) - unknown
        for test_fold in range(5):
            cal_fold = (test_fold + 1) % 5
            test_known = {v for v in known if fold_map[v] == test_fold}
            calibration = {v for v in known if fold_map[v] == cal_fold}
            training = {v for v in known if fold_map[v] not in {test_fold, cal_fold}}
            if not test_known or not calibration or not training:
                raise RuntimeError(f"empty role in {g}/fold{test_fold}")
            fit_classes = sorted({genus[v] for v in training})
            known_classes = sorted({genus[v] for v in known})
            if fit_classes != known_classes:
                raise RuntimeError(
                    f"training fold omits a known genus for {g}/fold{test_fold}: {fit_classes}"
                )
            model_id = f"logo_{safe(g)}_f{test_fold}"
            model_specs.append(
                {
                    "model_id": model_id,
                    "genus": g,
                    "test_fold": test_fold,
                    "calibration_fold": cal_fold,
                    "training_vouchers": training,
                    "test_known_vouchers": test_known,
                    "calibration_vouchers": calibration,
                    "unknown_vouchers": unknown,
                    "classes": fit_classes,
                }
            )
    if args.limit_models:
        model_specs = model_specs[: args.limit_models]
    model_infos, per_model_scores = [], {}
    for i, spec in enumerate(model_specs, 1):
        model_id = spec["model_id"]
        training, val = split_validation(
            spec["training_vouchers"], genus, component, TRAINING_SEED + i
        )
        classes = spec["classes"]
        class_index = {g: j for j, g in enumerate(classes)}
        try:
            info = train_model(
                model_id,
                rows,
                training,
                val,
                genus,
                classes,
                class_index,
                args.batch_size,
                resume=True,
            )
        except torch.cuda.OutOfMemoryError:
            retry_batch = max(4, args.batch_size // 2)
            print(
                f"CUDA OOM at batch={args.batch_size}; retrying {model_id} at batch={retry_batch}",
                flush=True,
            )
            torch.cuda.empty_cache()
            info = train_model(
                model_id,
                rows,
                training,
                val,
                genus,
                classes,
                class_index,
                retry_batch,
                resume=False,
            )
        info.update(
            {
                "genus_held_out": spec["genus"],
                "test_fold": spec["test_fold"],
                "calibration_fold": spec["calibration_fold"],
                "training_vouchers_outer": len(spec["training_vouchers"]),
                "test_known_vouchers_outer": len(spec["test_known_vouchers"]),
                "calibration_vouchers_outer": len(spec["calibration_vouchers"]),
                "unknown_vouchers": len(spec["unknown_vouchers"]),
            }
        )
        score_path = OUT / "scores" / f"{model_id}.json"
        if score_path.exists():
            scored = json.loads(score_path.read_text(encoding="utf-8"))
        else:
            all_eval = (
                spec["test_known_vouchers"]
                | spec["calibration_vouchers"]
                | spec["unknown_vouchers"]
            )
            scored = score_model(
                model_id,
                classes,
                rows,
                all_eval,
                by_voucher,
                genus,
                species,
                class_index,
                int(info["batch_size"]),
            )
            score_path.parent.mkdir(parents=True, exist_ok=True)
            score_path.write_text(
                json.dumps(scored, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        info["status"] = "complete"
        info["scores_sha256"] = file_hash(score_path)
        info_path = OUT / "model_info" / f"{model_id}.json"
        info_path.parent.mkdir(parents=True, exist_ok=True)
        info_path.write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (OUT / "checkpoints" / f"{model_id}.train.pt").unlink(missing_ok=True)
        per_model_scores[model_id] = scored
        model_infos.append(info)
        print(
            f"LOGO_MODEL_DONE {i}/{len(model_specs)} {model_id} epoch={info['best_epoch']} seconds={info['seconds']:.1f}",
            flush=True,
        )
    if args.limit_models:
        print(
            json.dumps(
                {
                    "status": "partial_logo_training_complete",
                    "models_completed": len(model_infos),
                    "device": str(DEVICE),
                    "output": str(OUT),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # Apply each model's independent calibration-fold threshold to known test
    # vouchers and every voucher of its held-out genus.
    decisions = []
    full_specs = []
    for held_g in held_genera:
        unknown = {v for v in vouchers if genus[v] == held_g}
        known = set(vouchers) - unknown
        for f in range(5):
            full_specs.append(
                {
                    "model_id": f"logo_{safe(held_g)}_f{f}",
                    "genus": held_g,
                    "test_fold": f,
                    "calibration_fold": (f + 1) % 5,
                    "unknown_vouchers": unknown,
                    "test_known_vouchers": {v for v in known if fold_map[v] == f},
                    "calibration_vouchers": {
                        v for v in known if fold_map[v] == (f + 1) % 5
                    },
                }
            )
    all_scores = {}
    for spec in full_specs:
        mid = spec["model_id"]
        score_path = OUT / "scores" / f"{mid}.json"
        if not score_path.exists():
            raise RuntimeError(
                f"missing scores for {mid}; complete the 70 model runs before aggregation"
            )
        all_scores[mid] = json.loads(score_path.read_text(encoding="utf-8"))

    unknown_groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    known_groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    destination_counts = defaultdict(lambda: {"decisions": 0, "vouchers": set()})
    for spec in full_specs:
        held_g, f = spec["genus"], spec["test_fold"]
        mid = spec["model_id"]
        cal_v = sorted(spec["calibration_vouchers"])
        if not cal_v or not spec["test_known_vouchers"] or not spec["unknown_vouchers"]:
            raise RuntimeError(f"empty calibration/test/unknown role for {mid}")
        score_map = all_scores[mid]
        for method in METHODS:
            threshold_values = [score_map[v][method] for v in cal_v]
            for target in TARGETS:
                tau = calibration_threshold(threshold_values, target)
                for role, role_vouchers in (
                    ("known", sorted(spec["test_known_vouchers"])),
                    ("unknown_genus", sorted(spec["unknown_vouchers"])),
                ):
                    for v in role_vouchers:
                        rec = score_map[v]
                        accepted = int(rec[method] >= tau)
                        correct = int(rec["predicted_genus"] == rec["true_genus"])
                        if role == "known":
                            outcome = (
                                "correctly_accepted"
                                if accepted and correct
                                else "wrong_genus_accepted" if accepted else "rejected"
                            )
                            known_groups[(method, target)][held_g][v].append(
                                (accepted, accepted * correct)
                            )
                        else:
                            outcome = "false_acceptance" if accepted else "rejected"
                            unknown_groups[(method, target)][held_g][v].append(accepted)
                            if accepted:
                                dest_key = (
                                    held_g,
                                    method,
                                    target,
                                    rec["predicted_genus"],
                                )
                                destination_counts[dest_key]["decisions"] += 1
                                destination_counts[dest_key]["vouchers"].add(v)
                        decisions.append(
                            {
                                "held_genus": held_g,
                                "model_id": mid,
                                "test_fold": f,
                                "calibration_fold": spec["calibration_fold"],
                                "method": method,
                                "target": target,
                                "threshold": tau,
                                "calibration_vouchers": len(cal_v),
                                "role": role,
                                "voucher_id": v,
                                "true_genus": rec["true_genus"],
                                "true_species": rec["true_species"],
                                "score": rec[method],
                                "predicted_genus": rec["predicted_genus"],
                                "accepted": accepted,
                                "outcome": outcome,
                                "correct_genus": correct,
                                "false_acceptance_destination": (
                                    rec["predicted_genus"]
                                    if role == "unknown_genus" and accepted
                                    else ""
                                ),
                            }
                        )

    genus_summary = []
    overall_summary = []
    for method in METHODS:
        for target in TARGETS:
            ug = unknown_groups[(method, target)]
            kg = known_groups[(method, target)]
            for held_g in held_genera:
                uvals = ug[held_g]
                u_decisions = sum(len(xs) for xs in uvals.values())
                u_accepts = sum(sum(xs) for xs in uvals.values())
                u_ci = hierarchical_unknown_ci(
                    {held_g: uvals}, 20261210 + len(genus_summary)
                )
                kvals = kg[held_g]
                k_items = [x for xs in kvals.values() for x in xs]
                k_n = len(k_items)
                k_accepts = sum(x[0] for x in k_items)
                k_correct = sum(x[1] for x in k_items)
                ka_ci = hierarchical_known_ci(
                    {held_g: kvals}, 20262210 + len(genus_summary), "acceptance"
                )
                kc_ci = hierarchical_known_ci(
                    {held_g: kvals}, 20263210 + len(genus_summary), "correct"
                )
                acc_ci = hierarchical_known_ci(
                    {held_g: kvals}, 20264210 + len(genus_summary), "accuracy"
                )
                genus_summary.append(
                    {
                        "held_genus": held_g,
                        "method": method,
                        "target": target,
                        "unknown_vouchers": len(uvals),
                        "unknown_model_decisions": u_decisions,
                        "false_acceptance_rate": u_accepts / max(1, u_decisions),
                        "far_ci95_low": u_ci[0],
                        "far_ci95_high": u_ci[1],
                        "unknown_rejection_rate": 1 - u_accepts / max(1, u_decisions),
                        "known_vouchers": len(kvals),
                        "known_model_decisions": k_n,
                        "known_acceptance_observed": k_accepts / max(1, k_n),
                        "known_acceptance_ci95_low": ka_ci[0],
                        "known_acceptance_ci95_high": ka_ci[1],
                        "known_correctly_accepted": k_correct / max(1, k_n),
                        "known_correct_ci95_low": kc_ci[0],
                        "known_correct_ci95_high": kc_ci[1],
                        "known_accuracy_among_accepted": k_correct / max(1, k_accepts),
                        "known_accuracy_ci95_low": acc_ci[0],
                        "known_accuracy_ci95_high": acc_ci[1],
                        "bootstrap_replicates": 2000,
                        "calibration": "same-model independent fold; held-out genus excluded from all fitting",
                    }
                )

            all_u = {g: ug[g] for g in held_genera}
            all_k = {g: kg[g] for g in held_genera}
            u_values = [x for g in held_genera for xs in ug[g].values() for x in xs]
            k_items = [x for g in held_genera for xs in kg[g].values() for x in xs]
            far_macro = float(
                np.mean(
                    [
                        np.mean([np.mean(xs) for xs in ug[g].values()])
                        for g in held_genera
                    ]
                )
            )
            far_ci = hierarchical_unknown_ci(all_u, 20265210 + len(overall_summary))
            far_weighted = float(np.mean(u_values))
            known_acceptance_macro = float(
                np.mean(
                    [
                        np.mean([np.mean([x[0] for x in xs]) for xs in kg[g].values()])
                        for g in held_genera
                    ]
                )
            )
            known_accepts = sum(x[0] for x in k_items)
            known_correct = sum(x[1] for x in k_items)
            known_n = len(k_items)
            known_macro_ci = hierarchical_unknown_ci(
                {
                    g: {v: [np.mean([x[0] for x in xs])] for v, xs in kg[g].items()}
                    for g in held_genera
                },
                20266210 + len(overall_summary),
            )
            known_pooled_ci = hierarchical_known_ci(
                all_k, 20267210 + len(overall_summary), "acceptance"
            )
            known_correct_ci = hierarchical_known_ci(
                all_k, 20268210 + len(overall_summary), "correct"
            )
            known_acc_ci = hierarchical_known_ci(
                all_k, 20269210 + len(overall_summary), "accuracy"
            )
            overall_summary.append(
                {
                    "method": method,
                    "target": target,
                    "held_genera": len(held_genera),
                    "unknown_vouchers": sum(len(ug[g]) for g in held_genera),
                    "unknown_model_decisions": len(u_values),
                    "far_macro_by_held_genus": far_macro,
                    "far_macro_ci95_low": far_ci[0],
                    "far_macro_ci95_high": far_ci[1],
                    "far_weighted": far_weighted,
                    "known_vouchers_condition_sum": sum(
                        len(kg[g]) for g in held_genera
                    ),
                    "known_model_decisions": known_n,
                    "known_acceptance_macro_by_held_genus": known_acceptance_macro,
                    "known_acceptance_macro_ci95_low": known_macro_ci[0],
                    "known_acceptance_macro_ci95_high": known_macro_ci[1],
                    "known_acceptance_pooled": known_accepts / max(1, known_n),
                    "known_acceptance_pooled_ci95_low": known_pooled_ci[0],
                    "known_acceptance_pooled_ci95_high": known_pooled_ci[1],
                    "known_correctly_accepted": known_correct / max(1, known_n),
                    "known_correct_ci95_low": known_correct_ci[0],
                    "known_correct_ci95_high": known_correct_ci[1],
                    "known_accuracy_among_accepted": known_correct
                    / max(1, known_accepts),
                    "known_accuracy_ci95_low": known_acc_ci[0],
                    "known_accuracy_ci95_high": known_acc_ci[1],
                    "bootstrap_replicates": 2000,
                    "bootstrap_hierarchy": "held-out genus condition then voucher; five model decisions per unknown voucher remain paired",
                }
            )

    total_false = defaultdict(int)
    for (method, target), groups in unknown_groups.items():
        total_false[(method, target)] = sum(
            sum(xs) for g in groups.values() for xs in g.values()
        )
    destinations = []
    for (held_g, method, target, dest), counts in sorted(destination_counts.items()):
        n_false = total_false[(method, target)]
        destinations.append(
            {
                "held_genus": held_g,
                "method": method,
                "target": target,
                "assigned_known_genus": dest,
                "false_acceptance_decisions": counts["decisions"],
                "unique_unknown_vouchers": len(counts["vouchers"]),
                "share_of_false_acceptances": counts["decisions"] / max(1, n_false),
            }
        )

    write_csv(OUT / "logo_decisions.csv", decisions)
    write_csv(OUT / "logo_genus_summary.csv", genus_summary)
    write_csv(OUT / "logo_overall_summary.csv", overall_summary)
    write_csv(OUT / "logo_destinations.csv", destinations)
    write_csv(OUT / "logo_model_manifest.csv", model_infos)
    audit = {
        "status": "complete",
        "models_completed": len(model_infos),
        "models_expected": len(held_genera) * 5,
        "held_genera": held_genera,
        "methods": METHODS,
        "targets": TARGETS,
        "device": str(DEVICE),
        "batch_size": args.batch_size,
        "partition_seed": PARTITION_SEED,
        "training_seed": TRAINING_SEED,
        "calibration": "independent same-model fold",
        "bootstrap_replicates": 2000,
        "dataset_manifest_sha256": file_hash(MANIFEST),
        "results": {},
    }
    for p in sorted(OUT.glob("*.csv")):
        audit["results"][p.name] = {
            "rows": sum(1 for _ in p.open(encoding="utf-8")) - 1,
            "bytes": p.stat().st_size,
            "sha256": file_hash(p),
        }
    (OUT / "logo_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    cfg = json.loads((OUT / "logo_config.json").read_text(encoding="utf-8"))
    cfg["status"] = "complete"
    (OUT / "logo_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "models": len(model_infos),
                "held_genera": len(held_genera),
                "summary_rows": len(genus_summary),
                "decision_rows": len(decisions),
                "device": str(DEVICE),
                "output": str(OUT),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
