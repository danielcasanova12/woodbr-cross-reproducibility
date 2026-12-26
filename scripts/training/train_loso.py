#!/usr/bin/env python3
"""Leave-one-species-out genus-generalization experiment for WoodBR-Cross.

Runs the independently calibrated protocol: for each held-out species, one known
fold is test, the next fold is calibration, and the remaining three folds train.
The held-out species is excluded from every fit, validation, and calibration set.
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
OUT = BASE / "loso"
MANIFEST = INPUT / "image_manifest.csv"
TRAINING_SEED = 20261007
PARTITION_SEED = 1907
BOOT_SEED = 20261210
BOOTSTRAP_REPLICATES = 2000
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
        return x, self.class_index[r["genus"]]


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--limit-models",
        type=int,
        default=0,
        help="Run the first N folds; the full run resumes completed models.",
    )
    parser.add_argument(
        "--start-model-index",
        type=int,
        default=0,
        help="Zero-based starting index for a non-overlapping model shard.",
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
    multispecies = sorted(
        (g, s)
        for g, s in set((genus[v], species[v]) for v in vouchers)
        if g in MULTISPECIES_GENERA
    )
    counts = defaultdict(set)
    for v in vouchers:
        counts[genus[v]].add(species[v])
    for g in MULTISPECIES_GENERA:
        if len(counts[g]) < 2:
            raise RuntimeError(f"expected multiple species for {g}, got {counts[g]}")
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
    write_csv(OUT / "loso_partition_manifest.csv", fold_rows)
    experiment_cfg = {
        "status": "running",
        "design": "leave-one-species-out for 11 species in 5 multispecies Fabaceae genera",
        "independent_calibration": "test fold f; calibration fold (f+1)%5 from the same model; train on remaining three known folds",
        "unknown_species_excluded_from_training_validation_calibration": True,
        "known_fold_assignment": "StratifiedGroupKFold by genus, groups=duplicate_component, seed=1907",
        "models_planned": len(multispecies) * 5,
        "outer_folds_per_species": 5,
        "held_species": [{"genus": g, "species": s} for g, s in multispecies],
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
    (OUT / "loso_config.json").write_text(
        json.dumps(experiment_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    model_specs = []
    for g, s in multispecies:
        unknown = {v for v in vouchers if genus[v] == g and species[v] == s}
        known = set(vouchers) - unknown
        for test_fold in range(5):
            cal_fold = (test_fold + 1) % 5
            test_known = {v for v in known if fold_map[v] == test_fold}
            calibration = {v for v in known if fold_map[v] == cal_fold}
            training = {v for v in known if fold_map[v] not in {test_fold, cal_fold}}
            if not test_known or not calibration or not training:
                raise RuntimeError(f"empty role in {g}/{s}/fold{test_fold}")
            model_id = f"loso_{safe(g)}_{safe(s)}_f{test_fold}"
            model_specs.append(
                {
                    "model_id": model_id,
                    "genus": g,
                    "species": s,
                    "test_fold": test_fold,
                    "calibration_fold": cal_fold,
                    "training_vouchers": training,
                    "test_known_vouchers": test_known,
                    "calibration_vouchers": calibration,
                    "unknown_vouchers": unknown,
                }
            )
    if args.start_model_index < 0 or args.start_model_index >= len(model_specs):
        raise ValueError(f"start-model-index must be in [0, {len(model_specs) - 1}]")
    for model_order, spec in enumerate(model_specs):
        spec["model_order"] = model_order
    model_specs = model_specs[args.start_model_index :]
    if args.limit_models:
        model_specs = model_specs[: args.limit_models]
    model_infos, per_model_scores = [], {}
    for i, spec in enumerate(model_specs, 1):
        model_id = spec["model_id"]
        training, val = split_validation(
            spec["training_vouchers"],
            genus,
            component,
            TRAINING_SEED + spec["model_order"] + 1,
        )
        classes = class_set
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
                "genus_held_for_species_test": spec["genus"],
                "species_held_out": spec["species"],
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
            f"LOS0_MODEL_DONE {i}/{len(model_specs)} {model_id} epoch={info['best_epoch']} seconds={info['seconds']:.1f}",
            flush=True,
        )
    if args.limit_models:
        print(
            json.dumps(
                {
                    "status": "partial_pilot_complete",
                    "models_completed": len(model_infos),
                    "device": str(DEVICE),
                    "output": str(OUT),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # Assemble per-model thresholds from the independent calibration fold and apply to test/unknown vouchers.
    decisions = []
    summary = []
    full_specs = [
        {
            "model_id": f"loso_{safe(g)}_{safe(s)}_f{f}",
            "genus": g,
            "species": s,
            "test_fold": f,
            "calibration_fold": (f + 1) % 5,
            "unknown_vouchers": {
                v for v in vouchers if genus[v] == g and species[v] == s
            },
            "test_known_vouchers": {
                v
                for v in vouchers
                if genus[v] != g or species[v] != s
                if fold_map[v] == f
            },
            "calibration_vouchers": {
                v
                for v in vouchers
                if genus[v] != g or species[v] != s
                if fold_map[v] == (f + 1) % 5
            },
        }
        for g, s in multispecies
        for f in range(5)
    ]
    all_model_score = {}
    for spec in full_specs:
        mid = spec["model_id"]
        score_path = OUT / "scores" / f"{mid}.json"
        if not score_path.exists():
            raise RuntimeError(
                f"missing scores for {mid}; run without --limit-models to finish all models"
            )
        all_model_score[mid] = json.loads(score_path.read_text(encoding="utf-8"))
    for held_g, held_s in multispecies:
        held_specs = {
            v for v in vouchers if genus[v] == held_g and species[v] == held_s
        }
        u_decisions = defaultdict(lambda: defaultdict(list))
        k_decisions = defaultdict(lambda: defaultdict(list))
        for f in range(5):
            mid = f"loso_{safe(held_g)}_{safe(held_s)}_f{f}"
            cal_fold = (f + 1) % 5
            cal_v = sorted(
                v
                for v in vouchers
                if (genus[v], species[v]) != (held_g, held_s)
                and fold_map[v] == cal_fold
            )
            test_v = sorted(
                v
                for v in vouchers
                if (genus[v], species[v]) != (held_g, held_s) and fold_map[v] == f
            )
            if not cal_v or not test_v:
                raise RuntimeError(f"empty calibration/test role for {mid}")
            cal_map = all_model_score[mid]
            eval_map = all_model_score[mid]
            for method in METHODS:
                cal = [cal_map[v][method] for v in cal_v]
                for target in TARGETS:
                    tau = calibration_threshold(cal, target)
                    for role, vals in (
                        ("known", test_v),
                        ("unknown_species", sorted(held_specs)),
                    ):
                        for v in vals:
                            rec = eval_map[v]
                            accepted = int(rec[method] >= tau)
                            is_correct = int(
                                rec["predicted_genus"] == rec["true_genus"]
                            )
                            if role == "known":
                                outcome = (
                                    "correct_accepted"
                                    if accepted and is_correct
                                    else (
                                        "wrong_genus_accepted"
                                        if accepted
                                        else "rejected"
                                    )
                                )
                                k_decisions[(method, target)][v].append(
                                    (accepted, accepted * is_correct)
                                )
                            else:
                                outcome = (
                                    "correct_genus_assigned"
                                    if accepted and rec["predicted_genus"] == held_g
                                    else (
                                        "wrong_genus_assigned"
                                        if accepted
                                        else "rejected"
                                    )
                                )
                                u_decisions[(method, target)][v].append(outcome)
                            decisions.append(
                                {
                                    "held_genus": held_g,
                                    "held_species": held_s,
                                    "model_id": mid,
                                    "test_fold": f,
                                    "calibration_fold": cal_fold,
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
                                    "correct_genus": (
                                        int(rec["predicted_genus"] == held_g)
                                        if role == "unknown_species"
                                        else is_correct
                                    ),
                                }
                            )
        for method in METHODS:
            for target in TARGETS:
                unknown_vals = u_decisions[(method, target)]
                n_dec = sum(len(x) for x in unknown_vals.values())
                n_corr = sum(
                    sum(y == "correct_genus_assigned" for y in x)
                    for x in unknown_vals.values()
                )
                n_wrong = sum(
                    sum(y == "wrong_genus_assigned" for y in x)
                    for x in unknown_vals.values()
                )
                n_rej = sum(
                    sum(y == "rejected" for y in x) for x in unknown_vals.values()
                )
                known_vals = [
                    x for vs in k_decisions[(method, target)].values() for x in vs
                ]
                kn = len(known_vals)
                ka = sum(x[0] for x in known_vals)
                kc = sum(x[1] for x in known_vals)
                per_voucher = {
                    v: (
                        sum(y == "correct_genus_assigned" for y in x) / max(1, len(x)),
                        sum(y == "wrong_genus_assigned" for y in x) / max(1, len(x)),
                        sum(y == "rejected" for y in x) / max(1, len(x)),
                    )
                    for v, x in unknown_vals.items()
                }
                bootstrap_seed = BOOT_SEED + len(summary)
                rng = np.random.default_rng(bootstrap_seed)
                boot = np.empty((BOOTSTRAP_REPLICATES, 3), dtype=float)
                pv = sorted(per_voucher)
                for b in range(BOOTSTRAP_REPLICATES):
                    ix = rng.integers(0, len(pv), size=len(pv))
                    boot[b] = np.mean([per_voucher[pv[j]] for j in ix], axis=0)
                ci = np.quantile(boot, [0.025, 0.975], axis=0)
                summary.append(
                    {
                        "held_genus": held_g,
                        "held_species": held_s,
                        "method": method,
                        "target": target,
                        "unknown_vouchers": len(unknown_vals),
                        "unknown_model_decisions": n_dec,
                        "correct_genus_assignment_rate": n_corr / max(1, n_dec),
                        "correct_genus_ci_low": ci[0, 0],
                        "correct_genus_ci_high": ci[1, 0],
                        "wrong_genus_assignment_rate": n_wrong / max(1, n_dec),
                        "wrong_genus_ci_low": ci[0, 1],
                        "wrong_genus_ci_high": ci[1, 1],
                        "rejection_rate": n_rej / max(1, n_dec),
                        "rejection_ci_low": ci[0, 2],
                        "rejection_ci_high": ci[1, 2],
                        "unknown_acceptance_rate": (n_corr + n_wrong) / max(1, n_dec),
                        "known_vouchers": len(k_decisions[(method, target)]),
                        "known_model_decisions": kn,
                        "known_acceptance_observed": ka / max(1, kn),
                        "known_correctly_accepted": kc / max(1, kn),
                        "known_accuracy_among_accepted": kc / max(1, ka),
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_seed": bootstrap_seed,
                        "calibration": "same-model separate fold; test fold excluded from train and calibration",
                    }
                )
    write_csv(OUT / "loso_decisions.csv", decisions)
    write_csv(OUT / "loso_species_summary.csv", summary)
    write_csv(OUT / "loso_model_manifest.csv", model_infos)
    audit = {
        "status": "complete",
        "models_completed": len(model_infos),
        "models_expected": len(multispecies) * 5,
        "held_species": len(multispecies),
        "methods": METHODS,
        "targets": TARGETS,
        "device": str(DEVICE),
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed_base": BOOT_SEED,
            "per_summary_row_seed": "seed_base + row index",
            "unit": "voucher within held species",
        },
        "batch_size": args.batch_size,
        "partition_seed": PARTITION_SEED,
        "training_seed": TRAINING_SEED,
        "calibration": "independent same-model fold",
        "results": {},
        "dataset_manifest_sha256": file_hash(MANIFEST),
    }
    for p in sorted(OUT.glob("*.csv")):
        audit["results"][p.name] = {
            "rows": sum(1 for _ in p.open(encoding="utf-8")) - 1,
            "bytes": p.stat().st_size,
            "sha256": file_hash(p),
        }
    (OUT / "loso_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    cfg = json.loads((OUT / "loso_config.json").read_text(encoding="utf-8"))
    cfg["status"] = "complete"
    (OUT / "loso_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "models": len(model_infos),
                "held_species": len(multispecies),
                "summary_rows": len(summary),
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
