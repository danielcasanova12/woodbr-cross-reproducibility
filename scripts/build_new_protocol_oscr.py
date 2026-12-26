#!/usr/bin/env python3
"""Compute continuous OSCR separately from voucher-hierarchical intervals.

Input is the per-voucher all-image score table from the audited LOSO/LOGO
training runs. Models are resampled within the held-out taxonomic unit; LOSO
also resamples species within genus. These intervals therefore describe model
and holdout-unit variation, not the specimen-level intervals in the FAR tables.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
GRID = np.linspace(0.0, 1.0, 101)
METHODS = ("msp", "energy")
BOOTSTRAPS = 2000
SEED_BASE = 20261211


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def curve(
    scores: np.ndarray,
    predicted: np.ndarray,
    actual: np.ndarray,
    roles: np.ndarray,
    genera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(scores) & np.isin(
        roles, ("known", "unknown_species", "unknown_genus")
    )
    unknown = valid & (roles != "known")
    known = valid & (roles == "known")
    if not unknown.any() or not known.any():
        raise ValueError("Model/method lacks known or unknown vouchers")
    score = scores[valid].astype(np.float64)
    is_unknown = roles[valid] != "known"
    correct_known = (~is_unknown) & (predicted[valid] == actual[valid])
    unknown_genera, unknown_counts = np.unique(
        genera[valid][is_unknown], return_counts=True
    )
    genus_weight = {
        g: 1.0 / (len(unknown_genera) * int(n))
        for g, n in zip(unknown_genera, unknown_counts)
    }
    weights = np.asarray(
        [
            genus_weight[g] if flag else 0.0
            for g, flag in zip(genera[valid], is_unknown)
        ],
        dtype=np.float64,
    )
    order = np.argsort(-score, kind="mergesort")
    sorted_score = score[order]
    sorted_unknown = is_unknown[order].astype(np.int64)
    sorted_correct = correct_known[order].astype(np.int64)
    sorted_weights = weights[order]
    micro_x, macro_x, ccr = [0.0], [0.0], [0.0]
    n_unknown, n_known = int(unknown.sum()), int(known.sum())
    cumulative_unknown = cumulative_correct = 0
    cumulative_macro = 0.0
    i = 0
    while i < len(sorted_score):
        j = i + 1
        while j < len(sorted_score) and sorted_score[j] == sorted_score[i]:
            j += 1
        cumulative_unknown += int(sorted_unknown[i:j].sum())
        cumulative_correct += int(sorted_correct[i:j].sum())
        cumulative_macro += float(sorted_weights[i:j].sum())
        micro_x.append(cumulative_unknown / n_unknown)
        macro_x.append(cumulative_macro)
        ccr.append(cumulative_correct / n_known)
        i = j

    def collapse(x: list[float]) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.asarray(x, dtype=np.float64), np.asarray(ccr, dtype=np.float64)
        unique = np.unique(xa)
        highest = np.asarray([ya[xa == value].max() for value in unique])
        return unique, highest

    micro_unique, micro_ccr = collapse(micro_x)
    macro_unique, macro_ccr = collapse(macro_x)
    micro_grid = np.interp(GRID, micro_unique, micro_ccr)
    macro_grid = np.interp(GRID, macro_unique, macro_ccr)
    auc = np.asarray(
        [np.trapz(micro_ccr, micro_unique), np.trapz(macro_ccr, macro_unique)],
        dtype=np.float64,
    )
    return micro_grid, macro_grid, GRID.copy(), auc


def task_rows(task: str, decisions_path: Path) -> tuple[list[dict], dict, dict]:
    rows = [r for r in read_csv(decisions_path) if float(r["target"]) == 0.95]
    expected_models = 55 if task == "loso" else 70
    model_ids = sorted({r["model_id"] for r in rows})
    if len(model_ids) != expected_models:
        raise RuntimeError(
            f"{task} requires {expected_models} models; found {len(model_ids)}"
        )
    model_curves: dict[tuple[str, str], dict] = {}
    metadata: dict[str, dict] = {}
    auc_rows = []
    for model_id in model_ids:
        model_rows = [r for r in rows if r["model_id"] == model_id]
        held_genus = model_rows[0]["held_genus"]
        held_unit = model_rows[0]["held_species"] if task == "loso" else held_genus
        fold_values = {int(r["test_fold"]) for r in model_rows}
        if len(fold_values) != 1:
            raise RuntimeError(f"Inconsistent test fold within {task}/{model_id}")
        metadata[model_id] = {
            "held_genus": held_genus,
            "held_unit": held_unit,
            "fold": next(iter(fold_values)),
        }
        for method in METHODS:
            selected = [r for r in model_rows if r["method"] == method]
            cells = [(r["role"], r["voucher_id"]) for r in selected]
            if len(cells) != len(set(cells)):
                raise RuntimeError(
                    f"Duplicate voucher score for {task}/{model_id}/{method}"
                )
            roles = np.asarray([r["role"] for r in selected], dtype=str)
            scores = np.asarray([float(r["score"]) for r in selected], dtype=np.float64)
            predicted = np.asarray([r["predicted_genus"] for r in selected], dtype=str)
            actual = np.asarray([r["true_genus"] for r in selected], dtype=str)
            genera = actual.copy()
            micro, macro, _, aucs = curve(scores, predicted, actual, roles, genera)
            model_curves[(model_id, method)] = {
                "micro": micro,
                "macro": macro,
                "micro_auc": float(aucs[0]),
                "macro_auc": float(aucs[1]),
            }
            auc_rows.append(
                {
                    "protocol": task,
                    "model_id": model_id,
                    "held_genus": held_genus,
                    "held_unit": held_unit,
                    "test_fold": metadata[model_id]["fold"],
                    "method": method,
                    "oscr_auc_micro": float(aucs[0]),
                    "oscr_auc_macro": float(aucs[1]),
                    "known_vouchers": int((roles == "known").sum()),
                    "unknown_vouchers": int((roles != "known").sum()),
                    "unknown_acceptance_direction": "score >= swept threshold",
                    "known_correctness": "predicted_genus == true_genus",
                }
            )
    return auc_rows, model_curves, metadata


def unit_curves(
    task: str, method: str, curves: dict, metadata: dict
) -> tuple[list[str], dict]:
    # First average the five held-out folds within each taxonomic unit.
    nested = defaultdict(lambda: defaultdict(list))
    for (model_id, curve_method), values in curves.items():
        if curve_method != method:
            continue
        meta = metadata[model_id]
        nested[meta["held_genus"]][meta["held_unit"]].append(values)
    units: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for genus, children in nested.items():
        units[genus] = {}
        for unit, reps in children.items():
            folds = [
                metadata[mid]["fold"]
                for (mid, m) in curves
                if m == method
                and metadata[mid]["held_genus"] == genus
                and metadata[mid]["held_unit"] == unit
            ]
            if len(reps) != 5 or sorted(folds) != [0, 1, 2, 3, 4]:
                raise RuntimeError(f"Expected five fold models for {task}/{unit}")
            units[genus][unit] = {
                axis: np.mean(np.stack([rep[axis] for rep in reps]), axis=0)
                for axis in ("micro", "macro")
            }
    if task == "logo" and (
        len(units) != 14 or any(len(children) != 1 for children in units.values())
    ):
        raise RuntimeError(
            "LOGO OSCR hierarchy must contain 14 held genera × five folds"
        )
    if task == "loso" and (
        len(units) != 5 or sum(len(children) for children in units.values()) != 11
    ):
        raise RuntimeError(
            "LOSO OSCR hierarchy must contain five genera and eleven held species"
        )
    return sorted(units), units


def bootstrap_curves(task: str, units: dict, seed: int, axis: str) -> np.ndarray:
    genera = sorted(units)
    rng = np.random.default_rng(seed)
    out = np.empty((BOOTSTRAPS, len(GRID)), dtype=np.float32)
    for b in range(BOOTSTRAPS):
        if task == "loso" and axis == "micro":
            # Equal weight per held species; each species curve averages its
            # five paired partition folds before the species bootstrap.
            all_units = [(g, u) for g in genera for u in sorted(units[g])]
            selected = rng.choice(len(all_units), size=len(all_units), replace=True)
            curves = [
                units[all_units[int(i)][0]][all_units[int(i)][1]]["micro"]
                for i in selected
            ]
            out[b] = np.mean(np.stack(curves), axis=0)
            continue
        drawn_genera = rng.choice(genera, size=len(genera), replace=True)
        per_genus = []
        for genus in drawn_genera:
            children = sorted(units[genus])
            sampled_units = (
                rng.choice(children, size=len(children), replace=True)
                if task == "loso"
                else [children[0]]
            )
            curves = [units[genus][child][axis] for child in sampled_units]
            per_genus.append(np.mean(np.stack(curves), axis=0))
        out[b] = np.mean(np.stack(per_genus), axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", nargs="+", choices=("loso", "logo"), default=("loso", "logo")
    )
    args = parser.parse_args()
    input_dir = HERE / "new_protocol_outputs"
    all_auc_rows, curve_rows, summaries = [], [], []
    input_hashes = {}
    task_data = {}
    for task in args.tasks:
        decisions_path = input_dir / task / f"{task}_decisions.csv"
        if not decisions_path.is_file():
            raise FileNotFoundError(decisions_path)
        input_hashes[decisions_path.name] = sha256(decisions_path)
        auc_rows, curves, metadata = task_rows(task, decisions_path)
        all_auc_rows.extend(auc_rows)
        task_data[task] = (curves, metadata)
        for method_index, method in enumerate(METHODS):
            genera, units = unit_curves(task, method, curves, metadata)
            all_units = [(g, u) for g in genera for u in sorted(units[g])]
            point = {
                "micro": np.mean(
                    np.stack([units[g][u]["micro"] for g, u in all_units]), axis=0
                ),
                "macro": np.mean(
                    np.stack(
                        [
                            np.mean(
                                np.stack(
                                    [units[g][u]["macro"] for u in sorted(units[g])]
                                ),
                                axis=0,
                            )
                            for g in genera
                        ]
                    ),
                    axis=0,
                ),
            }
            for axis_index, (axis, output_axis) in enumerate(
                (
                    ("micro", "unknown_fpr_micro_model_mean"),
                    ("macro", "unknown_far_macro_by_genus"),
                )
            ):
                bootstrap_seed = (
                    SEED_BASE
                    + 1000 * (0 if task == "loso" else 1)
                    + method_index * 10
                    + axis_index
                )
                bootstrap = bootstrap_curves(task, units, bootstrap_seed, axis)
                low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
                auc_mean = float(np.trapz(point[axis], GRID))
                auc_boot = np.trapz(bootstrap, GRID, axis=1)
                auc_ci = np.quantile(auc_boot, [0.025, 0.975])
                summaries.append(
                    {
                        "protocol": task,
                        "method": method,
                        "x_axis": output_axis,
                        "models": len([k for k in curves if k[1] == method]),
                        "held_genera": len(genera),
                        "held_taxonomic_units": sum(len(units[g]) for g in genera),
                        "mean_oscr_auc": auc_mean,
                        "ci95_low_holdout_unit_bootstrap": float(auc_ci[0]),
                        "ci95_high_holdout_unit_bootstrap": float(auc_ci[1]),
                        "bootstrap_replicates": BOOTSTRAPS,
                        "bootstrap_seed": bootstrap_seed,
                        "bootstrap_unit": (
                            "held taxonomic unit; five folds averaged within each unit; genus→species for LOSO genus-macro"
                        ),
                    }
                )
                for x, y, lo, hi in zip(GRID, point[axis], low, high):
                    curve_rows.append(
                        {
                            "protocol": task,
                            "method": method,
                            "x_axis": output_axis,
                            "unknown_acceptance": float(x),
                            "known_correctly_classified_accepted": float(y),
                            "ci95_low_holdout_unit_bootstrap": float(lo),
                            "ci95_high_holdout_unit_bootstrap": float(hi),
                            "bootstrap_replicates": BOOTSTRAPS,
                            "bootstrap_seed": bootstrap_seed,
                            "bootstrap_unit": "held taxonomic unit; five folds averaged within unit",
                        }
                    )
    out_auc = HERE / "new_protocol_oscr_model_auc.csv"
    out_curve = HERE / "new_protocol_oscr_curves.csv"
    out_summary = HERE / "new_protocol_oscr_auc_summary.csv"
    write_csv(out_auc, all_auc_rows)
    write_csv(out_curve, curve_rows)
    write_csv(out_summary, summaries)
    report = {
        "status": "partial" if set(args.tasks) != {"loso", "logo"} else "complete",
        "protocols": list(args.tasks),
        "model_auc_rows": len(all_auc_rows),
        "curve_rows": len(curve_rows),
        "summary_rows": len(summaries),
        "methods": list(METHODS),
        "targets_used_for_score_roster": [0.95],
        "oscr_definition": "score-threshold sweep; unknown acceptance/FPR on x, known correctly classified and accepted on y; ties enter together",
        "micro_x": "per-model unknown FPR, averaged equally across held species (LOSO) or held genera (LOGO); raw scores are not pooled across models",
        "macro_x": "unweighted mean unknown acceptance by held genus after averaging held species within genus for LOSO",
        "uncertainty": "2,000 held-unit bootstrap replicates; micro resamples held units equally, genus-macro resamples genus then species in LOSO; five fold curves are averaged within each unit. Separate from voucher-hierarchical FAR/known intervals.",
        "input_sha256": input_hashes,
        "output_sha256": {p.name: sha256(p) for p in (out_auc, out_curve, out_summary)},
        "outputs": [out_auc.name, out_curve.name, out_summary.name],
    }
    audit_path = HERE / "new_protocol_oscr_audit.json"
    audit_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
