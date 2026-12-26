#!/usr/bin/env python3
"""Independently audit and summarize completed LOSO/LOGO outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "new_protocol_outputs"
LOSO_DIR = INPUT / "loso"
LOGO_DIR = INPUT / "logo"
BASE_RATES = ROOT / "unknown_genus_rates_95.csv"
BOOTSTRAPS = 2000
SEED = 20261210
TARGETS = (0.90, 0.95, 0.99)
REJECT = "REJECTED"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def target_of(row: dict[str, str]) -> float:
    return float(row["target"])


def auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = ((i + 1) + j) / 2.0  # Ranks are one-based.
        rank_sum += average_rank * sum(label for _, label in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def ci(values: np.ndarray) -> tuple[float, float]:
    return tuple(float(x) for x in np.quantile(values, [0.025, 0.975]))


def nested_bootstrap_loso(tree, seed: int) -> dict[str, dict[str, tuple[float, float]]]:
    """Genus -> species -> voucher bootstrap, preserving the five model decisions per voucher."""
    rng = np.random.default_rng(seed)
    genera = sorted(tree)
    species_by_genus = {g: sorted(tree[g]) for g in genera}
    point_species = {
        g: {
            s: np.mean(np.stack(list(tree[g][s].values())), axis=0)
            for s in species_by_genus[g]
        }
        for g in genera
    }
    point_genus = {
        g: np.mean(np.stack(list(point_species[g].values())), axis=0) for g in genera
    }
    all_leaves = [
        v for g in genera for s in species_by_genus[g] for v in tree[g][s].values()
    ]
    point = {
        "macro_genus": np.mean(np.stack(list(point_genus.values())), axis=0),
        "macro_species": np.mean(
            np.stack(
                [point_species[g][s] for g in genera for s in species_by_genus[g]]
            ),
            axis=0,
        ),
        "voucher_weighted": np.mean(np.stack(all_leaves), axis=0),
    }
    boot = {
        name: np.empty((BOOTSTRAPS, len(point["macro_genus"])), dtype=float)
        for name in point
    }
    for b in range(BOOTSTRAPS):
        sampled_genera = rng.choice(genera, size=len(genera), replace=True)
        genus_stats, species_stats, sampled_vouchers = [], [], []
        for genus in sampled_genera:
            species = species_by_genus[genus]
            sampled_species = rng.choice(species, size=len(species), replace=True)
            one_genus_species = []
            for sp in sampled_species:
                ids = sorted(tree[genus][sp])
                sampled_ids = rng.choice(ids, size=len(ids), replace=True)
                leaves = np.stack([tree[genus][sp][vid] for vid in sampled_ids])
                mean_vector = leaves.mean(axis=0)
                one_genus_species.append(mean_vector)
                species_stats.append(mean_vector)
                sampled_vouchers.extend(leaves)
            genus_stats.append(np.mean(np.stack(one_genus_species), axis=0))
        boot["macro_genus"][b] = np.mean(np.stack(genus_stats), axis=0)
        boot["macro_species"][b] = np.mean(np.stack(species_stats), axis=0)

        # Keep whole genus clusters in the outer resample. The pooled
        # voucher-weighted statistic is then computed across all resampled
        # vouchers, preserving dependence within genus and species.
        boot["voucher_weighted"][b] = np.mean(np.stack(sampled_vouchers), axis=0)
    return {
        name: {
            "point": tuple(float(x) for x in point[name]),
            "ci_low": tuple(float(x) for x in np.quantile(boot[name], 0.025, axis=0)),
            "ci_high": tuple(float(x) for x in np.quantile(boot[name], 0.975, axis=0)),
            "bootstrap_values": boot[name],
        }
        for name in point
    }


def nested_bootstrap_logo(tree, seed: int) -> dict[str, dict[str, tuple[float, ...]]]:
    """Genus -> voucher bootstrap; unknown decisions within each voucher remain paired."""
    rng = np.random.default_rng(seed)
    genera = sorted(tree)
    leaves = [v for g in genera for v in tree[g].values()]
    point_by_genus = {
        g: np.mean(np.stack(list(tree[g].values())), axis=0) for g in genera
    }
    point = {
        "macro_genus": np.mean(np.stack(list(point_by_genus.values())), axis=0),
        "voucher_weighted": np.mean(np.stack(leaves), axis=0),
    }
    boot = {
        name: np.empty((BOOTSTRAPS, len(point["macro_genus"])), dtype=float)
        for name in point
    }
    for b in range(BOOTSTRAPS):
        sampled_genera = rng.choice(genera, size=len(genera), replace=True)
        genus_stats, sampled_vouchers = [], []
        for genus in sampled_genera:
            ids = sorted(tree[genus])
            sampled_ids = rng.choice(ids, size=len(ids), replace=True)
            selected = [tree[genus][vid] for vid in sampled_ids]
            genus_stats.append(np.mean(np.stack(selected), axis=0))
            sampled_vouchers.extend(selected)
        boot["macro_genus"][b] = np.mean(np.stack(genus_stats), axis=0)
        boot["voucher_weighted"][b] = np.mean(np.stack(sampled_vouchers), axis=0)
    return {
        name: {
            "point": tuple(float(x) for x in point[name]),
            "ci_low": tuple(float(x) for x in np.quantile(boot[name], 0.025, axis=0)),
            "ci_high": tuple(float(x) for x in np.quantile(boot[name], 0.975, axis=0)),
            "bootstrap_values": boot[name],
        }
        for name in point
    }


def vector_for_loso_outcome(outcome: str) -> tuple[float, float, float]:
    mapping = {
        "correct_genus_assigned": (1.0, 0.0, 0.0),
        "wrong_genus_assigned": (0.0, 1.0, 0.0),
        "rejected": (0.0, 0.0, 1.0),
    }
    if outcome not in mapping:
        raise RuntimeError(f"Unexpected LOSO unknown outcome: {outcome}")
    return mapping[outcome]


def make_loso_tree(rows, method, target):
    grouped = defaultdict(list)
    seen = set()
    model_ids = set()
    for row in rows:
        if (
            row["method"] != method
            or target_of(row) != target
            or row["role"] != "unknown_species"
        ):
            continue
        key = (row["model_id"], row["voucher_id"])
        if key in seen:
            raise RuntimeError(f"Duplicate LOSO unknown decision: {key}")
        seen.add(key)
        model_ids.add(row["model_id"])
        grouped[(row["held_genus"], row["held_species"], row["voucher_id"])].append(row)
    tree = defaultdict(lambda: defaultdict(dict))
    detail = []
    for (genus, species, voucher), items in sorted(grouped.items()):
        folds = sorted(int(r["test_fold"]) for r in items)
        if len(items) != 5 or folds != [0, 1, 2, 3, 4]:
            raise RuntimeError(
                f"Expected five paired LOSO fold decisions: {genus}/{species}/{voucher}: {folds}"
            )
        vectors = np.array(
            [vector_for_loso_outcome(r["outcome"]) for r in items], dtype=float
        )
        leaf = vectors.mean(axis=0)
        tree[genus][species][voucher] = leaf
        detail.append(
            {
                "held_genus": genus,
                "held_species": species,
                "voucher_id": voucher,
                "method": method,
                "target": target,
                "model_decisions": len(items),
                "correct_genus_accepted_fraction": leaf[0],
                "wrong_genus_accepted_fraction": leaf[1],
                "rejected_fraction": leaf[2],
                "any_known_genus_acceptance_fraction": leaf[0] + leaf[1],
            }
        )
    return {g: dict(sps) for g, sps in tree.items()}, detail, model_ids


def make_logo_unknown_tree(rows, method, target):
    grouped = defaultdict(list)
    seen = set()
    model_ids = set()
    for row in rows:
        if (
            row["method"] != method
            or target_of(row) != target
            or row["role"] != "unknown_genus"
        ):
            continue
        key = (row["model_id"], row["voucher_id"])
        if key in seen:
            raise RuntimeError(f"Duplicate LOGO unknown decision: {key}")
        seen.add(key)
        model_ids.add(row["model_id"])
        grouped[(row["held_genus"], row["voucher_id"])].append(row)
    tree = defaultdict(dict)
    for (genus, voucher), items in sorted(grouped.items()):
        folds = sorted(int(r["test_fold"]) for r in items)
        if len(items) != 5 or folds != [0, 1, 2, 3, 4]:
            raise RuntimeError(
                f"Expected five paired LOGO folds: {genus}/{voucher}: {folds}"
            )
        accepted = []
        for r in items:
            outcome = r["outcome"]
            if outcome == "false_acceptance":
                accepted.append(1.0)
            elif outcome == "rejected":
                accepted.append(0.0)
            else:
                raise RuntimeError(f"Unexpected LOGO unknown outcome: {outcome}")
            if r["predicted_genus"] == genus:
                raise RuntimeError(
                    f"Held-out LOGO genus appears in output classes: {genus}/{voucher}"
                )
        tree[genus][voucher] = np.array(
            [np.mean(accepted), 1 - np.mean(accepted)], dtype=float
        )
    return {g: dict(vs) for g, vs in tree.items()}, model_ids


def make_known_tree(rows, method, target):
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        if (
            row["method"] != method
            or target_of(row) != target
            or row["role"] != "known"
        ):
            continue
        key = (row["model_id"], row["voucher_id"])
        if key in seen:
            raise RuntimeError(f"Duplicate known decision: {key}")
        seen.add(key)
        grouped[(row["true_genus"], row["voucher_id"])].append(row)
    tree = defaultdict(dict)
    for (genus, voucher), items in sorted(grouped.items()):
        vecs = []
        for row in items:
            outcome = row["outcome"]
            if outcome in {"correct_accepted", "correctly_accepted"}:
                vecs.append((1.0, 0.0, 0.0))
            elif outcome == "wrong_genus_accepted":
                vecs.append((0.0, 1.0, 0.0))
            elif outcome == "rejected":
                vecs.append((0.0, 0.0, 1.0))
            else:
                raise RuntimeError(f"Unexpected known outcome: {outcome}")
        tree[genus][voucher] = np.mean(np.asarray(vecs, dtype=float), axis=0)
    return {g: dict(vs) for g, vs in tree.items()}, len(seen)


def write_loso_outputs(decisions, species_summary):
    overall, voucher_detail = [], []
    cats = [
        "corretamente_atribuido_ao_genero",
        "incorretamente_aceito_em_genero_conhecido",
        "rejeitado",
    ]
    for method in ("msp", "energy"):
        for target in TARGETS:
            tree, details, model_ids = make_loso_tree(decisions, method, target)
            if len(model_ids) != 55:
                raise RuntimeError(
                    f"LOSO {method}/{target}: expected 55 model IDs, found {len(model_ids)}"
                )
            voucher_detail.extend(details)
            results = nested_bootstrap_loso(
                tree, SEED + int(target * 100) + (0 if method == "msp" else 1000)
            )
            known_tree, known_n = make_known_tree(decisions, method, target)
            known_results = nested_bootstrap_logo(
                known_tree,
                SEED + int(target * 100) + (3000 if method == "msp" else 4000),
            )
            for aggregation, result in results.items():
                point = result["point"]
                low, high = result["ci_low"], result["ci_high"]
                row = {
                    "method": method,
                    "target": target,
                    "aggregation": aggregation,
                    "unknown_species": sum(
                        len(vs) for sps in tree.values() for vs in sps.values()
                    ),
                    "unknown_voucher_folds": 5,
                    "bootstrap_replicates": BOOTSTRAPS,
                    "bootstrap_hierarchy": "genus -> species -> voucher; five model decisions averaged within voucher",
                }
                for i, cat in enumerate(cats):
                    row[cat + "_rate"] = point[i]
                    row[cat + "_ci95_low"] = low[i]
                    row[cat + "_ci95_high"] = high[i]
                accept_low, accept_high = ci(
                    result["bootstrap_values"][:, 0] + result["bootstrap_values"][:, 1]
                )
                row["any_known_genus_acceptance_rate"] = point[0] + point[1]
                row["any_known_genus_acceptance_ci95_low"] = accept_low
                row["any_known_genus_acceptance_ci95_high"] = accept_high
                known_macro_accept = (
                    known_results["macro_genus"]["bootstrap_values"][:, 0]
                    + known_results["macro_genus"]["bootstrap_values"][:, 1]
                )
                known_weighted_accept = (
                    known_results["voucher_weighted"]["bootstrap_values"][:, 0]
                    + known_results["voucher_weighted"]["bootstrap_values"][:, 1]
                )
                known_macro_accept_ci = ci(known_macro_accept)
                known_weighted_accept_ci = ci(known_weighted_accept)
                row.update(
                    {
                        "known_model_decisions": known_n,
                        "known_genus_macro_acceptance": known_results["macro_genus"][
                            "point"
                        ][0]
                        + known_results["macro_genus"]["point"][1],
                        "known_genus_macro_acceptance_ci95_low": known_macro_accept_ci[
                            0
                        ],
                        "known_genus_macro_acceptance_ci95_high": known_macro_accept_ci[
                            1
                        ],
                        "known_voucher_weighted_acceptance": known_results[
                            "voucher_weighted"
                        ]["point"][0]
                        + known_results["voucher_weighted"]["point"][1],
                        "known_voucher_weighted_acceptance_ci95_low": known_weighted_accept_ci[
                            0
                        ],
                        "known_voucher_weighted_acceptance_ci95_high": known_weighted_accept_ci[
                            1
                        ],
                        "known_correctly_accepted_macro_genus": known_results[
                            "macro_genus"
                        ]["point"][0],
                        "known_correctly_accepted_macro_genus_ci95_low": known_results[
                            "macro_genus"
                        ]["ci_low"][0],
                        "known_correctly_accepted_macro_genus_ci95_high": known_results[
                            "macro_genus"
                        ]["ci_high"][0],
                        "known_correctly_accepted_voucher_weighted": known_results[
                            "voucher_weighted"
                        ]["point"][0],
                        "known_correctly_accepted_voucher_weighted_ci95_low": known_results[
                            "voucher_weighted"
                        ][
                            "ci_low"
                        ][
                            0
                        ],
                        "known_correctly_accepted_voucher_weighted_ci95_high": known_results[
                            "voucher_weighted"
                        ][
                            "ci_high"
                        ][
                            0
                        ],
                    }
                )
                overall.append(row)
    # Recompute every training-script species row from the raw decisions.
    source_keys = set()
    for row in species_summary:
        method, target = row["method"], target_of(row)
        genus, species = row["held_genus"], row["held_species"]
        key = (genus, species, method, target)
        if key in source_keys:
            raise RuntimeError(f"Duplicate LOSO species summary key: {key}")
        source_keys.add(key)
        unknown = [
            r
            for r in decisions
            if r["held_genus"] == genus
            and r["held_species"] == species
            and r["method"] == method
            and target_of(r) == target
            and r["role"] == "unknown_species"
        ]
        known = [
            r
            for r in decisions
            if r["held_genus"] == genus
            and r["held_species"] == species
            and r["method"] == method
            and target_of(r) == target
            and r["role"] == "known"
        ]
        n_unknown, n_known = len(unknown), len(known)
        if not n_unknown or not n_known:
            raise RuntimeError(f"LOSO summary has empty prediction roster: {key}")
        observed = {
            "unknown_vouchers": len({r["voucher_id"] for r in unknown}),
            "unknown_model_decisions": n_unknown,
            "correct_genus_assignment_rate": sum(
                r["outcome"] == "correct_genus_assigned" for r in unknown
            )
            / n_unknown,
            "wrong_genus_assignment_rate": sum(
                r["outcome"] == "wrong_genus_assigned" for r in unknown
            )
            / n_unknown,
            "rejection_rate": sum(r["outcome"] == "rejected" for r in unknown)
            / n_unknown,
            "known_vouchers": len({r["voucher_id"] for r in known}),
            "known_model_decisions": n_known,
            "known_acceptance_observed": sum(int(r["accepted"]) for r in known)
            / n_known,
            "known_correctly_accepted": sum(
                int(r["accepted"]) * int(r["correct_genus"]) for r in known
            )
            / n_known,
            "known_accuracy_among_accepted": sum(
                int(r["accepted"]) * int(r["correct_genus"]) for r in known
            )
            / max(1, sum(int(r["accepted"]) for r in known)),
        }
        for field, value in observed.items():
            source_value = float(row[field])
            if not math.isclose(
                float(value), source_value, rel_tol=1e-10, abs_tol=1e-10
            ):
                raise RuntimeError(
                    f"LOSO raw decisions do not reproduce {field} for {key}: {value} != {source_value}"
                )
        if not math.isclose(
            sum(
                observed[k]
                for k in (
                    "correct_genus_assignment_rate",
                    "wrong_genus_assignment_rate",
                    "rejection_rate",
                )
            ),
            1.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError(f"LOSO species outcomes do not sum to one: {row}")
    expected_source_keys = {
        (r["held_genus"], r["held_species"], r["method"], target_of(r))
        for r in decisions
        if r["role"] == "unknown_species"
    }
    if source_keys != expected_source_keys:
        raise RuntimeError(
            f"LOSO species summary roster mismatch: {len(source_keys)} vs {len(expected_source_keys)}"
        )
    write_csv(ROOT / "loso_voucher_outcomes_audited.csv", voucher_detail)
    write_csv(ROOT / "loso_overall_hierarchical_summary.csv", overall)
    return overall


def write_loso_auroc(decisions):
    """Compute known-vs-unknown AUROC separately inside each LOSO model."""
    groups = defaultdict(list)
    for row in decisions:
        if target_of(row) == 0.95 and row["role"] in {"known", "unknown_species"}:
            groups[(row["model_id"], row["method"])].append(row)
    model_rows = []
    for (model_id, method), items in sorted(groups.items()):
        known = [r for r in items if r["role"] == "known"]
        unknown = [r for r in items if r["role"] == "unknown_species"]
        if not known or not unknown:
            raise RuntimeError(f"LOSO AUROC needs both roles: {model_id}/{method}")
        labels = [1] * len(known) + [0] * len(unknown)
        scores = [float(r["score"]) for r in known + unknown]
        model_rows.append(
            {
                "model_id": model_id,
                "held_genus": items[0]["held_genus"],
                "held_species": items[0]["held_species"],
                "test_fold": int(items[0]["test_fold"]),
                "method": method,
                "target": 0.95,
                "known_vouchers": len({r["voucher_id"] for r in known}),
                "known_decisions": len(known),
                "unknown_vouchers": len({r["voucher_id"] for r in unknown}),
                "unknown_decisions": len(unknown),
                "auroc_known_vs_unknown": auc(labels, scores),
            }
        )
    if len(model_rows) != 110 or {r["method"] for r in model_rows} != {"msp", "energy"}:
        raise RuntimeError(
            f"Expected 55 LOSO models × 2 methods for AUROC; got {len(model_rows)} rows"
        )
    summary_rows = []
    for method in ("msp", "energy"):
        all_values = np.asarray(
            [r["auroc_known_vs_unknown"] for r in model_rows if r["method"] == method],
            dtype=float,
        )
        summary_rows.append(
            {
                "method": method,
                "held_genus": "",
                "held_species": "",
                "n_models": len(all_values),
                "auroc_mean": float(all_values.mean()),
                "auroc_sd_between_models": float(all_values.std(ddof=1)),
                "auroc_median": float(np.median(all_values)),
                "auroc_min": float(all_values.min()),
                "auroc_max": float(all_values.max()),
                "interpretation": "descriptive distribution across independently fitted held-species/fold models",
            }
        )
        species = sorted(
            {r["held_species"] for r in model_rows if r["method"] == method}
        )
        for sp in species:
            vals = np.asarray(
                [
                    r["auroc_known_vs_unknown"]
                    for r in model_rows
                    if r["method"] == method and r["held_species"] == sp
                ],
                dtype=float,
            )
            summary_rows.append(
                {
                    "method": method,
                    "held_genus": next(
                        r["held_genus"] for r in model_rows if r["held_species"] == sp
                    ),
                    "held_species": sp,
                    "n_models": len(vals),
                    "auroc_mean": float(vals.mean()),
                    "auroc_sd_between_models": (
                        float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    ),
                    "auroc_median": float(np.median(vals)),
                    "auroc_min": float(vals.min()),
                    "auroc_max": float(vals.max()),
                    "interpretation": "descriptive held-species subset; five folds",
                }
            )
    write_csv(ROOT / "loso_auroc_by_model.csv", model_rows)
    write_csv(ROOT / "loso_auroc_summary.csv", summary_rows)
    return model_rows, summary_rows


def write_logo_outputs(decisions, genus_summary, overall_summary, base_rows):
    overall, per_genus, destinations, comparisons, auc_rows, auc_summary = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    # Verify per-model AUROC using within-model known test and unknown vouchers.
    by_model_method = defaultdict(list)
    for r in decisions:
        if target_of(r) == 0.95 and r["role"] in {"known", "unknown_genus"}:
            by_model_method[(r["model_id"], r["method"])].append(r)
    for (model, method), items in sorted(by_model_method.items()):
        labels = [1 if r["role"] == "known" else 0 for r in items]
        scores = [float(r["score"]) for r in items]
        value = auc(labels, scores)
        auc_rows.append(
            {
                "model_id": model,
                "held_genus": items[0]["held_genus"],
                "method": method,
                "target": 0.95,
                "known_vouchers": sum(labels),
                "unknown_vouchers": len(labels) - sum(labels),
                "auroc_known_vs_unknown": value,
            }
        )
    if len(auc_rows) != 140:
        raise RuntimeError(
            f"Expected 70 models × 2 methods for LOGO AUROC, got {len(auc_rows)}"
        )
    for method in ("msp", "energy"):
        values = np.array(
            [r["auroc_known_vs_unknown"] for r in auc_rows if r["method"] == method],
            dtype=float,
        )
        auc_summary.append(
            {
                "method": method,
                "held_genus": "",
                "n_models": int(values.size),
                "target_rows_used": 0.95,
                "auroc_mean": float(values.mean()),
                "auroc_sd_between_models": float(values.std(ddof=1)),
                "auroc_median": float(np.median(values)),
                "auroc_min": float(values.min()),
                "auroc_max": float(values.max()),
                "interpretation": "descriptive distribution across independently fitted held-genus/fold models",
            }
        )
        for genus in sorted(
            {r["held_genus"] for r in auc_rows if r["method"] == method}
        ):
            by_genus = np.array(
                [
                    r["auroc_known_vs_unknown"]
                    for r in auc_rows
                    if r["method"] == method and r["held_genus"] == genus
                ],
                dtype=float,
            )
            auc_summary.append(
                {
                    "method": method,
                    "held_genus": genus,
                    "n_models": int(by_genus.size),
                    "target_rows_used": 0.95,
                    "auroc_mean": float(by_genus.mean()),
                    "auroc_sd_between_models": float(by_genus.std(ddof=1)),
                    "auroc_median": float(np.median(by_genus)),
                    "auroc_min": float(by_genus.min()),
                    "auroc_max": float(by_genus.max()),
                    "interpretation": "descriptive held-genus subset; five folds",
                }
            )

    for method in ("msp", "energy"):
        for target in TARGETS:
            tree, model_ids = make_logo_unknown_tree(decisions, method, target)
            if len(model_ids) != 70 or set(tree) != {
                r["held_genus"]
                for r in decisions
                if r["method"] == method
                and target_of(r) == target
                and r["role"] == "unknown_genus"
            }:
                raise RuntimeError(
                    f"LOGO {method}/{target}: expected 70 models and 14 held genera"
                )
            res = nested_bootstrap_logo(
                tree, SEED + int(target * 100) + (0 if method == "msp" else 1000)
            )
            base = res["macro_genus"]
            weighted = res["voucher_weighted"]
            macro_fars = [
                float(np.mean([v[0] for v in tree[g].values()])) for g in sorted(tree)
            ]
            # Per-genus bootstrap preserves five paired fold decisions within voucher.
            for genus in sorted(tree):
                vals = np.array([v[0] for v in tree[genus].values()], dtype=float)
                rng = np.random.default_rng(
                    SEED
                    + int(target * 10000)
                    + sum(map(ord, genus))
                    + (0 if method == "msp" else 5000)
                )
                boots = np.array(
                    [
                        rng.choice(vals, size=len(vals), replace=True).mean()
                        for _ in range(BOOTSTRAPS)
                    ]
                )
                lo, hi = ci(boots)
                per_genus.append(
                    {
                        "held_genus": genus,
                        "method": method,
                        "target": target,
                        "unknown_vouchers": len(vals),
                        "unknown_model_decisions": 5 * len(vals),
                        "false_acceptance_rate": float(vals.mean()),
                        "far_ci95_low": lo,
                        "far_ci95_high": hi,
                        "bootstrap_replicates": BOOTSTRAPS,
                        "bootstrap_unit": "voucher; five fold decisions averaged within voucher",
                    }
                )
            row = {
                "method": method,
                "target": target,
                "held_genera": len(tree),
                "unknown_vouchers": sum(len(x) for x in tree.values()),
                "unknown_model_decisions": 5 * sum(len(x) for x in tree.values()),
                "far_macro_by_held_genus": base["point"][0],
                "far_macro_ci95_low": base["ci_low"][0],
                "far_macro_ci95_high": base["ci_high"][0],
                "far_weighted": weighted["point"][0],
                "far_weighted_ci95_low": weighted["ci_low"][0],
                "far_weighted_ci95_high": weighted["ci_high"][0],
                "bootstrap_replicates": BOOTSTRAPS,
                "bootstrap_hierarchy": "held-out genus -> voucher; five fold decisions paired within voucher",
            }
            # Recompute known rates from unique decisions at each held-out condition.
            known = [
                r
                for r in decisions
                if r["method"] == method
                and target_of(r) == target
                and r["role"] == "known"
            ]
            k_accept = sum(int(r["accepted"]) for r in known)
            k_correct = sum(int(r["accepted"]) * int(r["correct_genus"]) for r in known)
            known_tree, _ = make_known_tree(decisions, method, target)
            known_res = nested_bootstrap_logo(
                known_tree,
                SEED + int(target * 100) + (5000 if method == "msp" else 6000),
            )
            known_pooled_accept_ci = ci(
                known_res["voucher_weighted"]["bootstrap_values"][:, 0]
                + known_res["voucher_weighted"]["bootstrap_values"][:, 1]
            )
            known_macro_accept_ci = ci(
                known_res["macro_genus"]["bootstrap_values"][:, 0]
                + known_res["macro_genus"]["bootstrap_values"][:, 1]
            )
            row.update(
                {
                    "known_model_decisions": len(known),
                    "known_acceptance_pooled": k_accept / max(1, len(known)),
                    "known_acceptance_pooled_hierarchical_ci95_low": known_pooled_accept_ci[
                        0
                    ],
                    "known_acceptance_pooled_hierarchical_ci95_high": known_pooled_accept_ci[
                        1
                    ],
                    "known_acceptance_macro_true_genus": known_res["macro_genus"][
                        "point"
                    ][0]
                    + known_res["macro_genus"]["point"][1],
                    "known_acceptance_macro_true_genus_ci95_low": known_macro_accept_ci[
                        0
                    ],
                    "known_acceptance_macro_true_genus_ci95_high": known_macro_accept_ci[
                        1
                    ],
                    "known_correctly_accepted": k_correct / max(1, len(known)),
                    "known_correctly_accepted_ci95_low": known_res["voucher_weighted"][
                        "ci_low"
                    ][0],
                    "known_correctly_accepted_ci95_high": known_res["voucher_weighted"][
                        "ci_high"
                    ][0],
                    "known_accuracy_among_accepted": k_correct / max(1, k_accept),
                }
            )
            overall.append(row)

    # Reconstruct accepted destinations at the confirmatory 95% point.
    rows95 = [
        r
        for r in decisions
        if target_of(r) == 0.95
        and r["role"] == "unknown_genus"
        and int(r["accepted"]) == 1
    ]
    dest_groups = defaultdict(list)
    for r in rows95:
        dest_groups[(r["held_genus"], r["method"], r["predicted_genus"])].append(r)
    totals = defaultdict(int)
    for r in rows95:
        totals[r["method"]] += 1
    for (held, method, dest), items in sorted(dest_groups.items()):
        destinations.append(
            {
                "held_genus": held,
                "method": method,
                "target": 0.95,
                "assigned_known_genus": dest,
                "false_acceptance_decisions": len(items),
                "unique_unknown_vouchers": len({x["voucher_id"] for x in items}),
                "share_of_false_acceptances": len(items) / max(1, totals[method]),
            }
        )

    # Matched descriptive comparison with the historical grouped protocol.
    base = [
        r
        for r in base_rows
        if r["protocol"] == "main"
        and r["stratum"] == "all_full"
        and float(r["target"]) == 0.95
        and r["method"] in {"msp", "energy"}
    ]
    for method in ("msp", "energy"):
        base_g = {r["genus"]: r for r in base if r["method"] == method}
        logo_g = {
            r["held_genus"]: r
            for r in per_genus
            if r["method"] == method and float(r["target"]) == 0.95
        }
        if set(base_g) != set(logo_g):
            raise RuntimeError(
                f"Grouped/LOGO comparison genus roster differs for {method}"
            )
        for genus in sorted(base_g):
            old, new = base_g[genus], logo_g[genus]
            comparisons.append(
                {
                    "held_genus": genus,
                    "method": method,
                    "target": 0.95,
                    "grouped_far": float(old["far"]),
                    "logo_far": float(new["false_acceptance_rate"]),
                    "delta_logo_minus_grouped_pp": 100
                    * (float(new["false_acceptance_rate"]) - float(old["far"])),
                    "grouped_vouchers": int(old["unique_vouchers"]),
                    "logo_vouchers": int(new["unknown_vouchers"]),
                    "note": "descriptive matched cohort/partition/calibration design; held-out composition and trained models differ",
                }
            )

    write_csv(ROOT / "logo_overall_recomputed.csv", overall)
    write_csv(ROOT / "logo_genus_summary_recomputed.csv", per_genus)
    write_csv(ROOT / "logo_auroc_by_model.csv", auc_rows)
    write_csv(ROOT / "logo_auroc_summary.csv", auc_summary)
    write_csv(ROOT / "logo_destinations_target95.csv", destinations)
    write_csv(ROOT / "logo_vs_grouped.csv", comparisons)
    return overall, per_genus, auc_rows, destinations, comparisons


def write_logo_confusion_matrices(decisions):
    selected = [r for r in decisions if target_of(r) == 0.95]
    genera = sorted({r["true_genus"] for r in selected})
    destinations = genera + [REJECT]
    unknown_rows, known_rows = [], []
    for method in ("msp", "energy"):
        subset = [r for r in selected if r["method"] == method]
        # Unknown-genus rows: the held-out genus is structurally absent from
        # every model's output layer; other known genera and rejection are valid.
        u = [r for r in subset if r["role"] == "unknown_genus"]
        for genus in genera:
            true_rows = [r for r in u if r["held_genus"] == genus]
            denom = len(true_rows)
            if not denom:
                raise RuntimeError(
                    f"Empty LOGO unknown confusion row: {method}/{genus}"
                )
            for destination in destinations:
                if destination == REJECT:
                    matching = [r for r in true_rows if int(r["accepted"]) == 0]
                else:
                    matching = [
                        r
                        for r in true_rows
                        if int(r["accepted"]) == 1
                        and r["predicted_genus"] == destination
                    ]
                possible = destination != genus
                if not possible and matching:
                    raise RuntimeError(
                        f"Nonzero impossible LOGO unknown cell: {method}/{genus}/{destination}"
                    )
                unknown_rows.append(
                    {
                        "method": method,
                        "role": "unknown_genus",
                        "target": 0.95,
                        "true_genus": genus,
                        "predicted_genus_or_rejected": destination,
                        "structural_status": (
                            "always_possible" if possible else "never_possible"
                        ),
                        "evaluation_decisions": len(matching),
                        "unique_vouchers_affected": len(
                            {r["voucher_id"] for r in matching}
                        ),
                        "evaluation_denominator": denom,
                        "percent_of_all_evaluations": 100 * len(matching) / denom,
                    }
                )
            if (
                sum(
                    int(x["evaluation_decisions"])
                    for x in unknown_rows
                    if x["method"] == method and x["true_genus"] == genus
                )
                != denom
            ):
                raise RuntimeError(
                    f"LOGO unknown row does not conserve decisions: {method}/{genus}"
                )

        # Known class confusion pools held-genus conditions. A destination
        # class is unavailable only in conditions where it is the held genus.
        k = [r for r in subset if r["role"] == "known"]
        for true_genus in genera:
            true_rows = [r for r in k if r["true_genus"] == true_genus]
            denom = len(true_rows)
            if not denom:
                raise RuntimeError(
                    f"Empty LOGO known confusion row: {method}/{true_genus}"
                )
            for destination in destinations:
                matching = [
                    r
                    for r in true_rows
                    if (destination == REJECT and int(r["accepted"]) == 0)
                    or (
                        destination != REJECT
                        and int(r["accepted"]) == 1
                        and r["predicted_genus"] == destination
                    )
                ]
                impossible_n = sum(
                    1
                    for r in true_rows
                    if destination != REJECT and r["held_genus"] == destination
                )
                possible_n = denom - impossible_n
                if destination != REJECT and any(
                    r["held_genus"] == destination for r in matching
                ):
                    raise RuntimeError(
                        f"Known prediction assigned a held-out class: {method}/{true_genus}/{destination}"
                    )
                status = (
                    "never_possible"
                    if possible_n == 0
                    else "partly_possible" if impossible_n else "always_possible"
                )
                known_rows.append(
                    {
                        "method": method,
                        "role": "known",
                        "target": 0.95,
                        "true_genus": true_genus,
                        "predicted_genus_or_rejected": destination,
                        "structural_status": status,
                        "evaluation_decisions": len(matching),
                        "unique_vouchers_affected": len(
                            {r["voucher_id"] for r in matching}
                        ),
                        "evaluation_denominator": denom,
                        "percent_of_all_evaluations": 100 * len(matching) / denom,
                        "structurally_impossible_evaluations": impossible_n,
                        "evaluations_where_destination_possible": possible_n,
                    }
                )
            if (
                sum(
                    int(x["evaluation_decisions"])
                    for x in known_rows
                    if x["method"] == method and x["true_genus"] == true_genus
                )
                != denom
            ):
                raise RuntimeError(
                    f"LOGO known row does not conserve decisions: {method}/{true_genus}"
                )
    write_csv(ROOT / "logo_confusion_unknown_long.csv", unknown_rows)
    write_csv(ROOT / "logo_confusion_known_long.csv", known_rows)
    return len(unknown_rows), len(known_rows)


def main() -> None:
    loso_decisions = read_csv(LOSO_DIR / "loso_decisions.csv")
    loso_species = read_csv(LOSO_DIR / "loso_species_summary.csv")
    logo_decisions = read_csv(LOGO_DIR / "logo_decisions.csv")
    logo_genus = read_csv(LOGO_DIR / "logo_genus_summary.csv")
    logo_overall = read_csv(LOGO_DIR / "logo_overall_summary.csv")
    base_rows = read_csv(BASE_RATES)

    loso_models = {r["model_id"] for r in loso_decisions}
    logo_models = {r["model_id"] for r in logo_decisions}
    if len(loso_models) != 55 or len(logo_models) != 70:
        raise RuntimeError(
            f"Incomplete prediction roster: LOSO {len(loso_models)}/55, LOGO {len(logo_models)}/70"
        )
    loso_overall = write_loso_outputs(loso_decisions, loso_species)
    loso_auroc, loso_auroc_summary = write_loso_auroc(loso_decisions)
    logo_out, logo_per_genus, logo_auroc, logo_routes, logo_comparison = (
        write_logo_outputs(logo_decisions, logo_genus, logo_overall, base_rows)
    )
    logo_unknown_matrix_rows, logo_known_matrix_rows = write_logo_confusion_matrices(
        logo_decisions
    )

    # Recomputed unknown and known metrics must agree with the training script's genus table.
    source_logo = {
        (r["held_genus"], r["method"], float(r["target"])): float(
            r["false_acceptance_rate"]
        )
        for r in logo_genus
    }
    source_logo_rows = {
        (r["held_genus"], r["method"], float(r["target"])): r for r in logo_genus
    }
    source_overall = {(r["method"], float(r["target"])): r for r in logo_overall}
    max_logo_point_delta = 0.0
    for r in logo_per_genus:
        key = (r["held_genus"], r["method"], float(r["target"]))
        if not math.isclose(
            r["false_acceptance_rate"], source_logo[key], rel_tol=1e-10, abs_tol=1e-10
        ):
            raise RuntimeError(
                f"LOGO genus FAR does not reproduce source summary: {key}"
            )
        known = [
            d
            for d in logo_decisions
            if d["held_genus"] == key[0]
            and d["method"] == key[1]
            and target_of(d) == key[2]
            and d["role"] == "known"
        ]
        if not known:
            raise RuntimeError(f"LOGO known class roster is empty: {key}")
        source = source_logo_rows[key]
        recomputed = {
            "known_vouchers": len({d["voucher_id"] for d in known}),
            "known_model_decisions": len(known),
            "known_acceptance_observed": sum(int(d["accepted"]) for d in known)
            / len(known),
            "known_correctly_accepted": sum(
                int(d["accepted"]) * int(d["correct_genus"]) for d in known
            )
            / len(known),
            "known_accuracy_among_accepted": sum(
                int(d["accepted"]) * int(d["correct_genus"]) for d in known
            )
            / max(1, sum(int(d["accepted"]) for d in known)),
        }
        for field, value in recomputed.items():
            if not math.isclose(
                float(value), float(source[field]), rel_tol=1e-10, abs_tol=1e-10
            ):
                raise RuntimeError(
                    f"LOGO known {field} does not reproduce source summary: {key}"
                )
    for row in logo_out:
        src = source_overall[(row["method"], float(row["target"]))]
        for field, source_field in (
            ("far_macro_by_held_genus", "far_macro_by_held_genus"),
            ("far_weighted", "far_weighted"),
            ("known_acceptance_pooled", "known_acceptance_pooled"),
            ("known_correctly_accepted", "known_correctly_accepted"),
            ("known_accuracy_among_accepted", "known_accuracy_among_accepted"),
        ):
            delta = abs(float(row[field]) - float(src[source_field]))
            max_logo_point_delta = max(max_logo_point_delta, delta)
            if delta > 1e-10:
                raise RuntimeError(
                    f"LOGO overall point estimate mismatch: {row['method']}/{row['target']}/{field}: {delta}"
                )
    checks = {
        "loso_models": len(loso_models),
        "logo_models": len(logo_models),
        "loso_decision_rows": len(loso_decisions),
        "logo_decision_rows": len(logo_decisions),
        "loso_species_summary_rows": len(loso_species),
        "logo_genus_summary_rows": len(logo_genus),
        "logo_overall_source_rows": len(logo_overall),
        "logo_auroc_rows": len(logo_auroc),
        "loso_overall_rows": len(loso_overall),
        "logo_overall_recomputed_rows": len(logo_out),
        "loso_auroc_by_model_rows": len(loso_auroc),
        "loso_auroc_summary_rows": len(loso_auroc_summary),
        "logo_destination_routes": len(logo_routes),
        "logo_grouped_comparison_rows": len(logo_comparison),
        "logo_unknown_confusion_matrix_rows": logo_unknown_matrix_rows,
        "logo_known_confusion_matrix_rows": logo_known_matrix_rows,
        "all_loso_species_three_way_sums_to_one": True,
        "loso_species_summary_reproduced_from_decisions": True,
        "logo_held_genus_never_in_output_classes": True,
        "logo_genus_known_and_unknown_summaries_reproduced": True,
        "logo_genus_far_matches_training_summary": True,
        "logo_overall_point_estimates_match_training_summary": True,
        "logo_overall_max_abs_point_delta": max_logo_point_delta,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed_base": SEED,
    }
    inputs = [
        LOSO_DIR / "loso_decisions.csv",
        LOSO_DIR / "loso_species_summary.csv",
        LOGO_DIR / "logo_decisions.csv",
        LOGO_DIR / "logo_genus_summary.csv",
        LOGO_DIR / "logo_overall_summary.csv",
        BASE_RATES,
    ]
    audit = {
        "status": "complete",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "input_sha256": {p.name: digest(p) for p in inputs},
        "outputs": [
            "loso_voucher_outcomes_audited.csv",
            "loso_overall_hierarchical_summary.csv",
            "logo_overall_recomputed.csv",
            "logo_genus_summary_recomputed.csv",
            "loso_auroc_by_model.csv",
            "loso_auroc_summary.csv",
            "logo_auroc_by_model.csv",
            "logo_auroc_summary.csv",
            "logo_destinations_target95.csv",
            "logo_vs_grouped.csv",
            "logo_confusion_unknown_long.csv",
            "logo_confusion_known_long.csv",
        ],
        "interpretation": "LOGO-versus-grouped comparisons are descriptive; cohort, partition, and same-model calibration are matched, but the held-out composition and fitted model sets differ, so no isolated causal effect of composition is claimed.",
    }
    (ROOT / "new_protocol_output_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
