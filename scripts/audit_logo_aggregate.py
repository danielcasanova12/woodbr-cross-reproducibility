#!/usr/bin/env python3
"""Independently reconstruct LOGO decisions, summaries, CIs and destinations."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "new_protocol_outputs/logo"
FILES = {
    "decisions": INPUT / "logo_decisions.csv",
    "genus_summary": INPUT / "logo_genus_summary.csv",
    "overall_summary": INPUT / "logo_overall_summary.csv",
    "destinations": INPUT / "logo_destinations.csv",
    "models": INPUT / "logo_model_manifest.csv",
    "partitions": INPUT / "logo_partition_manifest.csv",
    "audit": INPUT / "logo_audit.json",
}
METHODS = {"msp", "energy"}
TARGETS = {"0.9", "0.95", "0.99"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def assert_metric(
    row: dict[str, str], field: str, expected: float, key: tuple, deltas: list[float]
) -> None:
    observed = float(row[field])
    delta = abs(observed - expected)
    deltas.append(delta)
    if not close(observed, expected):
        raise AssertionError(f"{key} {field}: {observed} != reconstructed {expected}")


def hierarchical_unknown_ci(
    groups: dict, seed: int, replicates: int = 2000
) -> tuple[float, float]:
    genera = sorted(g for g, vouchers in groups.items() if vouchers)
    rng = np.random.default_rng(seed)
    draw_g = rng.integers(0, len(genera), size=(replicates, len(genera)))
    genus_boot = np.empty((len(genera), replicates), dtype=np.float64)
    for gi, genus in enumerate(genera):
        vouchers = sorted(groups[genus])
        rates = np.asarray(
            [np.mean(groups[genus][v]) for v in vouchers], dtype=np.float64
        )
        pick = rng.integers(0, len(vouchers), size=(replicates, len(vouchers)))
        genus_boot[gi] = rates[pick].mean(axis=1)
    out = genus_boot[draw_g, np.arange(replicates)[:, None]].mean(axis=1)
    return tuple(float(x) for x in np.quantile(out, [0.025, 0.975]))


def hierarchical_known_ci(
    groups: dict, seed: int, metric: str, replicates: int = 2000
) -> tuple[float, float]:
    genera = sorted(g for g, vouchers in groups.items() if vouchers)
    rng = np.random.default_rng(seed)
    draw_g = rng.integers(0, len(genera), size=(replicates, len(genera)))
    num = np.empty((len(genera), replicates), dtype=np.float64)
    den = np.empty((len(genera), replicates), dtype=np.float64)
    for gi, genus in enumerate(genera):
        vouchers = sorted(groups[genus])
        stats = np.asarray(
            [
                [
                    sum(x[0] for x in groups[genus][v]),
                    sum(x[1] for x in groups[genus][v]),
                    len(groups[genus][v]),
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
    return tuple(float(x) for x in np.quantile(out, [0.025, 0.975]))


def main() -> None:
    for name, path in FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {name}: {path}")
    source_audit = json.loads(FILES["audit"].read_text(encoding="utf-8"))
    decisions = read_csv(FILES["decisions"])
    genus_summary = read_csv(FILES["genus_summary"])
    overall_summary = read_csv(FILES["overall_summary"])
    destinations = read_csv(FILES["destinations"])
    models = read_csv(FILES["models"])
    partitions = read_csv(FILES["partitions"])
    if (
        source_audit.get("status") != "complete"
        or source_audit.get("models_completed") != 70
    ):
        raise AssertionError("training-side LOGO audit is not complete at 70 models")

    voucher = {
        r["voucher_id"]: {
            "genus": r["genus"],
            "species": r["species"],
            "fold": int(r["fold"]),
            "component": r["duplicate_component"],
        }
        for r in partitions
    }
    component_traits: dict[str, set[tuple[str, str, int]]] = defaultdict(set)
    for r in partitions:
        component_traits[r["duplicate_component"]].add(
            (r["genus"], r["species"], int(r["fold"]))
        )
    if any(len(traits) != 1 for traits in component_traits.values()):
        raise AssertionError(
            "duplicate components cross taxonomic labels or partition folds"
        )
    genera = sorted({r["genus"] for r in partitions})
    model_ids = {r["model_id"] for r in models}
    if len(partitions) != 214 or len(voucher) != 214 or len(genera) != 14:
        raise AssertionError("partition manifest must cover 214 vouchers in 14 genera")
    if len(models) != 70 or len(model_ids) != 70:
        raise AssertionError("expected exactly 70 unique LOGO models")
    model_genus_fold = Counter(
        (r["genus_held_out"], int(r["test_fold"])) for r in models
    )
    if set(model_genus_fold) != {(g, fold) for g in genera for fold in range(5)} or any(
        v != 1 for v in model_genus_fold.values()
    ):
        raise AssertionError(
            "held-genus × fold roster does not match the predeclared 14×5 design"
        )
    for model in models:
        if (
            model["status"] != "complete"
            or not model.get("checkpoint_sha256")
            or not model.get("scores_sha256")
        ):
            raise AssertionError(f"incomplete model manifest row {model['model_id']}")
        if model["genus_held_out"] in ast.literal_eval(model["classes"]):
            raise AssertionError(
                f"held-out genus appears in output classes: {model['model_id']}"
            )

    model_map = {r["model_id"]: r for r in models}
    classes_by_model = {
        r["model_id"]: set(ast.literal_eval(r["classes"])) for r in models
    }
    model_ids_in_decisions = {r["model_id"] for r in decisions}
    if model_ids_in_decisions != model_ids:
        raise AssertionError("model roster differs between manifest and decisions")
    if {r["method"] for r in decisions} != METHODS or {
        r["target"] for r in decisions
    } != TARGETS:
        raise AssertionError("unexpected method or target roster")
    if {r["role"] for r in decisions} != {"known", "unknown_genus"}:
        raise AssertionError("unexpected LOGO decision role")
    cell_keys = [
        (r["model_id"], r["role"], r["voucher_id"], r["method"], r["target"])
        for r in decisions
    ]
    if len(cell_keys) != len(set(cell_keys)):
        raise AssertionError("duplicate model/role/voucher/method/target decision cell")

    by_summary: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    by_model_role: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    accepted_unknown = defaultdict(lambda: {"decisions": 0, "vouchers": set()})
    for row in decisions:
        by_summary[(row["held_genus"], row["method"], row["target"])].append(row)
        by_model_role[(row["model_id"], row["role"])].append(row)
        accepted = int(row["accepted"])
        score, threshold = float(row["score"]), float(row["threshold"])
        if (
            accepted not in (0, 1)
            or not math.isfinite(score)
            or not math.isfinite(threshold)
        ):
            raise AssertionError(f"invalid score, threshold or acceptance flag: {row}")
        if row["predicted_genus"] not in classes_by_model[row["model_id"]]:
            raise AssertionError(f"predicted genus is not an output class: {row}")
        predicted_is_correct = int(row["predicted_genus"] == row["true_genus"])
        if int(row["correct_genus"]) != predicted_is_correct:
            raise AssertionError(f"correct_genus label mismatch: {row}")
        if accepted != int(score >= threshold):
            raise AssertionError(f"acceptance direction/threshold mismatch: {row}")
        if row["role"] == "unknown_genus":
            if row["true_genus"] != row["held_genus"] or predicted_is_correct:
                raise AssertionError(f"unknown-genus label/class rule mismatch: {row}")
            expected_outcome = "false_acceptance" if accepted else "rejected"
            if row["outcome"] != expected_outcome:
                raise AssertionError(f"unknown outcome mismatch: {row}")
            expected_destination = row["predicted_genus"] if accepted else ""
            if row.get("false_acceptance_destination", "") != expected_destination:
                raise AssertionError(
                    f"unknown false-acceptance destination mismatch: {row}"
                )
            if accepted:
                key = (
                    row["held_genus"],
                    row["method"],
                    row["target"],
                    row["predicted_genus"],
                )
                accepted_unknown[key]["decisions"] += 1
                accepted_unknown[key]["vouchers"].add(row["voucher_id"])
        else:
            expected_outcome = (
                "correctly_accepted"
                if accepted and predicted_is_correct
                else "wrong_genus_accepted" if accepted else "rejected"
            )
            if row["outcome"] != expected_outcome:
                raise AssertionError(f"known outcome mismatch: {row}")

    # Check every model's evaluation roster and its outer-fold/component separation.
    for model_id, model in model_map.items():
        held = model["genus_held_out"]
        fold = int(model["test_fold"])
        cal_fold = int(model["calibration_fold"])
        if cal_fold != (fold + 1) % 5:
            raise AssertionError(f"unexpected calibration fold for {model_id}")
        unknown = {v for v, x in voucher.items() if x["genus"] == held}
        known = set(voucher) - unknown
        test = {v for v in known if voucher[v]["fold"] == fold}
        calibration = {v for v in known if voucher[v]["fold"] == cal_fold}
        outer_train = {v for v in known if voucher[v]["fold"] not in {fold, cal_fold}}
        role_components = {
            "test": {voucher[v]["component"] for v in test},
            "calibration": {voucher[v]["component"] for v in calibration},
            "train": {voucher[v]["component"] for v in outer_train},
            "unknown": {voucher[v]["component"] for v in unknown},
        }
        comp_values = list(role_components.values())
        if any(
            comp_values[i] & comp_values[j]
            for i in range(len(comp_values))
            for j in range(i + 1, len(comp_values))
        ):
            raise AssertionError(f"component leakage in outer roles for {model_id}")
        actual_known = {r["voucher_id"] for r in by_model_role[(model_id, "known")]}
        actual_unknown = {
            r["voucher_id"] for r in by_model_role[(model_id, "unknown_genus")]
        }
        if actual_known != test or actual_unknown != unknown:
            raise AssertionError(
                f"decision voucher roster differs from split manifest for {model_id}"
            )
        if (
            int(model["test_known_vouchers_outer"]) != len(test)
            or int(model["calibration_vouchers_outer"]) != len(calibration)
            or int(model["unknown_vouchers"]) != len(unknown)
        ):
            raise AssertionError(
                f"model manifest counts differ from split for {model_id}"
            )
        expected_classes = {voucher[v]["genus"] for v in outer_train}
        if set(ast.literal_eval(model["classes"])) != expected_classes:
            raise AssertionError(
                f"classifier classes do not match outer training roster for {model_id}"
            )

    # Independently reconstruct genus-level point estimates and hierarchical CIs.
    summary_deltas: list[float] = []
    expected_summary_keys = {
        (g, m, t) for g in genera for m in METHODS for t in TARGETS
    }
    if len(genus_summary) != 84:
        raise AssertionError(
            f"expected 84 genus×method×target summaries; got {len(genus_summary)}"
        )
    summary_keys = set()
    u_groups_by_method_target = {}
    k_groups_by_method_target = {}
    for row_index, row in enumerate(genus_summary):
        key = (row["held_genus"], row["method"], row["target"])
        if key in summary_keys or key not in expected_summary_keys:
            raise AssertionError(f"duplicate or unexpected genus summary key: {key}")
        summary_keys.add(key)
        cells = by_summary[key]
        unknown_rows = [r for r in cells if r["role"] == "unknown_genus"]
        known_rows = [r for r in cells if r["role"] == "known"]
        unknown_by_voucher: dict[str, list[int]] = defaultdict(list)
        known_by_voucher: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for r in unknown_rows:
            unknown_by_voucher[r["voucher_id"]].append(int(r["accepted"]))
        for r in known_rows:
            known_by_voucher[r["voucher_id"]].append(
                (int(r["accepted"]), int(r["accepted"]) * int(r["correct_genus"]))
            )
        if set(unknown_by_voucher) != {
            v for v, x in voucher.items() if x["genus"] == row["held_genus"]
        }:
            raise AssertionError(f"unknown voucher coverage mismatch: {key}")
        if any(len(values) != 5 for values in unknown_by_voucher.values()):
            raise AssertionError(
                f"unknown voucher must have five paired fold decisions: {key}"
            )
        n_unknown = len(unknown_rows)
        n_known = len(known_rows)
        n_fa = sum(int(r["accepted"]) for r in unknown_rows)
        n_rej = n_unknown - n_fa
        n_known_accept = sum(
            x[0] for values in known_by_voucher.values() for x in values
        )
        n_known_correct = sum(
            x[1] for values in known_by_voucher.values() for x in values
        )
        point_values = {
            "unknown_vouchers": len(unknown_by_voucher),
            "unknown_model_decisions": n_unknown,
            "false_acceptance_rate": n_fa / n_unknown,
            "unknown_rejection_rate": n_rej / n_unknown,
            "known_vouchers": len(known_by_voucher),
            "known_model_decisions": n_known,
            "known_acceptance_observed": n_known_accept / n_known,
            "known_correctly_accepted": n_known_correct / n_known,
            "known_accuracy_among_accepted": n_known_correct / max(1, n_known_accept),
        }
        for field, value in point_values.items():
            assert_metric(row, field, float(value), key, summary_deltas)
        u_groups = {row["held_genus"]: unknown_by_voucher}
        k_groups = {row["held_genus"]: known_by_voucher}
        for field, ci in (
            ("far_ci95", hierarchical_unknown_ci(u_groups, 20261210 + row_index)),
            (
                "known_acceptance_ci95",
                hierarchical_known_ci(k_groups, 20262210 + row_index, "acceptance"),
            ),
            (
                "known_correct_ci95",
                hierarchical_known_ci(k_groups, 20263210 + row_index, "correct"),
            ),
            (
                "known_accuracy_ci95",
                hierarchical_known_ci(k_groups, 20264210 + row_index, "accuracy"),
            ),
        ):
            lo_name, hi_name = field + "_low", field + "_high"
            assert_metric(row, lo_name, ci[0], key, summary_deltas)
            assert_metric(row, hi_name, ci[1], key, summary_deltas)
        if int(row["bootstrap_replicates"]) != 2000:
            raise AssertionError(f"incorrect bootstrap count in genus summary {key}")
        u_groups_by_method_target[(row["method"], row["target"], row["held_genus"])] = (
            unknown_by_voucher
        )
        k_groups_by_method_target[(row["method"], row["target"], row["held_genus"])] = (
            known_by_voucher
        )
    if summary_keys != expected_summary_keys:
        raise AssertionError("genus summary does not cover all 14×2×3 cells")

    # Reconstruct the cross-genus macro/weighted totals and all overall bootstrap CIs.
    if len(overall_summary) != 6:
        raise AssertionError(
            f"expected six overall summaries, got {len(overall_summary)}"
        )
    for row_index, row in enumerate(overall_summary):
        method, target = row["method"], row["target"]
        if method not in METHODS or target not in TARGETS:
            raise AssertionError(f"unexpected overall summary key {method}/{target}")
        u_groups = {g: u_groups_by_method_target[(method, target, g)] for g in genera}
        k_groups = {g: k_groups_by_method_target[(method, target, g)] for g in genera}
        u_values = [x for g in genera for vals in u_groups[g].values() for x in vals]
        k_items = [x for g in genera for vals in k_groups[g].values() for x in vals]
        far_macro = float(
            np.mean(
                [
                    np.mean([np.mean(vals) for vals in u_groups[g].values()])
                    for g in genera
                ]
            )
        )
        far_weighted = float(np.mean(u_values))
        known_macro = float(
            np.mean(
                [
                    np.mean(
                        [np.mean([x[0] for x in vals]) for vals in k_groups[g].values()]
                    )
                    for g in genera
                ]
            )
        )
        n_accept = sum(x[0] for x in k_items)
        n_correct = sum(x[1] for x in k_items)
        n_known = sum(len(vals) for g in genera for vals in k_groups[g].values())
        n_unknown_vouchers = sum(len(u_groups[g]) for g in genera)
        point_values = {
            "held_genera": len(genera),
            "unknown_vouchers": n_unknown_vouchers,
            "unknown_model_decisions": len(u_values),
            "far_macro_by_held_genus": far_macro,
            "far_weighted": far_weighted,
            "known_vouchers_condition_sum": sum(len(k_groups[g]) for g in genera),
            "known_model_decisions": n_known,
            "known_acceptance_macro_by_held_genus": known_macro,
            "known_acceptance_pooled": n_accept / n_known,
            "known_correctly_accepted": n_correct / n_known,
            "known_accuracy_among_accepted": n_correct / max(1, n_accept),
        }
        for field, value in point_values.items():
            assert_metric(row, field, float(value), (method, target), summary_deltas)
        known_macro_groups = {
            g: {v: [np.mean([x[0] for x in vals])] for v, vals in k_groups[g].items()}
            for g in genera
        }
        ci_values = {
            "far_macro_ci95": hierarchical_unknown_ci(u_groups, 20265210 + row_index),
            "known_acceptance_macro_ci95": hierarchical_unknown_ci(
                known_macro_groups, 20266210 + row_index
            ),
            "known_acceptance_pooled_ci95": hierarchical_known_ci(
                k_groups, 20267210 + row_index, "acceptance"
            ),
            "known_correct_ci95": hierarchical_known_ci(
                k_groups, 20268210 + row_index, "correct"
            ),
            "known_accuracy_ci95": hierarchical_known_ci(
                k_groups, 20269210 + row_index, "accuracy"
            ),
        }
        for name, ci in ci_values.items():
            assert_metric(row, name + "_low", ci[0], (method, target), summary_deltas)
            assert_metric(row, name + "_high", ci[1], (method, target), summary_deltas)
        if int(row["bootstrap_replicates"]) != 2000:
            raise AssertionError(f"incorrect overall bootstrap count {method}/{target}")

    # Reconstruct false-acceptance destinations and verify source hashes/row counts.
    actual_dest = {
        (r["held_genus"], r["method"], r["target"], r["assigned_known_genus"]): r
        for r in destinations
    }
    if len(actual_dest) != len(destinations):
        raise AssertionError("duplicate false-acceptance destination rows")
    expected_dest_keys = set(accepted_unknown)
    if set(actual_dest) != expected_dest_keys:
        raise AssertionError(
            "destination table does not cover exactly the false-acceptance routes"
        )
    total_fa = defaultdict(int)
    for (held, method, target, assigned), counts in accepted_unknown.items():
        total_fa[(method, target)] += counts["decisions"]
    for key, counts in accepted_unknown.items():
        row = actual_dest[key]
        if int(row["false_acceptance_decisions"]) != counts["decisions"]:
            raise AssertionError(f"destination count mismatch: {key}")
        if int(row["unique_unknown_vouchers"]) != len(counts["vouchers"]):
            raise AssertionError(f"destination voucher count mismatch: {key}")
        expected_share = counts["decisions"] / total_fa[(key[1], key[2])]
        if not close(float(row["share_of_false_acceptances"]), expected_share):
            raise AssertionError(f"destination share mismatch: {key}")
    for method in METHODS:
        for target in TARGETS:
            routes = [
                float(r["share_of_false_acceptances"])
                for r in destinations
                if r["method"] == method and r["target"] == target
            ]
            if routes and not close(sum(routes), 1.0):
                raise AssertionError(
                    f"false-acceptance destination shares do not sum to one: {method}/{target}"
                )

    row_counts = {
        name: len(rows)
        for name, rows in (
            ("logo_decisions.csv", decisions),
            ("logo_genus_summary.csv", genus_summary),
            ("logo_overall_summary.csv", overall_summary),
            ("logo_destinations.csv", destinations),
            ("logo_model_manifest.csv", models),
        )
    }
    for filename, expected in source_audit.get("results", {}).items():
        if filename not in row_counts:
            continue
        if (
            expected.get("sha256") != sha(INPUT / filename)
            or expected.get("rows") != row_counts[filename]
        ):
            raise AssertionError(
                f"training audit hash or row count differs for {filename}"
            )
    result = {
        "status": "PASS",
        "training_audit_status": source_audit["status"],
        "models": len(models),
        "held_genera": len(genera),
        "folds_per_genus": 5,
        "decision_rows": len(decisions),
        "methods": sorted(METHODS),
        "targets": sorted(float(x) for x in TARGETS),
        "genus_summary_rows": len(genus_summary),
        "overall_summary_rows": len(overall_summary),
        "destination_routes": len(destinations),
        "unknown_fas_reconstructed": sum(total_fa.values()),
        "hierarchical_ci_cells_recomputed": len(genus_summary) * 4 * 2
        + len(overall_summary) * 5 * 2,
        "max_absolute_summary_delta": max(summary_deltas, default=0.0),
        "unique_decision_cells": len(set(cell_keys)),
        "threshold_rule_and_calibration": "independently cross-checked by new_protocol_calibration_audit.json",
        "source_audit_sha256": sha(FILES["audit"]),
        "source_output_hashes_and_row_counts_match": True,
        "outcome_invariants_and_destinations_reproduced": True,
    }
    out = ROOT / "logo_aggregate_independent_audit.json"
    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
