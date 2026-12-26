#!/usr/bin/env python3
"""Independently validate the completed LOSO export and summary arithmetic."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "new_protocol_outputs/loso"
FILES = {
    "decisions": INPUT / "loso_decisions.csv",
    "summary": INPUT / "loso_species_summary.csv",
    "models": INPUT / "loso_model_manifest.csv",
    "partitions": INPUT / "loso_partition_manifest.csv",
    "audit": INPUT / "loso_audit.json",
}
EXPECTED_SPECIES = {
    ("Anadenanthera", "colubrina"),
    ("Anadenanthera", "peregrina"),
    ("Hymenaea", "courbaril"),
    ("Hymenaea", "parvifolia"),
    ("Hymenaea", "stigonocarpa"),
    ("Parkia", "multijuga"),
    ("Parkia", "nitida"),
    ("Peltogyne", "paniculata"),
    ("Peltogyne", "subsessilis"),
    ("Tachigali", "glauca"),
    ("Tachigali", "vulgaris"),
}
TARGETS = {"0.9", "0.95", "0.99"}
METHODS = {"msp", "energy"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)


def main() -> None:
    for name, path in FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {name}: {path}")
    source_audit = json.loads(FILES["audit"].read_text(encoding="utf-8"))
    decisions = read_csv(FILES["decisions"])
    summary = read_csv(FILES["summary"])
    models = read_csv(FILES["models"])
    partitions = read_csv(FILES["partitions"])

    model_ids = {r["model_id"] for r in models}
    decision_model_ids = {r["model_id"] for r in decisions}
    species_roster = {
        (r["genus_held_for_species_test"], r["species_held_out"]) for r in models
    }
    folds = Counter(
        (r["genus_held_for_species_test"], r["species_held_out"], int(r["test_fold"]))
        for r in models
    )
    if (
        source_audit.get("status") != "complete"
        or source_audit.get("models_completed") != 55
    ):
        raise AssertionError("training-side LOSO audit is not complete")
    if len(models) != 55 or len(model_ids) != 55 or model_ids != decision_model_ids:
        raise AssertionError("model roster does not match the 55-model decision roster")
    if species_roster != EXPECTED_SPECIES or any(
        folds[(g, s, f)] != 1 for g, s in EXPECTED_SPECIES for f in range(5)
    ):
        raise AssertionError(
            "held-species/fold roster differs from the predeclared 11 × 5 design"
        )
    if len(partitions) != 214 or len({r["voucher_id"] for r in partitions}) != 214:
        raise AssertionError(
            "LOSO partition manifest must contain one row per 214 vouchers"
        )

    for model in models:
        if (
            model["status"] != "complete"
            or not model.get("checkpoint_sha256")
            or not model.get("scores_sha256")
        ):
            raise AssertionError(f"incomplete model manifest row: {model['model_id']}")
        classes = ast.literal_eval(model["classes"])
        if model["genus_held_for_species_test"] not in classes:
            raise AssertionError(
                f"the held species' genus is absent from output classes: {model['model_id']}"
            )

    keys = [
        (r["model_id"], r["role"], r["voucher_id"], r["method"], r["target"])
        for r in decisions
    ]
    if len(keys) != len(set(keys)):
        raise AssertionError("duplicate model/role/voucher/method/target decision cell")
    if {r["method"] for r in decisions} != METHODS or {
        r["target"] for r in decisions
    } != TARGETS:
        raise AssertionError("unexpected detector or target roster")
    if {r["role"] for r in decisions} != {"known", "unknown_species"}:
        raise AssertionError("unexpected LOSO decision role")

    by_species = defaultdict(list)
    for row in decisions:
        by_species[
            (row["held_genus"], row["held_species"], row["method"], row["target"])
        ].append(row)
        accepted = int(row["accepted"])
        if row["role"] == "unknown_species":
            expected = (
                {"correct_genus_assigned", "wrong_genus_assigned"}
                if accepted
                else {"rejected"}
            )
            if row["outcome"] not in expected:
                raise AssertionError(
                    f"unknown-species acceptance/outcome mismatch: {row}"
                )
        else:
            expected = (
                {"correct_accepted", "wrong_genus_accepted"}
                if accepted
                else {"rejected"}
            )
            if row["outcome"] not in expected:
                raise AssertionError(f"known acceptance/outcome mismatch: {row}")

    summary_keys = set()
    max_point_delta = 0.0
    for row in summary:
        key = (row["held_genus"], row["held_species"], row["method"], row["target"])
        if key in summary_keys:
            raise AssertionError(f"duplicate summary row: {key}")
        summary_keys.add(key)
        cells = by_species[key]
        unknown = [r for r in cells if r["role"] == "unknown_species"]
        known = [r for r in cells if r["role"] == "known"]
        n = len(unknown)
        outcomes = Counter(r["outcome"] for r in unknown)
        if set(outcomes) != {
            "correct_genus_assigned",
            "wrong_genus_assigned",
            "rejected",
        }:
            outcomes.update(
                {
                    name: 0
                    for name in (
                        "correct_genus_assigned",
                        "wrong_genus_assigned",
                        "rejected",
                    )
                }
            )
        if sum(outcomes.values()) != n or n == 0:
            raise AssertionError(f"three-way outcome denominator mismatch: {key}")
        expected_values = {
            "unknown_vouchers": len({r["voucher_id"] for r in unknown}),
            "unknown_model_decisions": n,
            "correct_genus_assignment_rate": outcomes["correct_genus_assigned"] / n,
            "wrong_genus_assignment_rate": outcomes["wrong_genus_assigned"] / n,
            "rejection_rate": outcomes["rejected"] / n,
            "unknown_acceptance_rate": (
                outcomes["correct_genus_assigned"] + outcomes["wrong_genus_assigned"]
            )
            / n,
            "known_vouchers": len({r["voucher_id"] for r in known}),
            "known_model_decisions": len(known),
            "known_acceptance_observed": sum(int(r["accepted"]) for r in known)
            / len(known),
            "known_correctly_accepted": sum(
                r["outcome"] == "correct_accepted" for r in known
            )
            / len(known),
            "known_accuracy_among_accepted": (
                sum(r["outcome"] == "correct_accepted" for r in known)
                / max(1, sum(int(r["accepted"]) for r in known))
            ),
        }
        for field, expected in expected_values.items():
            observed = float(row[field])
            delta = abs(observed - expected)
            max_point_delta = max(max_point_delta, delta)
            if not close(observed, expected):
                raise AssertionError(
                    f"summary does not reproduce from decisions: {key} {field} {observed} != {expected}"
                )
        if (
            int(row["bootstrap_replicates"]) != 2000
            or int(row["bootstrap_seed"]) < 20261210
        ):
            raise AssertionError(f"bootstrap metadata missing or invalid: {key}")
    if len(summary) != 66 or len(summary_keys) != 66:
        raise AssertionError(
            f"expected 66 species × method × target rows, got {len(summary)}"
        )

    for file_key, audit_name in (
        ("decisions", "loso_decisions.csv"),
        ("summary", "loso_species_summary.csv"),
        ("models", "loso_model_manifest.csv"),
    ):
        expected = source_audit["results"][audit_name]
        if expected["sha256"] != sha(FILES[file_key]) or expected["rows"] != len(
            decisions
            if file_key == "decisions"
            else summary if file_key == "summary" else models
        ):
            raise AssertionError(
                f"training audit hash/row count mismatch for {audit_name}"
            )

    result = {
        "status": "PASS",
        "training_audit_status": source_audit["status"],
        "models": len(model_ids),
        "held_species": len(species_roster),
        "folds_per_species": 5,
        "decision_rows": len(decisions),
        "unique_decision_cells": len(set(keys)),
        "methods": sorted(METHODS),
        "targets": sorted(float(x) for x in TARGETS),
        "unknown_species_rows": sum(r["role"] == "unknown_species" for r in decisions),
        "known_rows": sum(r["role"] == "known" for r in decisions),
        "species_summary_rows": len(summary),
        "partition_manifest_vouchers": len(partitions),
        "three_way_unknown_outcomes_reproduced": True,
        "known_acceptance_and_correctness_reproduced": True,
        "all_summary_point_estimates_match_decisions": True,
        "max_absolute_point_delta": max_point_delta,
        "bootstrap_rows_with_2000_replicates_and_seed": len(summary),
        "audit_file_sha256": sha(FILES["audit"]),
        "source_output_hashes_match_training_audit": True,
    }
    (ROOT / "loso_aggregate_independent_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
