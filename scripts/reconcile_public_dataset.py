#!/usr/bin/env python3
"""Reconcile the frozen experiment image manifest to a pinned HF metadata CSV.

This checks metadata only; it does not download or redistribute image files.
The public 20-species source roster contains exact duplicate image hashes, so
the experiment roster should equal the lexicographically first path per hash.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


HF_REPO = "Casanovafeat/WoodBR-Cross"
HF_REVISION = "6e36ebaa5e7a0f2d69b6831e4df07e9a45d00d4a"
HF_METADATA_URL = (
    "https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross/resolve/"
    f"{HF_REVISION}/metadata_full.csv"
)
HF_CARD_URL = "https://huggingface.co/datasets/Casanovafeat/WoodBR-Cross"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path, delimiter: str) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-metadata",
        type=Path,
        required=True,
        help="metadata_full.csv downloaded at the pinned revision",
    )
    parser.add_argument(
        "--experiment-manifest",
        type=Path,
        required=True,
        help="Frozen inputs/image_manifest.csv used by the runs",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = read_csv(args.source_metadata, ";")
    experiment = read_csv(args.experiment_manifest, ",")
    source_rows = [
        row for row in source if row.get("source_dataset") == "dataset_final"
    ]

    source_by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in source_rows:
        source_by_hash[row["sha256"].lower()].append(row)
    for rows in source_by_hash.values():
        rows.sort(key=lambda row: row["relative_image_path"])
    expected = {
        rows[0]["relative_image_path"]: rows[0] for rows in source_by_hash.values()
    }

    experiment_by_path = {row["image_path"]: row for row in experiment}
    if len(experiment_by_path) != len(experiment):
        raise RuntimeError("Experiment manifest contains duplicate image paths")
    if len({row["image_id"] for row in experiment}) != len(experiment):
        raise RuntimeError("Experiment manifest contains duplicate image hashes")

    missing = sorted(set(expected) - set(experiment_by_path))
    unexpected = sorted(set(experiment_by_path) - set(expected))
    hash_mismatches = []
    taxon_mismatches = []
    for path in sorted(set(expected) & set(experiment_by_path)):
        src, exp = expected[path], experiment_by_path[path]
        if exp["image_id"].lower() != src["sha256"].lower():
            hash_mismatches.append(path)
        expected_taxon = (
            src["trusted_genus"],
            src["trusted_species"],
            src["individual_id"],
        )
        observed_taxon = (exp["genus"], exp["species"], exp["voucher_id"])
        if observed_taxon != expected_taxon:
            taxon_mismatches.append(
                {"path": path, "expected": expected_taxon, "observed": observed_taxon}
            )

    duplicate_groups = []
    for image_hash, rows in sorted(source_by_hash.items()):
        if len(rows) > 1:
            duplicate_groups.append(
                {
                    "sha256": image_hash,
                    "paths": [row["relative_image_path"] for row in rows],
                    "retained_path": rows[0]["relative_image_path"],
                    "omitted_duplicate_paths": [
                        row["relative_image_path"] for row in rows[1:]
                    ],
                }
            )

    source_hashes = Counter(row["sha256"].lower() for row in source_rows)
    result = {
        "status": (
            "pass"
            if not (missing or unexpected or hash_mismatches or taxon_mismatches)
            else "fail"
        ),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repository": HF_REPO,
            "revision": HF_REVISION,
            "metadata_url": HF_METADATA_URL,
            "dataset_card_url": HF_CARD_URL,
            "metadata_sha256": sha256(args.source_metadata),
            "rows_in_full_metadata": len(source),
            "rows_in_20_species_source_subset": len(source_rows),
            "distinct_sha256_in_source_subset": len(source_hashes),
        },
        "experiment": {
            "manifest_filename": args.experiment_manifest.name,
            "manifest_sha256": sha256(args.experiment_manifest),
            "rows": len(experiment),
            "distinct_image_hashes": len(
                {row["image_id"].lower() for row in experiment}
            ),
        },
        "reconciliation": {
            "experiment_paths_match_first_path_per_source_sha256": not missing
            and not unexpected,
            "all_image_sha256_values_match": not hash_mismatches,
            "all_genus_species_voucher_values_match": not taxon_mismatches,
            "missing_paths": missing,
            "unexpected_paths": unexpected,
            "hash_mismatches": hash_mismatches,
            "taxon_mismatches": taxon_mismatches,
            "exact_duplicate_groups": duplicate_groups,
            "duplicate_extra_source_rows": sum(
                len(rows) - 1 for rows in source_by_hash.values() if len(rows) > 1
            ),
        },
        "license_note": (
            "The current dataset card identifies CC BY-NC 4.0 and states LPF/SFB "
            "authorization for the images and metadata. This audit does not establish "
            "a license for study code, nor does it authorize commercial reuse."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
