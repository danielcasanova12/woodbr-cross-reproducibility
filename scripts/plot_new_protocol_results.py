#!/usr/bin/env python3
"""Render deterministic LOSO/LOGO figures from the independently audited outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT
METHODS = ("msp", "energy")
METHOD_LABELS = {"msp": "MSP", "energy": "Energy"}
COLORS = {"correct": "#009E73", "wrong": "#D55E00", "rejected": "#9DA3AA"}
REJECT = "REJECTED"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "svg.hashsalt": "woodbr-review-2026-12-10",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_pair(fig, stem: str) -> list[Path]:
    paths = [OUT / f"{stem}.png", OUT / f"{stem}.svg"]
    for path in paths:
        metadata = (
            {"Creator": "WoodBR-Cross review analysis", "Date": None}
            if path.suffix == ".svg"
            else {"Software": "WoodBR-Cross review analysis"}
        )
        fig.savefig(
            path,
            dpi=220 if path.suffix == ".png" else None,
            bbox_inches="tight",
            metadata=metadata,
        )
    plt.close(fig)
    return paths


def plot_loso() -> list[Path]:
    rows = [
        r
        for r in read_csv(ROOT / "new_protocol_outputs/loso/loso_species_summary.csv")
        if float(r["target"]) == 0.95
    ]
    keys = [(r["held_genus"], r["held_species"], r["method"]) for r in rows]
    if len(rows) != 22 or len(set(keys)) != len(keys):
        raise RuntimeError(
            f"Expected 11 species × 2 methods at 95%, got {len(rows)} rows"
        )
    species = sorted({(r["held_genus"], r["held_species"]) for r in rows})
    labels = [f"{genus} · {sp}" for genus, sp in species]
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 7.4), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, method in zip(axes, METHODS):
        subset = {
            (r["held_genus"], r["held_species"]): r
            for r in rows
            if r["method"] == method
        }
        y = np.arange(len(species))
        correct = np.array(
            [float(subset[s]["correct_genus_assignment_rate"]) for s in species]
        )
        wrong = np.array(
            [float(subset[s]["wrong_genus_assignment_rate"]) for s in species]
        )
        rejected = np.array([float(subset[s]["rejection_rate"]) for s in species])
        if not np.allclose(correct + wrong + rejected, 1.0, atol=1e-8):
            raise RuntimeError(f"LOSO outcomes do not sum to one for {method}")
        ax.barh(y, correct, color=COLORS["correct"], label="Gênero correto aceito")
        ax.barh(
            y,
            wrong,
            left=correct,
            color=COLORS["wrong"],
            label="Gênero conhecido incorreto aceito",
        )
        ax.barh(
            y,
            rejected,
            left=correct + wrong,
            color=COLORS["rejected"],
            label="Rejeitado",
        )
        ax.set_title(METHOD_LABELS[method])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Proporção das decisões de vouchers desconhecidos")
        ax.grid(axis="x", color="#D9DDE2", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(species)), labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Espécie retida (LOSO)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle(
        "LOSO: desfecho das decisões por espécie retida · limiar calibrado para 95%",
        y=1.02,
    )
    return save_pair(fig, "figure_loso_species_outcomes_95")


def plot_logo_far() -> list[Path]:
    rows = [
        r
        for r in read_csv(ROOT / "logo_genus_summary_recomputed.csv")
        if float(r["target"]) == 0.95
    ]
    if len(rows) != 28:
        raise RuntimeError(
            f"Expected 14 held genera × 2 methods at 95%, got {len(rows)} rows"
        )
    genus_mean = {}
    for genus in sorted({r["held_genus"] for r in rows}):
        genus_mean[genus] = np.mean(
            [
                float(r["false_acceptance_rate"])
                for r in rows
                if r["held_genus"] == genus
            ]
        )
    genera = sorted(genus_mean, key=lambda g: (genus_mean[g], g))
    y = np.arange(len(genera))
    fig, ax = plt.subplots(figsize=(10.8, 7.4), constrained_layout=True)
    offsets = {"msp": -0.18, "energy": 0.18}
    colors = {"msp": "#0072B2", "energy": "#D55E00"}
    for method in METHODS:
        by_genus = {r["held_genus"]: r for r in rows if r["method"] == method}
        values = np.array([float(by_genus[g]["false_acceptance_rate"]) for g in genera])
        low = np.array([float(by_genus[g]["far_ci95_low"]) for g in genera])
        high = np.array([float(by_genus[g]["far_ci95_high"]) for g in genera])
        ax.barh(
            y + offsets[method],
            values,
            height=0.32,
            color=colors[method],
            label=METHOD_LABELS[method],
            alpha=0.92,
        )
        ax.errorbar(
            values,
            y + offsets[method],
            xerr=np.vstack([values - low, high - values]),
            fmt="none",
            ecolor="#222222",
            elinewidth=0.8,
            capsize=2,
        )
    ax.set_yticks(y, genera)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Falsa aceitação entre vouchers do gênero retido")
    ax.set_ylabel("Gênero completamente ausente do treino (LOGO)")
    ax.set_title("LOGO: falsa aceitação por gênero · IC hierárquico de 95% por voucher")
    ax.grid(axis="x", color="#D9DDE2", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.invert_yaxis()
    return save_pair(fig, "figure_logo_far_by_genus_95")


def plot_logo_confusion() -> list[Path]:
    rows = read_csv(ROOT / "logo_confusion_unknown_long.csv")
    genera = sorted({r["true_genus"] for r in rows})
    destinations = sorted(
        {
            r["predicted_genus_or_rejected"]
            for r in rows
            if r["predicted_genus_or_rejected"] != REJECT
        }
    ) + [REJECT]
    if len(genera) != 14 or len(destinations) != 15 or len(rows) != 14 * 15 * 2:
        raise RuntimeError(
            "LOGO confusion matrix must contain 14×15 cells for each method"
        )
    matrices = {}
    vmax = 0.0
    for method in METHODS:
        matrix = np.zeros((len(genera), len(destinations)), dtype=float)
        lookup = {
            (r["true_genus"], r["predicted_genus_or_rejected"]): r
            for r in rows
            if r["method"] == method
        }
        for i, genus in enumerate(genera):
            for j, destination in enumerate(destinations):
                r = lookup[(genus, destination)]
                matrix[i, j] = float(r["percent_of_all_evaluations"])
        matrices[method] = matrix
        vmax = max(vmax, float(matrix.max()))
    fig, axes = plt.subplots(
        1, 2, figsize=(17.0, 8.4), sharey=True, constrained_layout=True
    )
    images = []
    for ax, method in zip(axes, METHODS):
        image = ax.imshow(
            matrices[method], cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto"
        )
        images.append(image)
        ax.set_title(METHOD_LABELS[method])
        ax.set_xticks(
            np.arange(len(destinations)),
            ["Rejeitado" if x == REJECT else x for x in destinations],
            rotation=60,
            ha="right",
        )
        ax.set_yticks(np.arange(len(genera)), genera)
        ax.set_xlabel(
            "Destino da decisão (percentual de todas as avaliações do gênero)"
        )
        ax.set_xticks(np.arange(-0.5, len(destinations), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(genera), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.45)
        ax.tick_params(which="minor", bottom=False, left=False)
        # Keep the dense matrix readable: annotate cells with at least 5%.
        for i in range(len(genera)):
            for j in range(len(destinations)):
                value = matrices[method][i, j]
                if value >= 5:
                    ax.text(
                        j,
                        i,
                        f"{value:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if value > vmax * 0.55 else "black",
                    )
    axes[0].set_ylabel("Gênero desconhecido retido (linha)")
    fig.colorbar(images[-1], ax=axes, shrink=0.77, label="Decisões (%)")
    fig.suptitle(
        "LOGO: destinos das decisões de vouchers de gêneros desconhecidos · alvo conhecido 95%",
        y=1.02,
    )
    return save_pair(fig, "figure_logo_unknown_destinations_95")


def main() -> None:
    # Fix SVG-generated IDs and remove environment-dependent timestamps.
    inputs = [
        ROOT / "new_protocol_outputs/loso/loso_species_summary.csv",
        ROOT / "logo_genus_summary_recomputed.csv",
        ROOT / "logo_confusion_unknown_long.csv",
    ]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    plotters = [plot_loso, plot_logo_far, plot_logo_confusion]
    first_outputs = []
    for plotter in plotters:
        first_outputs.extend(plotter())
    first_hashes = {p.name: sha256(p) for p in first_outputs}
    # Render a second time from the same inputs and require byte-identical artifacts.
    second_outputs = []
    for plotter in plotters:
        second_outputs.extend(plotter())
    second_hashes = {p.name: sha256(p) for p in second_outputs}
    if first_hashes != second_hashes:
        differences = {
            name: (first_hashes.get(name), second_hashes.get(name))
            for name in set(first_hashes) | set(second_hashes)
            if first_hashes.get(name) != second_hashes.get(name)
        }
        raise RuntimeError(f"Figure byte reproducibility failed: {differences}")
    audit = {
        "status": "pass",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "render_count": 2,
        "figure_count": len(first_outputs),
        "input_sha256": {p.name: sha256(p) for p in inputs},
        "figure_sha256": second_hashes,
        "figures": [p.name for p in second_outputs],
        "reproducibility": "all PNG/SVG files were byte-identical across two consecutive renders",
    }
    (ROOT / "new_protocol_figures_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
