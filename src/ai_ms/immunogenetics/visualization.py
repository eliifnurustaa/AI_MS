"""Visualization tools for immunogenetics analysis."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from ai_ms.utils.plotting import setup_plot_style, COLORS


def plot_binding_pocket_diagram() -> plt.Figure:
    """Create schematic diagram of HLA-DR2 binding pocket with MBP85-99."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    # MBP85-99 peptide: ENPVVHFFKNIVTPR
    peptide = "ENPVVHFFKNIVTPR"
    positions = ["flank", "flank", "P1", "P2", "P3", "P4", "P5", "P6",
                 "P7", "P8", "P9", "flank", "flank", "flank", "flank"]

    roles = {
        "P1": ("anchor", COLORS["ms_aggressive"]),
        "P4": ("anchor", COLORS["ms_aggressive"]),
        "P2": ("TCR contact", COLORS["myelin"]),
        "P3": ("TCR contact", COLORS["myelin"]),
        "P5": ("TCR contact", COLORS["myelin"]),
    }

    # Draw peptide backbone
    y_base = 3.0
    for i, (aa, pos) in enumerate(zip(peptide, positions)):
        x = i * 1.0 + 0.5

        role, color = roles.get(pos, ("spacer", "#CCCCCC"))

        if pos.startswith("P"):
            # Draw pocket below for anchors, above for TCR contacts
            if role == "anchor":
                # Pocket below (buried)
                pocket = mpatches.FancyBboxPatch(
                    (x - 0.35, y_base - 1.5), 0.7, 1.2,
                    boxstyle="round,pad=0.1", facecolor=color, alpha=0.2,
                    edgecolor=color, linewidth=2)
                ax.add_patch(pocket)
                ax.annotate(pos, (x, y_base - 0.9), ha="center", fontsize=8,
                            fontweight="bold", color=color)
            else:
                # TCR contact above (solvent exposed)
                ax.annotate(f"↑ {pos}\nTCR", (x, y_base + 0.8), ha="center",
                            fontsize=7, color=color, fontweight="bold")

        # Residue circle
        circle = plt.Circle((x, y_base), 0.35, facecolor=color if pos.startswith("P") else "#E0E0E0",
                             edgecolor="black", linewidth=1.5, alpha=0.8)
        ax.add_patch(circle)
        ax.text(x, y_base, aa, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x, y_base - 0.5, str(85 + i), ha="center", fontsize=7, color="gray")

    # Draw MHC groove
    groove = mpatches.FancyBboxPatch((-0.2, y_base - 2.0), 15.4, 0.3,
                                     boxstyle="round,pad=0.05",
                                     facecolor="#FFD700", alpha=0.3,
                                     edgecolor="#DAA520", linewidth=2)
    ax.add_patch(groove)
    ax.text(7.5, y_base - 2.2, "HLA-DR2 (DRB1*15:01) Binding Groove",
            ha="center", fontsize=10, fontweight="bold", color="#DAA520")

    # P4 pocket highlight
    ax.annotate("P4 Pocket\n(DRβ-71 Ala)\nAccommodates Phe",
                (5.5, y_base - 1.5), xytext=(10, y_base - 2.8),
                fontsize=9, ha="center", fontweight="bold",
                color=COLORS["ms_aggressive"],
                arrowprops=dict(arrowstyle="->", color=COLORS["ms_aggressive"]))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=COLORS["ms_aggressive"], alpha=0.6, label="Anchor residue (buried)"),
        mpatches.Patch(facecolor=COLORS["myelin"], alpha=0.6, label="TCR contact (exposed)"),
        mpatches.Patch(facecolor="#E0E0E0", alpha=0.6, label="Flanking/spacer"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9)

    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(y_base - 3.5, y_base + 2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("MBP85-99 Peptide Binding to HLA-DR2 (HLA-DRB1*15:01)\n"
                 "Anchor and TCR Contact Residues", fontsize=13, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_hla_comparison() -> plt.Figure:
    """Compare HLA alleles and their MS association."""
    setup_plot_style()

    alleles = ["HLA-DRB1*15:01\n(HLA-DR2)", "HLA-DRB1*03:01\n(HLA-DR3)",
               "HLA-DRB1*04:01\n(HLA-DR4)", "HLA-A*02:01"]
    odds_ratios = [3.08, 1.5, 0.8, 0.58]
    colors = [COLORS["ms_aggressive"] if or_ > 1.5 else
              (COLORS["ms_stable"] if or_ < 1 else "#FFC107")
              for or_ in odds_ratios]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(alleles, odds_ratios, color=colors, edgecolor="white", height=0.6)
    ax.axvline(x=1.0, color="black", linestyle="--", alpha=0.5, label="OR = 1.0 (neutral)")
    ax.set_xlabel("Odds Ratio (OR) for MS", fontsize=12)
    ax.set_title("HLA Alleles and MS Susceptibility", fontweight="bold")
    ax.legend()

    for bar, val in zip(bars, odds_ratios):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"OR={val:.2f}", va="center", fontweight="bold")

    fig.tight_layout()
    return fig
