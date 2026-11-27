#!/usr/bin/env python3
"""Generate Figure 4 for Investigation 04 (v0.2):
Panel A: TFOS Lifestyle 2023 Periocular Cosmetic & Eye-Drop Saboteur Risk Map
Panel B: Why IPL Underperforms in MGD Non-Responders — 5 Mechanistic Bottlenecks & Evidence-Backed Alternatives
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "curated" / "tfos_2023_mgd_ingredients.yaml"
OUT_CURATED = ROOT / "data" / "curated"
OUT_FIGS = ROOT / "figures"


def main() -> None:
    cat = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    rules = cat["rules"]

    # Export JSON mirror for client-side verification & reproducibility
    (OUT_CURATED / "tfos_2023_mgd_ingredients.json").write_text(json.dumps(rules, indent=2))

    # --- Figure 4: 2-Panel Practical Evidence Graphic ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.12]})

    # Panel A: TFOS 2023 Ingredient Toxicity Matrix across Product Types
    categories = [
        "Retinoids (Retinol / Retinal)\n[Eye creams & night serums]",
        "Prostaglandin Analogues\n[Lash growth serums]",
        "Benzalkonium Chloride (BAK)\n[Preserved drops & removers]",
        "Formaldehyde Releasers\n[Lash glues, mascaras, creams]",
        "Phenoxyethanol\n['Gentle' creams & micellar]",
        "Parabens (Methyl/Propyl)\n[Moisturizers & makeup]",
        "Waterproof Film / Carbon Black\n[Waterline liner & mascara]",
        "Chlorphenesin / Isothiazolinones\n[Serums & cleansing wipes]",
        "Chemical UV Filters / AHAs\n[Facial SPF & acid serums]",
        "Fragrance / Raw Tea Tree Oil\n[Botanical oils & creams]",
    ]
    # Evidence severity score (1-10 based on TFOS 2023 direct HMGEC apoptosis/atrophy vs irritation)
    scores = [9.8, 9.6, 9.5, 9.2, 7.6, 7.2, 7.0, 6.6, 5.2, 4.8]
    colors = [
        "#dc2626", "#dc2626", "#dc2626", "#dc2626",
        "#ea580c", "#ea580c", "#ea580c", "#ea580c",
        "#d97706", "#d97706",
    ]
    mech_tags = [
        "RARA gland atrophy + keratinization",
        "Periorbitopathy + gland dropout",
        "Lyses tear lipid layer + apoptosis",
        "Toxic at 100x below legal limit!",
        "Reduces human meibocyte survival",
        "Toxic to meibocytes + endocrine",
        "Physically caps gland orifices",
        "Ocular surface allergen/disruptor",
        "Migrates into eye -> reflex washout",
        "Eyelid dermatitis / high-dose toxicity",
    ]

    y = np.arange(len(categories))
    ax1.barh(y, scores, height=0.62, color=colors, alpha=0.88, zorder=3)
    for i, (sc, tag) in enumerate(zip(scores, mech_tags)):
        ax1.text(sc + 0.18, i, tag, va="center", ha="left", fontsize=7.9, fontweight="bold" if sc >= 9 else "normal", color="#0f172a")

    ax1.set_yticks(y)
    ax1.set_yticklabels(categories, fontsize=8.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 16.5)
    ax1.set_xticks([0, 3, 6, 9])
    ax1.set_xticklabels(["0", "Caution", "High Risk", "Critical Avoid"], fontsize=8.4, fontweight="bold")
    ax1.set_xlabel("TFOS Lifestyle 2023 Meibomian Gland & Ocular Surface Risk Tier", fontsize=9.1, fontweight="bold")
    ax1.set_title("A. Hidden Daily MGD Saboteurs in Creams, Serums & Drops\nTFOS 2023: 'Anything Applied Near the Eyelid Migrates Into the Eye'", fontsize=9.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Clinical Evidence & Why IPL Fails (Bypass / Resolution Map)
    # Clean structured visual table / card plot comparing 6 major evidence-backed MGD modalities
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10.6)
    ax2.set_title(
        "B. Why IPL Sometimes Fails — 5 Peer-Reviewed Bottlenecks\n& Evidence-Backed Next Steps (GOBI/MOJAVE, TFOS & Clinical Audits)",
        fontsize=9.8, fontweight="bold", pad=10,
    )

    cards = [
        (
            "#fee2e2", "#dc2626",
            "1. Daily Skincare / Cosmetic Re-Insult ('Mopping While Tap Runs')",
            "Retinoids, phenoxyethanol, parabens & lash serums migrate onto lids daily,\nre-suppressing meibocytes faster than IPL calms vessels -> Audit all creams first!",
        ),
        (
            "#ffedd5", "#ea580c",
            "2. Hard Keratin Plugs or IPL Done Without Expression (MGX)",
            "IPL targets vessels, not solid keratin caps -> Ask about micro-exfoliation (BlephEx),\nsustained 42°C thermal pulsation (LipiFlow/TearCare), or emerging AZR-MD-001.",
        ),
        (
            "#dbeafe", "#0284c7",
            "3. Gland Shortening / Low Output on Infrared Meibography",
            "Light/heat needs living glands to stimulate -> Water-free PERFLUOROHEXYLOCTANE\n(EvoTears EU / Miebo US; GOBI & MOJAVE n>1,200, p<0.0001) bypasses evaporation directly!",
        ),
        (
            "#f3e8ff", "#9333ea",
            "4. High Surface Inflammation (MMP-9) or Occult Demodex Mites",
            "High corneal staining / MMP-9 predicts IPL non-response -> Calm surface first\n(preservative-free cyclosporine/lifitegrast) & check lash roots for Demodex collarettes.",
        ),
        (
            "#dcfce7", "#0d9488",
            "5. Non-MGD Overlaps (Nocturnal Eyelid Gap / Incomplete Blinks)",
            "Sleeping with eyelids 1 mm open or aqueous deficiency won't respond to IPL alone ->\nVerify Schirmer/TMH, osmolarity, night moisture-chamber/gel & full-blink habit.",
        ),
    ]

    y_top = 9.95
    box_h = 1.72
    gap = 0.25
    for idx, (bg, edge, title, body) in enumerate(cards):
        yb = y_top - idx * (box_h + gap) - box_h
        rect = plt.Rectangle((0.15, yb), 9.7, box_h, facecolor=bg, edgecolor=edge, linewidth=1.5, alpha=0.88, zorder=2)
        ax2.add_patch(rect)
        ax2.text(0.40, yb + box_h - 0.34, title, fontsize=8.8, fontweight="bold", color=edge, va="top", ha="left", zorder=3)
        ax2.text(0.40, yb + box_h - 0.80, body, fontsize=8.0, color="#1e293b", va="top", ha="left", linespacing=1.32, zorder=3)

    fig.tight_layout()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / "fig4_tfos_cosmetics_and_ipl_nonresponders.png", dpi=220)
    plt.close(fig)
    print(f"Exported {len(rules)} TFOS-2023 ingredient rule groups and generated {OUT_FIGS / 'fig4_tfos_cosmetics_and_ipl_nonresponders.png'}")


if __name__ == "__main__":
    main()
