"""Build GlycoRef v0.2 curated rare coding-variant database from gnomAD v4.1 (807,162 exomes/genomes)
and generate Figure 5 (South Asian FUT2 se302 blind spot + hidden rare coding burden across 4 genes).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CUR_DIR = ROOT / "data" / "curated"
FIG_DIR = ROOT / "figures"

# Common variants already handled directly by targeted haplotype callers
COMMON_PANEL_RSIDS = {
    "rs601338",
    "rs1047781",
    "rs200157007",
    "rs1799761",
    "rs144566043",
    "rs1800030",
    "rs1800028",
    "rs602662",
    "rs28362459",
    "rs812936",
    "rs778986",
    "rs3745635",
    "rs3894326",
    "rs28362463",
    "rs28362466",
}

TRUNCATING_CSQ = {
    "stop_gained",
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "start_lost",
}

POPS = ("nfe", "eas", "afr", "amr", "sas")
POP_LABELS = {"nfe": "EUR", "eas": "EAS", "afr": "AFR", "amr": "AMR", "sas": "SAS"}


def _pop_af(v: dict, pop: str) -> float:
    ac = an = 0
    for src in ("exome", "genome"):
        block = v.get(src)
        if not block:
            continue
        for p in block.get("populations") or []:
            if p["id"] == pop:
                ac += int(p["ac"])
                an += int(p["an"])
    return (ac / an) if an > 0 else 0.0


def _pred(v: dict, pid: str) -> float | None:
    for p in v.get("in_silico_predictors") or []:
        if p["id"] == pid:
            try:
                return float(p["value"])
            except (TypeError, ValueError):
                return None
    return None


def build_rare_catalog() -> tuple[dict, dict]:
    gn = json.loads((RAW_DIR / "gnomad_v4_coding_variants.json").read_text(encoding="utf-8"))
    by_key: dict[str, dict] = {}
    burden_summary: dict[str, dict[str, dict[str, float]]] = {}

    for sym, g in gn.items():
        burden_summary[sym] = {POP_LABELS[p]: {"trunc_af": 0.0, "damaging_miss_af": 0.0, "n_trunc": 0, "n_miss": 0} for p in POPS}
        for v in g["variants"]:
            rsids = set(v.get("rsids") or [])
            if rsids & COMMON_PANEL_RSIDS:
                continue
            csq = v.get("consequence", "")
            cadd = _pred(v, "cadd")
            revel = _pred(v, "revel_max")
            pp = _pred(v, "polyphen_max")

            is_trunc = csq in TRUNCATING_CSQ
            is_damaging_miss = (
                csq == "missense_variant"
                and (
                    (revel is not None and revel >= 0.70)
                    or (cadd is not None and cadd >= 22.0 and pp is not None and pp >= 0.90)
                )
            )
            if not (is_trunc or is_damaging_miss):
                continue

            pafs = {POP_LABELS[p]: round(_pop_af(v, p), 7) for p in POPS}
            if max(pafs.values()) <= 0.0:
                continue

            tier = "truncating_lof" if is_trunc else "damaging_missense"
            for pop_lbl, af in pafs.items():
                if af > 0:
                    if is_trunc:
                        burden_summary[sym][pop_lbl]["trunc_af"] += af
                        burden_summary[sym][pop_lbl]["n_trunc"] += 1
                    else:
                        burden_summary[sym][pop_lbl]["damaging_miss_af"] += af
                        burden_summary[sym][pop_lbl]["n_miss"] += 1

            chrom, pos_s, ref, alt = v["variant_id"].split("-")
            key = f"{chrom}:{pos_s}:{ref}:{alt}"
            by_key[key] = {
                "variant_id": v["variant_id"],
                "gene": sym,
                "rsid": next(iter(v.get("rsids") or []), None),
                "consequence": csq,
                "hgvsp": v.get("hgvsp") or v.get("hgvsc"),
                "tier": tier,
                "lof": v.get("lof"),
                "cadd": cadd,
                "revel": revel,
                "polyphen": pp,
                "af": pafs,
            }

    payload = {
        "metadata": {
            "source": "gnomAD v4.1 (807,162 exomes/genomes)",
            "genome_build": "GRCh38",
            "n_rare_coding_variants": len(by_key),
            "genes": list(gn.keys()),
            "note": "Includes single-exon FUT2/FUT3 truncating variants flagged LC by LOFTEE (END_TRUNC) plus high-confidence damaging missense (REVEL>=0.70 or CADD>=22 & PolyPhen>=0.90).",
        },
        "burden_summary": burden_summary,
        "variants_by_key": by_key,
    }
    return payload, burden_summary


def plot_fig5_gnomad_blindspots(burden_summary: dict) -> None:
    """Fig 5: South Asian FUT2 se302 blind spot + gnomAD v4.1 rare truncating/damaging carrier burden."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "figure.facecolor": "white",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=200)
    ancestries = ["EUR", "EAS", "AFR", "AMR", "SAS"]
    x = np.arange(len(ancestries))

    # Panel A: FUT-high prevalence captured by 2-SNP FUT2 panel (rs601338 + rs1047781) vs GlycoRef v0.2 (+ se302 + trunc)
    # Exact analytical Hardy-Weinberg FUT-high = (q_se^2) * (1 - q_le^2)
    q_le = {"EUR": 0.277337, "EAS": 0.323412, "AFR": 0.444024, "AMR": 0.409221, "SAS": 0.376279}
    q_se_2snp = {"EUR": 0.441352, "EAS": 0.443452, "AFR": 0.490923, "AMR": 0.342940, "SAS": 0.291411}
    q_se_v02 = {"EUR": 0.441770, "EAS": 0.455257, "AFR": 0.515326, "AMR": 0.348223, "SAS": 0.428861}

    fh_2snp = [(q_se_2snp[a] ** 2) * (1.0 - q_le[a] ** 2) * 100.0 for a in ancestries]
    fh_v02 = [(q_se_v02[a] ** 2) * (1.0 - q_le[a] ** 2) * 100.0 for a in ancestries]

    w = 0.35
    ax1.bar(x - w / 2, fh_2snp, width=w, label="Standard 2-SNP FUT2 panel (rs601338 + rs1047781)", color="#94a3b8")
    ax1.bar(x + w / 2, fh_v02, width=w, label="GlycoRef v0.2 (+ SAS se³⁰² rs200157007 & truncating LoF)", color="#e11d48")

    for i in range(len(ancestries)):
        ax1.text(x[i] - w / 2, fh_2snp[i] + 0.35, f"{fh_2snp[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#475569")
        ax1.text(x[i] + w / 2, fh_v02[i] + 0.35, f"{fh_v02[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#be123c")

    # Annotate the South Asian jump!
    ax1.annotate(
        "South Asian blind spot:\n+116% more FUT-high\n(53.8% missed by 2-SNP panels!)",
        xy=(4 + w / 2, fh_v02[4] + 1.1),
        xytext=(2.35, 22.8),
        fontsize=8.3,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff1f2", edgecolor="#fda4af"),
        arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.3),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Healthy Population Classified as FUT-high (%)", fontsize=9.8)
    ax1.set_ylim(0, 27.5)
    ax1.grid(axis="y")
    ax1.set_title("A. Uncovering the South Asian FUT2 se³⁰² Blind Spot\n(gnomAD v4.1, N = 807,162 Exomes & Genomes)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.4)

    # Panel B: Hidden rare coding carrier rate (%) beyond targeted panels across FUT2, FUT3, CEACAM5, ASGR1
    genes = ["FUT2", "FUT3", "CEACAM5", "ASGR1"]
    g_colors = {"FUT2": "#e11d48", "FUT3": "#d97706", "CEACAM5": "#2563eb", "ASGR1": "#0d9488"}
    w2 = 0.19
    for gi, sym in enumerate(genes):
        vals = []
        for anc in ancestries:
            b = burden_summary[sym][anc]
            tot_af = min(0.99, b["trunc_af"] + b["damaging_miss_af"])
            # Diploid carrier probability %
            vals.append((1.0 - (1.0 - tot_af) ** 2) * 100.0)
        offset = (gi - 1.5) * w2
        ax2.bar(x + offset, vals, width=w2, label=f"{sym} rare trunc/damaging", color=g_colors[sym])
        for i, v in enumerate(vals):
            if v >= 0.5:
                ax2.text(x[i] + offset, v + 0.12, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=g_colors[sym])

    ax2.set_xticks(x)
    ax2.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Unpaneled Rare Variant Carrier Rate (%)", fontsize=9.8)
    ax2.set_ylim(0, 10.2)
    ax2.grid(axis="y")
    ax2.set_title("B. Residual Unpaneled Rare Coding Carrier Burden\n(Beyond All Common + SAS/AFR/EAS Named Alleles)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_gnomad_v4_blindspots.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    CUR_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    payload, burden = build_rare_catalog()
    out_path = CUR_DIR / "rare_variants_v02.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {payload['metadata']['n_rare_coding_variants']} curated rare coding variants to {out_path}")
    for sym, pops in burden.items():
        line = " | ".join(
            f"{p}: trunc={d['trunc_af']*100:.3f}% miss={d['damaging_miss_af']*100:.3f}%"
            for p, d in pops.items()
        )
        print(f"  {sym:8s} -> {line}")
    plot_fig5_gnomad_blindspots(burden)
    print(f"Generated {FIG_DIR / 'fig5_gnomad_v4_blindspots.png'}")


if __name__ == "__main__":
    main()
