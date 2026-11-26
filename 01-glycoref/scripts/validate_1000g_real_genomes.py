"""Empirical validation of GlycoRef across ALL 2,504 REAL phased human genomes
from the 1000 Genomes Project Phase 3 (5,008 real chromosomes across 5 superpopulations
and 26 subpopulations).

Verifies directly on real phased DNA:
  1. Cis-linkage architecture of FUT3 (le_202_314, le_59_508, le_59_1067, and African 484A rs28362463!)
  2. South Asian FUT2 se302 (rs200157007) trans-complementarity & real individual flips into FUT-high
  3. Real vs. simulated FUT functional group proportions & CEA polygenic shift distributions
  4. Real empirical correlation between genetic CEA shift and genetic CA 19-9 shift under real LD
  5. Generates publication Figure 6 (figures/fig6_1000g_real_genomes_validation.png)
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from glycoref.catalog import VALID_ANCESTRIES, VariantCatalog
from glycoref.haplotypes import call_dbouk_fut_group, call_fut2, call_fut3
from glycoref.model import GlycoRefModel
from glycoref.parsers import parse_genotype_string

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CUR_DIR = ROOT / "data" / "curated"
FIG_DIR = ROOT / "figures"


def _phased_alleles(gt: str) -> tuple[str, str]:
    sep = "|" if "|" in gt else "/"
    a, b = gt.strip().upper().split(sep)
    return a, b


def audit_real_haplotypes(samples: dict[str, dict], by_rsid: dict[str, dict[str, str]]) -> dict:
    """Inspect real phased 5,008 chromosomes for FUT3 cis-LD and FUT2 trans-exclusivity."""
    fut3_hap_counts: dict[str, Counter] = {anc: Counter() for anc in VALID_ANCESTRIES}
    fut2_hap_counts: dict[str, Counter] = {anc: Counter() for anc in VALID_ANCESTRIES}
    afr_484_breakdown = Counter()
    sas_se302_vs_428 = Counter()

    for sid, meta in samples.items():
        anc = meta["super_pop"]
        if anc not in VALID_ANCESTRIES:
            continue
        # FUT3 phased alleles on chr 0 and chr 1
        g59 = _phased_alleles(by_rsid["rs28362459"][sid])
        g202 = _phased_alleles(by_rsid["rs812936"][sid])
        g314 = _phased_alleles(by_rsid["rs778986"][sid])
        g508 = _phased_alleles(by_rsid["rs3745635"][sid])
        g1067 = _phased_alleles(by_rsid["rs3894326"][sid])
        g484 = _phased_alleles(by_rsid["rs28362463"][sid])

        g_f2_428 = _phased_alleles(by_rsid["rs601338"][sid])
        g_f2_385 = _phased_alleles(by_rsid["rs1047781"][sid])
        g_f2_302 = _phased_alleles(by_rsid["rs200157007"][sid])

        for idx in (0, 1):
            bits = []
            if g59[idx] == "C": bits.append("59G")
            if g202[idx] == "G": bits.append("202C")
            if g314[idx] == "A": bits.append("314T")
            if g484[idx] == "T": bits.append("484A")
            if g508[idx] == "T": bits.append("508A")
            if g1067[idx] == "T": bits.append("1067A")
            hap_str = "+".join(bits) if bits else "Le(WT)"
            fut3_hap_counts[anc][hap_str] += 1
            if anc == "AFR" and g484[idx] == "T":
                afr_484_breakdown[hap_str] += 1

            f2_bits = []
            if g_f2_428[idx] == "A": f2_bits.append("se428")
            if g_f2_385[idx] == "T": f2_bits.append("se385")
            if g_f2_302[idx] == "T": f2_bits.append("se302")
            f2_str = "+".join(f2_bits) if f2_bits else "Se(WT)"
            fut2_hap_counts[anc][f2_str] += 1
            if anc == "SAS":
                sas_se302_vs_428[f2_str] += 1

    # Measure empirical cis-co-occurrence metrics
    # 1. What fraction of 202C chromosomes ALSO carry 314T (and vice versa)?
    all_f3 = Counter()
    for c in fut3_hap_counts.values():
        all_f3.update(c)
    n_202 = sum(cnt for h, cnt in all_f3.items() if "202C" in h)
    n_314 = sum(cnt for h, cnt in all_f3.items() if "314T" in h)
    n_both_202_314 = sum(cnt for h, cnt in all_f3.items() if "202C" in h and "314T" in h)

    # 2. What fraction of 508A / 1067A chromosomes carry 59G in cis?
    n_508 = sum(cnt for h, cnt in all_f3.items() if "508A" in h)
    n_508_with_59 = sum(cnt for h, cnt in all_f3.items() if "508A" in h and "59G" in h)
    n_1067 = sum(cnt for h, cnt in all_f3.items() if "1067A" in h)
    n_1067_with_59 = sum(cnt for h, cnt in all_f3.items() if "1067A" in h and "59G" in h)

    # 3. Are African 484A (rs28362463) chromosomes cis with 508A or INDEPENDENT?
    afr_484_total = sum(afr_484_breakdown.values())
    afr_484_with_508 = sum(cnt for h, cnt in afr_484_breakdown.items() if "508A" in h)
    afr_484_with_59 = sum(cnt for h, cnt in afr_484_breakdown.items() if "59G" in h)
    afr_484_alone_or_59_only = afr_484_total - afr_484_with_508

    # 4. Are South Asian se302 and se428 mutually exclusive (trans) on chromosomes?
    sas_se302_cis_with_428 = sum(cnt for h, cnt in sas_se302_vs_428.items() if "se302" in h and "se428" in h)
    sas_se302_total = sum(cnt for h, cnt in sas_se302_vs_428.items() if "se302" in h)

    return {
        "fut3_top_haplotypes_by_ancestry": {
            anc: dict(c.most_common(8)) for anc, c in fut3_hap_counts.items()
        },
        "fut2_haplotypes_by_ancestry": {
            anc: dict(c.most_common(6)) for anc, c in fut2_hap_counts.items()
        },
        "cis_ld_verification": {
            "fut3_202C_chroms": n_202,
            "fut3_314T_chroms": n_314,
            "fut3_both_202C_314T_chroms": n_both_202_314,
            "pct_314T_cis_with_202C": round(100.0 * n_both_202_314 / max(1, n_314), 2),
            "fut3_508A_chroms": n_508,
            "pct_508A_cis_with_59G": round(100.0 * n_508_with_59 / max(1, n_508), 2),
            "fut3_1067A_chroms": n_1067,
            "pct_1067A_cis_with_59G": round(100.0 * n_1067_with_59 / max(1, n_1067), 2),
            "afr_484A_total_chroms": afr_484_total,
            "afr_484A_with_508A_chroms": afr_484_with_508,
            "afr_484A_with_59G_chroms": afr_484_with_59,
            "afr_484A_independent_of_508A_chroms": afr_484_alone_or_59_only,
            "afr_484A_breakdown": dict(afr_484_breakdown),
            "sas_se302_total_chroms": sas_se302_total,
            "sas_se302_cis_with_se428_chroms": sas_se302_cis_with_428,
        },
    }


def score_all_2504_genomes(
    samples: dict[str, dict],
    by_rsid: dict[str, dict[str, str]],
    cat: VariantCatalog,
) -> pd.DataFrame:
    model = GlycoRefModel(cat)
    records = []
    available_rsids = [r for r, d in by_rsid.items() if d]

    for sid, meta in samples.items():
        anc = meta["super_pop"]
        if anc not in VALID_ANCESTRIES:
            continue
        calls = {}
        for rsid in available_rsids:
            if rsid not in cat.variants:
                continue
            gt_raw = by_rsid[rsid].get(sid)
            if gt_raw:
                parsed = parse_genotype_string(rsid, gt_raw)
                if parsed is not None:
                    calls[rsid] = parsed

        # Full GlycoRef v0.2 assessment
        res_full = model.score(calls, ancestry=anc, smoker=False)

        # Compare against 2-SNP FUT2 panel (dropping rs200157007)
        calls_2snp = {k: v for k, v in calls.items() if k != "rs200157007"}
        fut2_2snp = call_fut2(calls_2snp)
        fut3_full = res_full.fut3
        grp_2snp = call_dbouk_fut_group(fut2_2snp, fut3_full)

        # Compare against naive unphased SNP-counting bug on FUT3 (summing 202C+314T+508A+1067A)
        naive_fut3_null = (
            calls["rs812936"].count_allele("G")
            + calls["rs778986"].count_allele("A")
            + calls["rs3745635"].count_allele("T")
            + calls["rs3894326"].count_allele("T")
        )
        naive_called_null = naive_fut3_null >= 2
        true_is_null = res_full.fut_group == "FUT3-null"

        # Compare against minimal EUR-tag panel (rs601338 + le^2 only)
        calls_eur_min = {k: v for k, v in calls.items() if k in ("rs601338", "rs812936", "rs778986")}
        grp_eur_min = call_dbouk_fut_group(call_fut2(calls_eur_min), call_fut3(calls_eur_min))

        records.append(
            {
                "sample": sid,
                "pop": meta["pop"],
                "ancestry": anc,
                "fut_group_v02": res_full.fut_group,
                "fut_group_2snp": grp_2snp,
                "fut_group_eur_min": grp_eur_min,
                "naive_fut3_false_null": naive_called_null and not true_is_null,
                "cea_shift_sd": res_full.cea.genetic_shift_sd,
                "cea_p99": res_full.cea.personalized_p99,
                "ca199_shift_sd": res_full.ca199.genetic_shift_sd,
                "ca199_p99": res_full.ca199.personalized_p99,
                "rs9621_copies": calls["rs9621"].count_allele("A") if "rs9621" in calls else 0,
                "rs41309437_copies": calls["rs41309437"].count_allele("A") if "rs41309437" in calls else 0,
            }
        )
    return pd.DataFrame(records)


def plot_fig6_real_validation(df: pd.DataFrame, sim_df: pd.DataFrame) -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200)
    ancestries = list(VALID_ANCESTRIES)
    x = np.arange(len(ancestries))
    w = 0.27

    # Panel A: Real 2,504 Human Genomes vs 500k Simulator (FUT-high & FUT3-null)
    real_fh = [float((df[df["ancestry"] == a]["fut_group_v02"] == "FUT-high").mean() * 100.0) for a in ancestries]
    sim_fh = [float(sim_df.loc[sim_df["ancestry"] == a, "pct_fut_high"].iloc[0]) for a in ancestries]
    real_2snp_fh = [float((df[df["ancestry"] == a]["fut_group_2snp"] == "FUT-high").mean() * 100.0) for a in ancestries]

    ax1.bar(x - w, real_2snp_fh, width=w, label="Real 1000G (2-SNP FUT2 panel)", color="#94a3b8")
    ax1.bar(x, real_fh, width=w, label="Real 1000G Phase 3 (N = 2,504 humans, GlycoRef v0.2)", color="#e11d48")
    ax1.bar(x + w, sim_fh, width=w, label="GlycoRef v0.2 Simulator (N = 500,000)", color="#1e293b", alpha=0.82)

    for i in range(len(ancestries)):
        ax1.text(x[i], real_fh[i] + 0.4, f"{real_fh[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#be123c")
        ax1.text(x[i] + w, sim_fh[i] + 0.4, f"{sim_fh[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#1e293b")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{a}\n(n={int((df['ancestry']==a).sum())})" for a in ancestries], fontsize=9, fontweight="bold")
    ax1.set_ylabel("FUT-high Prevalence (%)", fontsize=9.8)
    ax1.set_ylim(0, 27.0)
    ax1.grid(axis="y")
    ax1.set_title("A. Real Phased Human Genomes (1000G, N = 2,504)\nConfirm Simulator & South Asian se³⁰² Jump", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.2)

    # Panel B: Two real-world bioinformatics traps quantified directly on 2,504 real humans
    w2 = 0.34
    naive_cis_err = [float(df[df["ancestry"] == a]["naive_fut3_false_null"].mean() * 100.0) for a in ancestries]
    eur_min_err = [
        float((df[df["ancestry"] == a]["fut_group_eur_min"] != df[df["ancestry"] == a]["fut_group_v02"]).mean() * 100.0)
        for a in ancestries
    ]

    ax2.bar(x - w2 / 2, naive_cis_err, width=w2, label="False FUT3-null from naive cis SNP-counting bug", color="#d97706")
    ax2.bar(x + w2 / 2, eur_min_err, width=w2, label="Misclassification from minimal EUR-tag panel (rs601338 + le²)", color="#2563eb")

    for i in range(len(ancestries)):
        ax2.text(x[i] - w2 / 2, naive_cis_err[i] + 1.0, f"{naive_cis_err[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b45309")
        ax2.text(x[i] + w2 / 2, eur_min_err[i] + 1.0, f"{eur_min_err[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1d4ed8")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Real 1000G Individuals Misclassified (%)", fontsize=9.8)
    ax2.set_ylim(0, 72.0)
    ax2.grid(axis="y")
    ax2.set_title("B. Empirical Misclassification Traps Measured Directly\non 2,504 Real Phased Human Genomes", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.2)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_1000g_real_genomes_validation.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cat = VariantCatalog.load()
    raw = json.loads((RAW_DIR / "1000g_phase3_genotypes.json").read_text(encoding="utf-8"))
    samples = raw["samples"]
    by_rsid = raw["genotypes_by_rsid"]

    print("1. Auditing phased cis-LD & trans-exclusivity across 5,008 real human chromosomes...")
    hap_audit = audit_real_haplotypes(samples, by_rsid)
    cis = hap_audit["cis_ld_verification"]
    print(f"   FUT3 314T cis with 202C        : {cis['pct_314T_cis_with_202C']}% ({cis['fut3_both_202C_314T_chroms']}/{cis['fut3_314T_chroms']} chroms)")
    print(f"   FUT3 508A cis with 59G         : {cis['pct_508A_cis_with_59G']}% ({cis['fut3_508A_chroms']} chroms)")
    print(f"   FUT3 1067A cis with 59G        : {cis['pct_1067A_cis_with_59G']}% ({cis['fut3_1067A_chroms']} chroms)")
    print(f"   AFR FUT3 484A breakdown        : {cis['afr_484A_breakdown']} (independent of 508A: {cis['afr_484A_independent_of_508A_chroms']}/{cis['afr_484A_total_chroms']})")
    print(f"   SAS FUT2 se302 cis with se428  : {cis['sas_se302_cis_with_se428_chroms']}/{cis['sas_se302_total_chroms']} (0 = 100% mutually exclusive!)")

    print("\n2. Scoring all 2,504 real phased human genomes with GlycoRefModel...")
    df = score_all_2504_genomes(samples, by_rsid, cat)
    sim_df = pd.read_csv(CUR_DIR / "simulation_5ancestry_rho015.csv")

    summary_rows = []
    for anc in VALID_ANCESTRIES:
        sub = df[df["ancestry"] == anc]
        n_s = len(sub)
        fh_v02 = (sub["fut_group_v02"] == "FUT-high").sum()
        fh_2snp = (sub["fut_group_2snp"] == "FUT-high").sum()
        fnull = (sub["fut_group_v02"] == "FUT3-null").sum()
        naive_err = sub["naive_fut3_false_null"].sum()
        eur_err = (sub["fut_group_eur_min"] != sub["fut_group_v02"]).sum()
        corr_gen = float(np.corrcoef(sub["cea_shift_sd"], sub["ca199_shift_sd"])[0, 1])
        # Correlation among CA 19-9 producers (excluding FUT3-null where opposite-sign FUT3/6 dominates)
        prod = sub[sub["fut_group_v02"] != "FUT3-null"]
        corr_prod = float(np.corrcoef(prod["cea_shift_sd"], prod["ca199_shift_sd"])[0, 1])
        row = {
            "ancestry": anc,
            "n_real_humans": int(n_s),
            "real_fut3_null_pct": round(100.0 * fnull / n_s, 2),
            "real_fut_high_2snp_pct": round(100.0 * fh_2snp / n_s, 2),
            "real_fut_high_v02_pct": round(100.0 * fh_v02 / n_s, 2),
            "real_sas_or_other_flips_into_fut_high": int(fh_v02 - fh_2snp),
            "real_2snp_missed_fut_high_pct": round(100.0 * (fh_v02 - fh_2snp) / max(1, fh_v02), 2),
            "real_naive_cis_false_null_pct": round(100.0 * naive_err / n_s, 2),
            "real_eur_min_misclass_pct": round(100.0 * eur_err / n_s, 2),
            "real_max_personalized_cea_p99": round(float(sub["cea_p99"].max()), 2),
            "real_genetic_corr_all": round(corr_gen, 3),
            "real_genetic_corr_producers": round(corr_prod, 3),
        }
        summary_rows.append(row)

    # Also check Iberian Spanish (IBS) specifically as a clean European subpopulation example
    ibs = df[df["pop"] == "IBS"]
    ibs_stats = {
        "pop": "IBS (Iberian Spain)",
        "n": int(len(ibs)),
        "fut3_null_pct": round(float((ibs["fut_group_v02"] == "FUT3-null").mean() * 100.0), 2),
        "fut_high_pct": round(float((ibs["fut_group_v02"] == "FUT-high").mean() * 100.0), 2),
        "max_cea_p99": round(float(ibs["cea_p99"].max()), 2),
    }

    sum_df = pd.DataFrame(summary_rows)
    print("\n=== REAL 2,504 HUMAN GENOMES VALIDATION SUMMARY (1000 Genomes Phase 3) ===")
    print(sum_df.to_string(index=False))
    print("\nIberian Spain (IBS) subpopulation check:", ibs_stats)

    out_payload = {
        "n_real_humans_total": int(len(df)),
        "haplotype_and_ld_audit": hap_audit,
        "superpopulation_summary": summary_rows,
        "ibs_subpopulation": ibs_stats,
    }
    (CUR_DIR / "validation_1000g_real_2504.json").write_text(
        json.dumps(out_payload, indent=2), encoding="utf-8"
    )
    sum_df.to_csv(CUR_DIR / "validation_1000g_real_2504.csv", index=False)

    plot_fig6_real_validation(df, sim_df)
    print(f"\nGenerated {FIG_DIR / 'fig6_1000g_real_genomes_validation.png'}")


if __name__ == "__main__":
    main()
