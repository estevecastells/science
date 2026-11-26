"""Vectorized 5-ancestry diploid population simulator for GlycoRef discovery analyses.

Simulates N healthy non-smoking diploid individuals per 1000 Genomes superpopulation
(EUR, EAS, AFR, AMR, SAS) using audited Ensembl 1000G Phase 3 haplotype/allele frequencies,
Dbouk et al. (2023) clinical CA 19-9 calibration, and GWAS Catalog CEA effect sizes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any
import numpy as np

from .catalog import VALID_ANCESTRIES, VariantCatalog
from .model import Z_99


@dataclass(frozen=True)
class AncestrySimulationSummary:
    ancestry: str
    n_simulated: int
    residual_corr: float
    # FUT functional group proportions (%)
    pct_fut3_null: float
    pct_fut_low: float
    pct_fut_intermediate: float
    pct_fut_high: float
    # European-only & 2-SNP FUT2 genotyping panel equity audits (%)
    eur_only_panel_misclass_pct: float
    eur_only_missed_fut_high_pct: float
    eur_only_missed_fut3_null_pct: float
    two_snp_fut2_missed_fut_high_pct: float
    # Unadjusted standard cutoff false-positive rates (%)
    std_fpr_cea_pct: float
    std_fpr_ca199_pct: float
    std_dual_fpr_observed_pct: float
    std_dual_fpr_naive_indep_pct: float
    std_dual_fpr_pleiotropy_ratio: float
    # Within FUT-high healthy carriers (%)
    fut_high_std_ca199_fpr_pct: float
    fut_high_std_cea_fpr_pct: float
    fut_high_std_dual_fpr_pct: float
    fut_high_dual_vs_naive_ratio: float
    # Within FUT-high + top-10% CEA genetics healthy carriers (%)
    fut_high_top10_cea_dual_fpr_pct: float
    # Personalized GlycoRef 99th-percentile false-positive rates (%)
    pers_fpr_cea_pct: float
    pers_fpr_ca199_pct: float
    pers_dual_fpr_pct: float
    dual_fpr_reduction_pct: float
    # Genetic variance explained (R^2)
    cea_r2_empirical: float
    ca199_r2_empirical: float
    # Correlation between ln(CEA) and ln(CA 19-9) across all healthy individuals
    total_corr_ln_markers: float


def _sample_diploid_haplotypes(
    rng: np.random.Generator,
    hap_probs: dict[str, float],
    n: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = list(hap_probs.keys())
    probs = np.array([hap_probs[k] for k in names], dtype=float)
    probs = probs / probs.sum()
    h1 = rng.choice(len(names), size=n, p=probs)
    h2 = rng.choice(len(names), size=n, p=probs)
    return h1, h2, names


def simulate_ancestry(
    ancestry: str,
    *,
    n: int = 100_000,
    residual_corr: float = 0.15,
    seed: int = 20261126,
    catalog: VariantCatalog | None = None,
) -> tuple[AncestrySimulationSummary, dict[str, np.ndarray]]:
    """Run vectorized diploid simulation for one 1000G superpopulation."""
    cat = catalog or VariantCatalog.load()
    anc = ancestry.upper()
    if anc not in VALID_ANCESTRIES:
        raise ValueError(f"Unsupported ancestry {ancestry!r}")

    # Deterministic distinct seed per ancestry
    anc_offset = VALID_ANCESTRIES.index(anc) * 1009
    rng = np.random.default_rng(seed + anc_offset)

    # 1. Sample diploid FUT2 haplotypes (v0.2: Se, se_428, se_385, se_302, se_rare_trunc)
    f2_h1, f2_h2, f2_names = _sample_diploid_haplotypes(
        rng, cat.haplotype_frequencies["FUT2"][anc], n
    )
    se_wt_idx = f2_names.index("Se")
    se428_idx = f2_names.index("se_428")
    se385_idx = f2_names.index("se_385")
    fut2_se428 = (f2_h1 == se428_idx).astype(np.int8) + (f2_h2 == se428_idx).astype(np.int8)
    fut2_se385 = (f2_h1 == se385_idx).astype(np.int8) + (f2_h2 == se385_idx).astype(np.int8)
    fut2_func = (f2_h1 == se_wt_idx).astype(np.int8) + (f2_h2 == se_wt_idx).astype(np.int8)
    fut2_nonsec = 2 - fut2_func

    # 2. Sample diploid FUT3 haplotypes: 0=Le, 1=le_202_314, 2=le_59_508, 3=le_59_1067
    f3_h1, f3_h2, f3_names = _sample_diploid_haplotypes(
        rng, cat.haplotype_frequencies["FUT3"][anc], n
    )
    le_idx = f3_names.index("Le")
    le2_idx = f3_names.index("le_202_314")
    fut3_func = (f3_h1 == le_idx).astype(np.int8) + (f3_h2 == le_idx).astype(np.int8)
    fut3_null_copies = 2 - fut3_func

    # True Dbouk 4-group codes: 0=FUT3-null, 1=FUT-low, 2=FUT-intermediate, 3=FUT-high
    true_group = np.full(n, 2, dtype=np.int8)  # default FUT-intermediate
    true_group[(fut3_func == 1) & (fut2_func >= 1)] = 1  # FUT-low
    true_group[(fut3_func >= 1) & (fut2_func == 0)] = 3  # FUT-high
    true_group[fut3_func == 0] = 0                       # FUT3-null

    # Simulate a naive European-only genotyping panel (rs601338 + FUT3 le_202_314 only)
    eur_only_fut2_func = 2 - fut2_se428
    eur_only_fut3_null = (f3_h1 == le2_idx).astype(np.int8) + (f3_h2 == le2_idx).astype(np.int8)
    eur_only_fut3_func = 2 - eur_only_fut3_null
    eur_only_group = np.full(n, 2, dtype=np.int8)
    eur_only_group[(eur_only_fut3_func == 1) & (eur_only_fut2_func >= 1)] = 1
    eur_only_group[(eur_only_fut3_func >= 1) & (eur_only_fut2_func == 0)] = 3
    eur_only_group[eur_only_fut3_func == 0] = 0

    misclass_pct = float(np.mean(eur_only_group != true_group) * 100.0)
    mask_true_high = true_group == 3
    mask_true_null = true_group == 0
    missed_high_pct = (
        float(np.mean(eur_only_group[mask_true_high] != 3) * 100.0)
        if np.any(mask_true_high)
        else 0.0
    )
    missed_null_pct = (
        float(np.mean(eur_only_group[mask_true_null] != 0) * 100.0)
        if np.any(mask_true_null)
        else 0.0
    )

    # Also audit a standard 2-SNP FUT2 panel (rs601338 + rs1047781, missing SAS se302 & rare truncating LoF)
    two_snp_fut2_func = 2 - (fut2_se428 + fut2_se385)
    two_snp_is_high = (fut3_func >= 1) & (two_snp_fut2_func == 0)
    two_snp_missed_high_pct = (
        float(np.mean(~two_snp_is_high[mask_true_high]) * 100.0)
        if np.any(mask_true_high)
        else 0.0
    )

    # 3. Compute genetic shift for CEA across all replicated loci
    fut2_beta = cat.variants["rs601338"].cea_beta_sd
    q_se = 1.0 - cat.haplotype_frequencies["FUT2"][anc]["Se"]
    cea_shift_sd = (fut2_nonsec - 2.0 * q_se) * fut2_beta
    cea_r2_analytic = 2.0 * q_se * (1.0 - q_se) * (fut2_beta ** 2)

    for spec in cat.cea_prs_variants:
        p = spec.eaf[anc]
        if spec.rsid == "rs708686":
            # Mechanistically correlate rs708686-T with FUT3 null alleles (chr19p13.3 cluster)
            # while matching exact ancestry EAF p via latent mixture
            q_le = 1.0 - cat.haplotype_frequencies["FUT3"][anc]["Le"]
            if p >= q_le:
                # Null FUT3 chromosomes carry T; functional Le chromosomes carry T at residual prob
                p_extra = min(1.0, max(0.0, (p - q_le) / max(1e-6, 1.0 - q_le)))
                t1 = (f3_h1 != le_idx) | (rng.random(n) < p_extra)
                t2 = (f3_h2 != le_idx) | (rng.random(n) < p_extra)
                dosage = t1.astype(np.int8) + t2.astype(np.int8)
            else:
                p_sub = min(1.0, max(0.0, p / max(1e-6, q_le)))
                t1 = (f3_h1 != le_idx) & (rng.random(n) < p_sub)
                t2 = (f3_h2 != le_idx) & (rng.random(n) < p_sub)
                dosage = t1.astype(np.int8) + t2.astype(np.int8)
        else:
            dosage = rng.binomial(2, p, size=n)

        cea_shift_sd = cea_shift_sd + (dosage - 2.0 * p) * spec.cea_beta_sd
        cea_r2_analytic += 2.0 * p * (1.0 - p) * (spec.cea_beta_sd ** 2)

    cea_cfg = cat.clinical_calibration["cea"]
    cea_total_sd = float(cea_cfg["total_sd_log"])
    cea_base_mu = math.log(float(cea_cfg["population_median_nonsmoker_ng_ml"]))
    cea_resid_sd = cea_total_sd * math.sqrt(max(0.50, 1.0 - min(cea_r2_analytic, 0.40)))
    cea_mu = cea_base_mu + cea_shift_sd * cea_total_sd

    # 4. Compute CA 19-9 personalized mean & within-group SD from Dbouk 2023 + B3GNT3 modifier
    ca_groups_cfg = cat.clinical_calibration["ca199_fut_groups"]
    group_names = ("FUT3-null", "FUT-low", "FUT-intermediate", "FUT-high")
    group_mu = np.array(
        [
            math.log(ca_groups_cfg[g]["upper_99_u_ml"])
            - Z_99 * float(ca_groups_cfg[g]["within_group_sd_log"])
            for g in group_names
        ],
        dtype=float,
    )
    group_sd = np.array(
        [float(ca_groups_cfg[g]["within_group_sd_log"]) for g in group_names],
        dtype=float,
    )
    ca_mu = group_mu[true_group].copy()
    ca_sd = group_sd[true_group].copy()

    # Apply B3GNT3 modifier to CA 19-9 producers (non-FUT3-null)
    for spec in cat.ca199_modifier_variants:
        p = spec.eaf[anc]
        dosage = rng.binomial(2, p, size=n)
        non_null = true_group != 0
        ca_mu[non_null] += (dosage[non_null] - 2.0 * p) * spec.ca199_beta_sd * ca_sd[non_null]
        ca_sd[non_null] *= math.sqrt(1.0 - 0.007)

    # 5. Sample correlated bivariate residuals (z1, z2) with correlation = residual_corr
    z1 = rng.standard_normal(n)
    z_indep = rng.standard_normal(n)
    z2 = residual_corr * z1 + math.sqrt(max(0.0, 1.0 - residual_corr ** 2)) * z_indep

    ln_cea = cea_mu + cea_resid_sd * z1
    ln_ca199 = ca_mu + ca_sd * z2
    cea_obs = np.exp(ln_cea)
    ca199_obs = np.exp(ln_ca199)

    # Personalized 99th-percentile limits per individual
    cea_pers_p99 = np.exp(cea_mu + Z_99 * cea_resid_sd)
    ca199_pers_p99 = np.exp(ca_mu + Z_99 * ca_sd)

    # 6. Compute standard vs personalized false-positive metrics
    std_cea = float(cat.standard_cutoffs["cea_nonsmoker_ng_ml"])
    std_ca = float(cat.standard_cutoffs["ca199_u_ml"])

    flag_cea_std = cea_obs > std_cea
    flag_ca_std = ca199_obs > std_ca
    flag_dual_std = flag_cea_std & flag_ca_std

    fpr_cea_std = float(np.mean(flag_cea_std))
    fpr_ca_std = float(np.mean(flag_ca_std))
    fpr_dual_obs = float(np.mean(flag_dual_std))
    fpr_dual_naive = fpr_cea_std * fpr_ca_std
    pleio_ratio = fpr_dual_obs / max(fpr_dual_naive, 1e-12)

    # Within FUT-high healthy carriers
    fh_ca_fpr = float(np.mean(flag_ca_std[mask_true_high])) if np.any(mask_true_high) else 0.0
    fh_cea_fpr = float(np.mean(flag_cea_std[mask_true_high])) if np.any(mask_true_high) else 0.0
    fh_dual_fpr = float(np.mean(flag_dual_std[mask_true_high])) if np.any(mask_true_high) else 0.0
    fh_dual_ratio = fh_dual_fpr / max(fpr_dual_naive, 1e-12)

    # Within FUT-high AND top 10% CEA genetic score
    top10_cea_thresh = float(np.quantile(cea_shift_sd, 0.90))
    mask_fh_top10 = mask_true_high & (cea_shift_sd >= top10_cea_thresh)
    fh_top10_dual = (
        float(np.mean(flag_dual_std[mask_fh_top10])) if np.any(mask_fh_top10) else 0.0
    )

    # Personalized GlycoRef 99th-percentile flags
    flag_cea_pers = cea_obs > cea_pers_p99
    flag_ca_pers = ca199_obs > ca199_pers_p99
    flag_dual_pers = flag_cea_pers & flag_ca_pers

    fpr_cea_pers = float(np.mean(flag_cea_pers))
    fpr_ca_pers = float(np.mean(flag_ca_pers))
    fpr_dual_pers = float(np.mean(flag_dual_pers))
    dual_red_pct = (1.0 - fpr_dual_pers / max(fpr_dual_obs, 1e-12)) * 100.0

    # Empirical variance explained
    cea_r2_emp = float(np.var(cea_mu) / np.var(ln_cea))
    ca_r2_emp = float(np.var(ca_mu) / np.var(ln_ca199))
    total_corr = float(np.corrcoef(ln_cea, ln_ca199)[0, 1])

    summary = AncestrySimulationSummary(
        ancestry=anc,
        n_simulated=n,
        residual_corr=residual_corr,
        pct_fut3_null=round(float(np.mean(true_group == 0) * 100.0), 2),
        pct_fut_low=round(float(np.mean(true_group == 1) * 100.0), 2),
        pct_fut_intermediate=round(float(np.mean(true_group == 2) * 100.0), 2),
        pct_fut_high=round(float(np.mean(true_group == 3) * 100.0), 2),
        eur_only_panel_misclass_pct=round(misclass_pct, 2),
        eur_only_missed_fut_high_pct=round(missed_high_pct, 2),
        eur_only_missed_fut3_null_pct=round(missed_null_pct, 2),
        two_snp_fut2_missed_fut_high_pct=round(two_snp_missed_high_pct, 2),
        std_fpr_cea_pct=round(fpr_cea_std * 100.0, 3),
        std_fpr_ca199_pct=round(fpr_ca_std * 100.0, 3),
        std_dual_fpr_observed_pct=round(fpr_dual_obs * 100.0, 4),
        std_dual_fpr_naive_indep_pct=round(fpr_dual_naive * 100.0, 4),
        std_dual_fpr_pleiotropy_ratio=round(pleio_ratio, 2),
        fut_high_std_ca199_fpr_pct=round(fh_ca_fpr * 100.0, 2),
        fut_high_std_cea_fpr_pct=round(fh_cea_fpr * 100.0, 2),
        fut_high_std_dual_fpr_pct=round(fh_dual_fpr * 100.0, 3),
        fut_high_dual_vs_naive_ratio=round(fh_dual_ratio, 2),
        fut_high_top10_cea_dual_fpr_pct=round(fh_top10_dual * 100.0, 2),
        pers_fpr_cea_pct=round(fpr_cea_pers * 100.0, 3),
        pers_fpr_ca199_pct=round(fpr_ca_pers * 100.0, 3),
        pers_dual_fpr_pct=round(fpr_dual_pers * 100.0, 4),
        dual_fpr_reduction_pct=round(dual_red_pct, 1),
        cea_r2_empirical=round(cea_r2_emp, 4),
        ca199_r2_empirical=round(ca_r2_emp, 4),
        total_corr_ln_markers=round(total_corr, 4),
    )

    arrays = {
        "cea": cea_obs,
        "ca199": ca199_obs,
        "true_group": true_group,
        "cea_shift_sd": cea_shift_sd,
        "fut2_nonsec": fut2_nonsec,
        "fut3_null": fut3_null_copies,
    }
    return summary, arrays


def simulate_all_ancestries(
    *,
    n_per_ancestry: int = 100_000,
    residual_corr: float = 0.15,
    seed: int = 20261126,
    catalog: VariantCatalog | None = None,
) -> list[dict[str, Any]]:
    cat = catalog or VariantCatalog.load()
    rows: list[dict[str, Any]] = []
    for anc in VALID_ANCESTRIES:
        summary, _ = simulate_ancestry(
            anc,
            n=n_per_ancestry,
            residual_corr=residual_corr,
            seed=seed,
            catalog=cat,
        )
        rows.append(asdict(summary))
    return rows
