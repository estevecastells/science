"""Joint bivariate genotype-adjusted reference range engine for CEA & CA 19-9.

Models the joint healthy baseline distribution:
    (ln CEA, ln CA 19-9) | Genotype G, smoking ~ BivariateNormal(mu(G), Sigma_resid(G))

Calibrated to:
- Dbouk, Abe, Goggins et al. (Clin Cancer Res 2023) 4-group FUT2 x FUT3 CA 19-9 cutoffs
- Olafsson et al. (CEBP 2020; GCST009650 / GCST009648), UKB-PPP (GCST90468696 / GCST90860080),
  and Jee et al. (GCST90662869) GWAS effect sizes
- 1000 Genomes Phase 3 multi-ancestry allele frequencies for population-centered scoring
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence
import numpy as np
from scipy.stats import multivariate_normal, norm

from .catalog import VALID_ANCESTRIES, VariantCatalog
from .haplotypes import ABOResult, FUT2Result, FUT3Result, call_abo, call_dbouk_fut_group, call_fut2, call_fut3
from .parsers import GenotypeCall, RareCodingFinding

Z_95 = float(norm.ppf(0.95))
Z_975 = float(norm.ppf(0.975))
Z_99 = float(norm.ppf(0.99))


def _validate_observed_positive(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number (> 0), got {value!r}")
    return float(value)


@dataclass(frozen=True)
class MarkerRange:
    marker: str
    unit: str
    standard_cutoff: float
    personalized_median: float
    personalized_p95: float
    personalized_p99: float
    genetic_shift_sd: float
    observed_value: float | None = None
    observed_z_personalized: float | None = None
    observed_percentile_personalized: float | None = None
    exceeds_standard: bool | None = None
    exceeds_personalized_p99: bool | None = None


@dataclass(frozen=True)
class JointAssessment:
    ancestry: str
    smoker: bool
    fut2: FUT2Result | None
    fut3: FUT3Result | None
    fut_group: str
    abo: ABOResult
    cea: MarkerRange
    ca199: MarkerRange
    variants_used: dict[str, str]
    variants_missing: tuple[str, ...]
    cea_variance_explained: float
    # Joint bivariate statistics (populated when both observed CEA & CA 19-9 are supplied)
    naive_independent_joint_prob: float | None = None
    personalized_joint_prob: float | None = None
    joint_enrichment_ratio: float | None = None
    mahalanobis_distance: float | None = None
    plain_english_summary: str = ""
    rare_findings: tuple[RareCodingFinding, ...] = field(default_factory=tuple)
    clinical_warnings: tuple[str, ...] = field(default_factory=tuple)


class GlycoRefModel:
    """Joint genotype-adjusted CEA & CA 19-9 reference range engine (v0.2 with rare WGS scanning)."""

    def __init__(self, catalog: VariantCatalog | None = None) -> None:
        self.catalog = catalog or VariantCatalog.load()

    def _fut2_q_se(self, ancestry: str) -> float:
        haps = self.catalog.haplotype_frequencies["FUT2"][ancestry]
        return float(1.0 - haps["Se"])

    def _compute_cea_genetic_shift(
        self,
        calls: Mapping[str, GenotypeCall],
        fut2: FUT2Result | None,
        ancestry: str,
    ) -> tuple[float, float, dict[str, str], list[str]]:
        """Return (shift_sd_centered, explained_r2, used_variants, missing_variants)."""
        shift = 0.0
        r2 = 0.0
        used: dict[str, str] = {}
        missing: list[str] = []

        # 1. Unified multi-ancestry FUT2 non-secretor effect on CEA (+0.27 SD per non-secretor allele)
        fut2_beta = self.catalog.variants["rs601338"].cea_beta_sd
        q_se = self._fut2_q_se(ancestry)
        if fut2 is not None:
            shift += (fut2.non_secretor_alleles - 2.0 * q_se) * fut2_beta
            r2 += 2.0 * q_se * (1.0 - q_se) * (fut2_beta ** 2)
            used["FUT2"] = f"{fut2.status} ({','.join(fut2.called_from)})"
        else:
            missing.append("FUT2(rs601338/rs1047781/rs200157007)")

        # 2. Additive replicated CEA GWAS/pQTL loci (centered to ancestry population mean)
        for spec in self.catalog.cea_prs_variants:
            p = spec.eaf.get(ancestry, spec.eaf["EUR"])
            if spec.rsid in calls:
                dosage = calls[spec.rsid].count_allele(spec.effect_allele)
                shift += (dosage - 2.0 * p) * spec.cea_beta_sd
                r2 += 2.0 * p * (1.0 - p) * (spec.cea_beta_sd ** 2)
                used[f"{spec.gene}:{spec.rsid}"] = (
                    f"{'/'.join(calls[spec.rsid].alleles)} (dosage={dosage})"
                )
            else:
                missing.append(f"{spec.gene}:{spec.rsid}")

        return shift, min(r2, 0.40), used, missing

    def _compute_ca199_distribution(
        self,
        calls: Mapping[str, GenotypeCall],
        fut_group: str,
        ancestry: str,
    ) -> tuple[float, float, float, dict[str, str], list[str]]:
        """Return (mu_log, sd_log, modifier_shift_sd, used_mods, missing_mods)."""
        used: dict[str, str] = {}
        missing: list[str] = []

        # Base Dbouk et al. (2023) clinical calibration for the functional FUT group
        if fut_group in self.catalog.clinical_calibration["ca199_fut_groups"]:
            cfg = self.catalog.clinical_calibration["ca199_fut_groups"][fut_group]
            upper_99 = float(cfg["upper_99_u_ml"])
            sd_log = float(cfg["within_group_sd_log"])
            mu_log = math.log(upper_99) - Z_99 * sd_log
        else:
            # Unknown FUT group -> unadjusted population distribution (99th ~ 36 U/mL)
            sd_log = 0.78
            mu_log = math.log(36.0) - Z_99 * sd_log

        # Secondary non-FUT3 modifier (B3GNT3 rs34262244), not applied to FUT3-null non-producers
        mod_shift_sd = 0.0
        for spec in self.catalog.ca199_modifier_variants:
            p = spec.eaf.get(ancestry, spec.eaf["EUR"])
            if spec.rsid in calls:
                dosage = calls[spec.rsid].count_allele(spec.effect_allele)
                used[f"{spec.gene}:{spec.rsid}"] = (
                    f"{'/'.join(calls[spec.rsid].alleles)} (dosage={dosage})"
                )
                if fut_group != "FUT3-null":
                    mod_shift_sd += (dosage - 2.0 * p) * spec.ca199_beta_sd
            else:
                missing.append(f"{spec.gene}:{spec.rsid}")

        if fut_group != "FUT3-null":
            mu_log += mod_shift_sd * sd_log
            # Small within-group variance tightening from B3GNT3 (~0.7% R^2)
            sd_log = sd_log * math.sqrt(max(0.85, 1.0 - 0.007 if used else 1.0))

        return mu_log, sd_log, mod_shift_sd, used, missing

    def score(
        self,
        calls: Mapping[str, GenotypeCall],
        *,
        ancestry: str = "EUR",
        smoker: bool = False,
        observed_cea: float | None = None,
        observed_ca199: float | None = None,
        rare_findings: Sequence[RareCodingFinding] = (),
        assume_ref_if_missing: bool = False,
    ) -> JointAssessment:
        """Compute personalized marginal and joint (CEA, CA 19-9) healthy baselines."""
        anc = ancestry.upper()
        if anc not in VALID_ANCESTRIES:
            raise ValueError(f"Unsupported ancestry {ancestry!r}; choose from {VALID_ANCESTRIES}")

        observed_cea = _validate_observed_positive("observed_cea", observed_cea)
        observed_ca199 = _validate_observed_positive("observed_ca199", observed_ca199)

        fut2 = call_fut2(calls, rare_findings=rare_findings, assume_ref_if_missing=assume_ref_if_missing)
        fut3 = call_fut3(calls, rare_findings=rare_findings, assume_ref_if_missing=assume_ref_if_missing)
        fut_group = call_dbouk_fut_group(fut2, fut3)
        abo = call_abo(calls)

        # --- CEA distribution ---
        cea_cfg = self.catalog.clinical_calibration["cea"]
        cea_total_sd = float(cea_cfg["total_sd_log"])
        cea_base_mu = math.log(float(cea_cfg["population_median_nonsmoker_ng_ml"]))
        smoker_sd = float(cea_cfg["smoker_shift_sd"]) if smoker else 0.0

        cea_shift_sd, cea_r2, cea_used, cea_missing = self._compute_cea_genetic_shift(
            calls, fut2, anc
        )
        cea_resid_sd = cea_total_sd * math.sqrt(max(0.50, 1.0 - cea_r2))
        cea_mu = cea_base_mu + (cea_shift_sd + smoker_sd) * cea_total_sd

        cea_std_cutoff = (
            self.catalog.standard_cutoffs["cea_smoker_ng_ml"]
            if smoker
            else self.catalog.standard_cutoffs["cea_nonsmoker_ng_ml"]
        )
        cea_med = math.exp(cea_mu)
        cea_p95 = math.exp(cea_mu + Z_95 * cea_resid_sd)
        cea_p99 = math.exp(cea_mu + Z_99 * cea_resid_sd)

        cea_obs_z = None
        cea_obs_pct = None
        cea_ex_std = None
        cea_ex_p99 = None
        if observed_cea is not None and observed_cea > 0:
            cea_obs_z = (math.log(observed_cea) - cea_mu) / cea_resid_sd
            cea_obs_pct = float(norm.cdf(cea_obs_z) * 100.0)
            cea_ex_std = observed_cea > cea_std_cutoff
            cea_ex_p99 = observed_cea > cea_p99

        cea_range = MarkerRange(
            marker="CEA",
            unit="ng/mL",
            standard_cutoff=cea_std_cutoff,
            personalized_median=round(cea_med, 2),
            personalized_p95=round(cea_p95, 2),
            personalized_p99=round(cea_p99, 2),
            genetic_shift_sd=round(cea_shift_sd, 3),
            observed_value=observed_cea,
            observed_z_personalized=round(cea_obs_z, 2) if cea_obs_z is not None else None,
            observed_percentile_personalized=(
                round(cea_obs_pct, 2) if cea_obs_pct is not None else None
            ),
            exceeds_standard=cea_ex_std,
            exceeds_personalized_p99=cea_ex_p99,
        )

        # --- CA 19-9 distribution ---
        ca_mu, ca_sd, ca_mod_sd, ca_used, ca_missing = self._compute_ca199_distribution(
            calls, fut_group, anc
        )
        ca_std_cutoff = self.catalog.standard_cutoffs["ca199_u_ml"]
        ca_med = math.exp(ca_mu)
        ca_p95 = math.exp(ca_mu + Z_95 * ca_sd)
        ca_p99 = math.exp(ca_mu + Z_99 * ca_sd)

        # Shift of CA 19-9 relative to unadjusted population median (~6.0 U/mL)
        unadj_ca_mu = math.log(36.0) - Z_99 * 0.78
        ca_shift_sd = (ca_mu - unadj_ca_mu) / 0.78

        ca_obs_z = None
        ca_obs_pct = None
        ca_ex_std = None
        ca_ex_p99 = None
        if observed_ca199 is not None and observed_ca199 > 0:
            ca_obs_z = (math.log(observed_ca199) - ca_mu) / ca_sd
            ca_obs_pct = float(norm.cdf(ca_obs_z) * 100.0)
            ca_ex_std = observed_ca199 > ca_std_cutoff
            ca_ex_p99 = observed_ca199 > ca_p99

        ca_range = MarkerRange(
            marker="CA 19-9",
            unit="U/mL",
            standard_cutoff=ca_std_cutoff,
            personalized_median=round(ca_med, 2),
            personalized_p95=round(ca_p95, 2),
            personalized_p99=round(ca_p99, 2),
            genetic_shift_sd=round(ca_shift_sd, 3),
            observed_value=observed_ca199,
            observed_z_personalized=round(ca_obs_z, 2) if ca_obs_z is not None else None,
            observed_percentile_personalized=(
                round(ca_obs_pct, 2) if ca_obs_pct is not None else None
            ),
            exceeds_standard=ca_ex_std,
            exceeds_personalized_p99=ca_ex_p99,
        )

        # --- Joint bivariate exceedance calculation ---
        rho = float(cea_cfg["residual_corr_with_ca199"])
        naive_joint_prob = None
        pers_joint_prob = None
        enrichment_ratio = None
        mahalanobis = None

        if (
            observed_cea is not None
            and observed_ca199 is not None
            and observed_cea > 0
            and observed_ca199 > 0
        ):
            # Naive independent unadjusted upper-tail product P(CEA>=x) * P(CA19-9>=y)
            p_cea_naive = float(
                norm.sf((math.log(observed_cea) - (cea_base_mu + smoker_sd * cea_total_sd)) / cea_total_sd)
            )
            p_ca_naive = float(norm.sf((math.log(observed_ca199) - unadj_ca_mu) / 0.78))
            naive_joint_prob = p_cea_naive * p_ca_naive

            # Personalized bivariate normal upper-quadrant probability P(X >= x, Y >= y | G)
            cov = np.array(
                [
                    [cea_resid_sd ** 2, rho * cea_resid_sd * ca_sd],
                    [rho * cea_resid_sd * ca_sd, ca_sd ** 2],
                ],
                dtype=float,
            )
            mean_vec = np.array([cea_mu, ca_mu], dtype=float)
            obs_vec = np.array([math.log(observed_cea), math.log(observed_ca199)], dtype=float)
            # Survival function P(X >= x, Y >= y) = P(-X <= -x, -Y <= -y)
            pers_joint_prob = float(
                multivariate_normal.cdf(-obs_vec, mean=-mean_vec, cov=cov)
            )
            if naive_joint_prob > 1e-15:
                enrichment_ratio = pers_joint_prob / naive_joint_prob

            diff = obs_vec - mean_vec
            mahalanobis = float(math.sqrt(diff @ np.linalg.inv(cov) @ diff))

        all_used = {**cea_used, **ca_used}
        if fut3 is not None:
            all_used["FUT3"] = f"{fut3.diplotype} ({','.join(fut3.called_from)})"
        if abo.called_from:
            all_used["ABO"] = f"{abo.blood_group} ({','.join(abo.called_from)})"

        all_missing = list(cea_missing) + list(ca_missing)
        if fut3 is None:
            all_missing.append("FUT3(rs812936/rs778986/rs3745635/rs3894326/rs28362459)")

        warnings = [
            "Research tool only: genotype-adjusted ranges model healthy baseline variation and NEVER rule out cancer.",
            "Any sustained upward trend over time, GI bleeding, or clinical symptoms requires full standard medical evaluation regardless of genotype.",
        ]
        if fut_group == "FUT3-null":
            warnings.append(
                "CRITICAL: FUT3-null (Lewis-negative) genotype cannot synthesize CA 19-9; a 'normal' CA 19-9 can be a false negative. Clinicians often evaluate alternative markers such as DUPAN-2."
            )
        if fut3 is not None and fut3.phase_ambiguous:
            warnings.append(
                "Unphased double heterozygosity detected in FUT3: assumed trans (compound het FUT3-null), which is the predominant configuration, though phased sequencing confirms phase."
            )
        if observed_cea is not None and observed_cea > cea_p99:
            warnings.append(
                f"Observed CEA ({observed_cea} ng/mL) remains above the personalized 99th-percentile limit ({cea_p99:.1f} ng/mL): investigate standard clinical causes and assay interference (e.g., heterophile antibodies)."
            )
        if observed_ca199 is not None and observed_ca199 > ca_p99:
            warnings.append(
                f"Observed CA 19-9 ({observed_ca199} U/mL) remains above the personalized 99th-percentile limit ({ca_p99:.1f} U/mL): investigate standard clinical causes and assay interference."
            )

        for rf in rare_findings:
            if rf.gene == "CEACAM5" and rf.tier == "truncating_lof":
                warnings.append(
                    f"RARE FINDING (CEACAM5 pLoF {rf.hgvsp or rf.variant_id}): truncating mutation in the CEA gene itself can suppress baseline CEA production (potential false-negative CEA)."
                )
            elif rf.gene == "ASGR1" and rf.tier == "truncating_lof":
                warnings.append(
                    f"RARE FINDING (ASGR1 pLoF {rf.hgvsp or rf.variant_id}): impaired hepatic asialoglycoprotein clearance receptor can constitutionally elevate serum alkaline phosphatase (ALP), B12, and circulating glycoproteins."
                )
            elif rf.gene in ("FUT2", "FUT3") and rf.tier == "damaging_missense":
                warnings.append(
                    f"RARE FINDING ({rf.gene} damaging missense {rf.hgvsp or rf.variant_id}, REVEL={rf.revel}, CADD={rf.cadd}): predicted deleterious allele outside standard SNP panels; consider phased WGS or Lewis/secretor phenotyping."
                )

        summary = self._build_plain_summary(
            fut_group, cea_range, ca_range, enrichment_ratio
        )

        return JointAssessment(
            ancestry=anc,
            smoker=smoker,
            fut2=fut2,
            fut3=fut3,
            fut_group=fut_group,
            abo=abo,
            cea=cea_range,
            ca199=ca_range,
            variants_used=all_used,
            variants_missing=tuple(all_missing),
            cea_variance_explained=round(cea_r2, 4),
            naive_independent_joint_prob=naive_joint_prob,
            personalized_joint_prob=pers_joint_prob,
            joint_enrichment_ratio=enrichment_ratio,
            mahalanobis_distance=round(mahalanobis, 2) if mahalanobis is not None else None,
            plain_english_summary=summary,
            rare_findings=tuple(rare_findings),
            clinical_warnings=tuple(warnings),
        )

    @staticmethod
    def _build_plain_summary(
        fut_group: str,
        cea: MarkerRange,
        ca199: MarkerRange,
        enrichment: float | None,
    ) -> str:
        lines = [
            f"FUT functional group: {fut_group}.",
            f"Personalized healthy 99th-percentile ceiling — CEA: {cea.personalized_p99} ng/mL (standard: {cea.standard_cutoff}), CA 19-9: {ca199.personalized_p99} U/mL (standard: {ca199.standard_cutoff}).",
        ]
        if cea.observed_value is not None and ca199.observed_value is not None:
            cea_state = (
                "within" if not cea.exceeds_personalized_p99 else "ABOVE"
            )
            ca_state = (
                "within" if not ca199.exceeds_personalized_p99 else "ABOVE"
            )
            lines.append(
                f"Your labs sit {cea_state} your personalized CEA ceiling ({cea.observed_percentile_personalized}th pct) and {ca_state} your personalized CA 19-9 ceiling ({ca199.observed_percentile_personalized}th pct)."
            )
            if enrichment is not None and enrichment > 2.0:
                lines.append(
                    f"Because shared DNA flags shift both markers together, seeing both values in a healthy person with this genotype is ~{enrichment:.1f}x more plausible than a naive independent-marker calculation suggests."
                )
        return " ".join(lines)
