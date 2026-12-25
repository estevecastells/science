"""GlycoRef v0.3 Multi-Biomarker Expansion: AFP, CA 125, CA 15-3, ALP + AMY1 Amylase CNV.

Extends GlycoRef beyond (CEA, CA 19-9) using live-audited deCODE (Olafsson et al. 2020;
GCST009647-GCST009652) tumor biomarker GWAS effect sizes plus a constitutional AMY1
copy-number baseline model for total serum amylase.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping
from scipy.stats import norm
import yaml

from .model import Z_95, Z_99, _validate_observed_positive
from .parsers import GenotypeCall

DEFAULT_PANEL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "curated" / "multimarker_panel_v03.yaml"
)


@dataclass(frozen=True)
class PanelMarkerResult:
    marker: str
    full_name: str
    unit: str
    standard_cutoff: float
    personalized_median: float
    personalized_p95: float
    personalized_p99: float
    genetic_shift_sd: float
    variance_explained: float
    variants_used: tuple[str, ...]
    observed_value: float | None = None
    observed_percentile: float | None = None


@dataclass(frozen=True)
class AmylaseCNVResult:
    amy1_diploid_cn: int
    expected_total_median_u_l: float
    expected_salivary_component_u_l: float
    expected_pancreatic_component_u_l: float
    personalized_p95_u_l: float
    personalized_p99_u_l: float
    standard_cutoff_u_l: float
    observed_amylase_u_l: float | None
    observed_percentile: float | None
    note: str


class MultiMarkerPanel:
    """Genotype-adjusted reference estimator for AFP, CA 125, CA 15-3, ALP, and AMY1 amylase."""

    def __init__(self, path: Path | str | None = None) -> None:
        target = Path(path) if path else DEFAULT_PANEL_PATH
        self.raw = yaml.safe_load(target.read_text(encoding="utf-8"))
        self.biomarkers = self.raw["biomarkers"]
        self.amy1_cfg = self.raw["amy1_amylase"]

    def score_marker(
        self,
        marker: str,
        calls: Mapping[str, GenotypeCall],
        *,
        observed_value: float | None = None,
    ) -> PanelMarkerResult:
        key = marker.upper().replace("-", "_").replace(" ", "")
        if key not in self.biomarkers:
            raise ValueError(f"Unknown marker {marker!r}; choose from {list(self.biomarkers)}")
        observed_value = _validate_observed_positive("observed_value", observed_value)
        cfg = self.biomarkers[key]
        shift = 0.0
        r2 = 0.0
        used: list[str] = []
        for v in cfg["variants"]:
            rs = v["rsid"]
            p = float(v["eaf_eur"])
            beta = float(v["beta_sd"])
            if rs in calls:
                dosage = calls[rs].count_allele(v["effect_allele"])
                shift += (dosage - 2.0 * p) * beta
                r2 += 2.0 * p * (1.0 - p) * (beta ** 2)
                used.append(f"{v['gene']}:{rs}(d={dosage})")

        r2 = min(r2, 0.55)
        sd_tot = float(cfg["total_sd_log"])
        sd_res = sd_tot * math.sqrt(max(0.45, 1.0 - r2))
        mu = math.log(float(cfg["population_median"])) + shift * sd_tot

        med = math.exp(mu)
        p95 = math.exp(mu + Z_95 * sd_res)
        p99 = math.exp(mu + Z_99 * sd_res)

        obs_pct = None
        if observed_value is not None and observed_value > 0:
            z = (math.log(observed_value) - mu) / sd_res
            obs_pct = round(float(norm.cdf(z) * 100.0), 2)

        return PanelMarkerResult(
            marker=key,
            full_name=cfg["full_name"],
            unit=cfg["unit"],
            standard_cutoff=float(cfg["standard_cutoff"]),
            personalized_median=round(med, 2),
            personalized_p95=round(p95, 2),
            personalized_p99=round(p99, 2),
            genetic_shift_sd=round(shift, 3),
            variance_explained=round(r2, 4),
            variants_used=tuple(used),
            observed_value=observed_value,
            observed_percentile=obs_pct,
        )

    def score_amy1_amylase(
        self,
        amy1_diploid_cn: int,
        *,
        observed_amylase_u_l: float | None = None,
    ) -> AmylaseCNVResult:
        """Estimate constitutional healthy serum amylase range from diploid AMY1 copy number (2..20)."""
        if amy1_diploid_cn < 2 or amy1_diploid_cn > 24:
            raise ValueError("Diploid AMY1 copy number must be between 2 and 24")
        observed_amylase_u_l = _validate_observed_positive(
            "observed_amylase_u_l", observed_amylase_u_l
        )
        cfg = self.amy1_cfg
        panc = float(cfg["pancreatic_baseline_u_l"])
        saliv = float(cfg["salivary_per_amy1_copy_u_l"]) * amy1_diploid_cn
        expected = panc + saliv
        sd = float(cfg["within_cn_sd_u_l"]) * (1.0 + 0.03 * max(0, amy1_diploid_cn - 6))
        p95 = expected + Z_95 * sd
        p99 = expected + Z_99 * sd

        obs_pct = None
        if observed_amylase_u_l is not None and observed_amylase_u_l > 0:
            obs_pct = round(float(norm.cdf((observed_amylase_u_l - expected) / sd) * 100.0), 2)

        note = (
            f"Diploid AMY1 CN={amy1_diploid_cn} (human normal range 2-18+, median 6) shifts expected "
            f"salivary amylase to ~{saliv:.0f} U/L (+ ~{panc:.0f} U/L pancreatic). Always confirm "
            "normal pancreatic lipase and consider macroamylasemia (PEG precipitation / urine amylase) "
            "before attributing elevated total serum amylase to AMY1 copy number."
        )
        return AmylaseCNVResult(
            amy1_diploid_cn=amy1_diploid_cn,
            expected_total_median_u_l=round(expected, 1),
            expected_salivary_component_u_l=round(saliv, 1),
            expected_pancreatic_component_u_l=round(panc, 1),
            personalized_p95_u_l=round(p95, 1),
            personalized_p99_u_l=round(p99, 1),
            standard_cutoff_u_l=float(cfg["standard_cutoff"]),
            observed_amylase_u_l=observed_amylase_u_l,
            observed_percentile=obs_pct,
            note=note,
        )
