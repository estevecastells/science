"""Load and validate the curated GlycoRef variant and clinical calibration catalog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml

DEFAULT_CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "curated" / "variants_catalog.yaml"
)

VALID_ANCESTRIES = ("EUR", "EAS", "AFR", "AMR", "SAS")


@dataclass(frozen=True)
class VariantSpec:
    rsid: str
    gene: str
    pathway: str
    chrom: str
    pos_grch38: int
    ref: str
    alt: str
    effect_allele: str
    consequence: str
    role: str
    cea_beta_sd: float
    ca199_beta_sd: float
    include_in_cea_prs: bool
    include_in_ca199_modifier: bool
    eaf: dict[str, float]
    sources: tuple[str, ...]
    notes: str = ""


class VariantCatalog:
    """In-memory audited variant catalog with fast lookup by rsID or GRCh38 position."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        self.metadata: dict[str, Any] = raw["metadata"]
        self.standard_cutoffs: dict[str, float] = raw["standard_cutoffs"]
        self.clinical_calibration: dict[str, Any] = raw["clinical_calibration"]
        self.haplotype_frequencies: dict[str, dict[str, dict[str, float]]] = raw[
            "haplotype_frequencies"
        ]

        self.variants: dict[str, VariantSpec] = {}
        self.by_pos_grch38: dict[tuple[str, int], VariantSpec] = {}
        for item in raw["variants"]:
            spec = VariantSpec(
                rsid=item["rsid"],
                gene=item["gene"],
                pathway=item["pathway"],
                chrom=str(item["chr"]),
                pos_grch38=int(item["pos_grch38"]),
                ref=str(item["ref"]).upper(),
                alt=str(item["alt"]).upper(),
                effect_allele=str(item["effect_allele"]).upper(),
                consequence=item["consequence"],
                role=item["role"],
                cea_beta_sd=float(item["cea_beta_sd"]),
                ca199_beta_sd=float(item["ca199_beta_sd"]),
                include_in_cea_prs=bool(item["include_in_cea_prs"]),
                include_in_ca199_modifier=bool(item["include_in_ca199_modifier"]),
                eaf={k: float(v) for k, v in item["eaf"].items()},
                sources=tuple(item.get("sources", [])),
                notes=str(item.get("notes", "")),
            )
            self.variants[spec.rsid] = spec
            self.by_pos_grch38[(spec.chrom, spec.pos_grch38)] = spec

    @classmethod
    def load(cls, path: Path | str | None = None) -> "VariantCatalog":
        target = Path(path) if path else DEFAULT_CATALOG_PATH
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        return cls(data)

    @property
    def cea_prs_variants(self) -> list[VariantSpec]:
        return [v for v in self.variants.values() if v.include_in_cea_prs]

    @property
    def ca199_modifier_variants(self) -> list[VariantSpec]:
        return [v for v in self.variants.values() if v.include_in_ca199_modifier]
