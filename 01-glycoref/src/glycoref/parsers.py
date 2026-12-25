"""Offline, privacy-preserving genotype parsers for VCF (.vcf / .vcf.gz),
consumer raw DNA text files (23andMe / AncestryDNA), and manual SNP dictionaries.

v0.2 adds whole-gene rare coding/pLoF scanning across FUT2, FUT3, CEACAM5, and ASGR1
against the curated gnomAD v4.1 rare variant catalog (data/curated/rare_variants_v02.json).
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Mapping

from .catalog import VariantCatalog

DEFAULT_RARE_CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "curated" / "rare_variants_v02.json"
)


@dataclass(frozen=True)
class GenotypeCall:
    """Diploid genotype call for a single catalog variant."""

    rsid: str
    alleles: tuple[str, str]
    phased: bool = False

    def count_allele(self, allele: str) -> int:
        target = allele.upper()
        return sum(1 for a in self.alleles if a.upper() == target)


@dataclass(frozen=True)
class RareCodingFinding:
    """Rare truncating or high-confidence damaging missense variant detected in a WGS/WES VCF."""

    variant_id: str
    gene: str
    rsid: str | None
    consequence: str
    hgvsp: str | None
    tier: str       # "truncating_lof" or "damaging_missense"
    dosage: int     # 1 = het, 2 = hom
    cadd: float | None = None
    revel: float | None = None


def load_rare_catalog(path: Path | str | None = None) -> dict[str, dict]:
    target = Path(path) if path else DEFAULT_RARE_CATALOG_PATH
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload.get("variants_by_key", {})


def parse_genotype_string(rsid: str, raw_gt: str) -> GenotypeCall | None:
    """Parse common genotype notations such as 'G/A', 'G|A', 'GA', 'AA', '-/C'."""
    text = raw_gt.strip().upper()
    if not text or text in {"--", "./.", ".|.", "NN", "00", "NA", "MISSING"}:
        return None
    if "|" in text:
        parts = text.split("|")
        if len(parts) == 2 and all(parts):
            return GenotypeCall(rsid=rsid, alleles=(parts[0], parts[1]), phased=True)
    if "/" in text:
        parts = text.split("/")
        if len(parts) == 2 and all(parts):
            return GenotypeCall(rsid=rsid, alleles=(parts[0], parts[1]), phased=False)
    if len(text) == 2 and (
        text.isalpha()
        or (text[0] == "-" and text[1].isalpha())
        or (text[1] == "-" and text[0].isalpha())
    ):
        return GenotypeCall(rsid=rsid, alleles=(text[0], text[1]), phased=False)
    raise ValueError(f"Unrecognized genotype format for {rsid}: {raw_gt!r}")


def parse_manual_dict(
    entries: Mapping[str, str],
    catalog: VariantCatalog | None = None,
) -> dict[str, GenotypeCall]:
    """Parse a mapping of {rsid: 'G/A'} into validated GenotypeCall objects."""
    cat = catalog or VariantCatalog.load()
    calls: dict[str, GenotypeCall] = {}
    for rsid, gt_str in entries.items():
        if rsid not in cat.variants:
            continue
        parsed = parse_genotype_string(rsid, gt_str)
        if parsed is not None:
            calls[rsid] = parsed
    return calls


_INDEL_RSIDS = frozenset({"rs8176719", "rs1799761"})


def _normalize_rs8176719_vcf_allele(allele: str, ref_u: str, alts: list[str]) -> str:
    """Normalize any VCF representation of ABO rs8176719 (261delG) to 'C' (non-O) or '-' (O)."""
    a = allele.upper()
    if a in {"-", "D"}:
        return "-"
    if a in {"I", "C"}:
        return "C"
    concrete = [x for x in (ref_u, *alts) if x and x not in {".", "*", "<NON_REF>"}]
    lengths = [len(x) for x in concrete]
    if lengths and min(lengths) < max(lengths):
        return "C" if len(a) > min(lengths) else "-"
    return "C" if len(a) >= 2 else "-"


def parse_consumer_raw_txt(
    path: Path | str,
    catalog: VariantCatalog | None = None,
) -> dict[str, GenotypeCall]:
    """Parse 23andMe (4-col) or AncestryDNA (5-col) files locally."""
    cat = catalog or VariantCatalog.load()
    target_rsids = set(cat.variants.keys())
    calls: dict[str, GenotypeCall] = {}

    file_path = Path(path)
    opener = gzip.open if file_path.suffix.lower() == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            rsid = parts[0]
            if rsid not in target_rsids:
                continue
            if len(parts) == 4:
                parsed = parse_genotype_string(rsid, parts[3])
            else:
                a1, a2 = parts[3].upper(), parts[4].upper()
                if a1 == "0" or a2 == "0" or (a1 == "-" and a2 == "-"):
                    parsed = None
                elif rsid not in _INDEL_RSIDS and ("-" in (a1, a2)):
                    parsed = None
                else:
                    parsed = GenotypeCall(rsid=rsid, alleles=(a1, a2), phased=False)
            if parsed is not None:
                calls[rsid] = parsed
    return calls


def parse_vcf_with_rare(
    path: Path | str,
    catalog: VariantCatalog | None = None,
    rare_catalog_path: Path | str | None = None,
    sample_index: int = 0,
) -> tuple[dict[str, GenotypeCall], list[RareCodingFinding]]:
    """Parse a GRCh38 VCF / VCF.gz for BOTH catalog markers AND rare gnomAD v4.1 coding variants."""
    if sample_index < 0:
        raise ValueError(f"sample_index must be >= 0, got {sample_index}")

    cat = catalog or VariantCatalog.load()
    rare_index = load_rare_catalog(rare_catalog_path)
    target_rsids = set(cat.variants.keys())
    calls: dict[str, GenotypeCall] = {}
    rare_findings: list[RareCodingFinding] = []

    file_path = Path(path)
    opener = gzip.open if file_path.suffix.lower() == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 10:
                continue
            if 9 + sample_index >= len(fields):
                raise ValueError(
                    f"sample_index {sample_index} out of range for VCF with {len(fields) - 9} sample(s)"
                )
            chrom_raw, pos_str, vid, ref, alt_str = fields[0], fields[1], fields[2], fields[3], fields[4]
            chrom = chrom_raw.removeprefix("chr").removeprefix("CHR")
            ref_u = ref.upper()
            alts = [a.upper() for a in alt_str.split(",")]

            fmt_keys = fields[8].split(":")
            if "GT" not in fmt_keys:
                continue
            gt_idx = fmt_keys.index("GT")
            sample_col = fields[9 + sample_index].split(":")
            if gt_idx >= len(sample_col):
                continue
            gt_token = sample_col[gt_idx]
            if "." in gt_token:
                continue
            phased = "|" in gt_token
            idx_parts = gt_token.split("|" if phased else "/")
            if len(idx_parts) != 2:
                continue
            allele_pool = [ref_u] + alts
            try:
                i1, i2 = int(idx_parts[0]), int(idx_parts[1])
                a1, a2 = allele_pool[i1], allele_pool[i2]
            except (ValueError, IndexError):
                continue

            # 1. Check common/named catalog match
            spec = None
            for token in vid.split(";"):
                if token in target_rsids:
                    spec = cat.variants[token]
                    break
            if spec is None:
                try:
                    spec = cat.by_pos_grch38.get((chrom, int(pos_str)))
                except ValueError:
                    spec = None
            if spec is not None:
                c1, c2 = a1, a2
                if spec.rsid == "rs8176719":
                    c1 = _normalize_rs8176719_vcf_allele(c1, ref_u, alts)
                    c2 = _normalize_rs8176719_vcf_allele(c2, ref_u, alts)
                calls[spec.rsid] = GenotypeCall(rsid=spec.rsid, alleles=(c1, c2), phased=phased)

            # 2. Check curated rare gnomAD v4.1 coding/pLoF match (chrom:pos:ref:alt)
            if rare_index:
                for alt_idx, alt_allele in enumerate(alts, start=1):
                    dosage = (1 if i1 == alt_idx else 0) + (1 if i2 == alt_idx else 0)
                    if dosage <= 0:
                        continue
                    key = f"{chrom}:{pos_str}:{ref_u}:{alt_allele}"
                    meta = rare_index.get(key)
                    if meta is not None:
                        rare_findings.append(
                            RareCodingFinding(
                                variant_id=meta["variant_id"],
                                gene=meta["gene"],
                                rsid=meta.get("rsid"),
                                consequence=meta["consequence"],
                                hgvsp=meta.get("hgvsp"),
                                tier=meta["tier"],
                                dosage=dosage,
                                cadd=meta.get("cadd"),
                                revel=meta.get("revel"),
                            )
                        )
    return calls, rare_findings


def parse_vcf(
    path: Path | str,
    catalog: VariantCatalog | None = None,
    sample_index: int = 0,
) -> dict[str, GenotypeCall]:
    """Backwards-compatible wrapper returning catalog calls from a GRCh38 VCF."""
    calls, _ = parse_vcf_with_rare(path, catalog=catalog, sample_index=sample_index)
    return calls
