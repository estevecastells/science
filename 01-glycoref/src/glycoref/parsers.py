"""Offline, privacy-preserving genotype parsers for VCF (.vcf / .vcf.gz),
consumer raw DNA text files (23andMe / AncestryDNA), and manual SNP dictionaries.

All processing happens strictly in local memory. No DNA data is ever transmitted.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import Mapping

from .catalog import VariantCatalog


@dataclass(frozen=True)
class GenotypeCall:
    """Diploid genotype call for a single catalog variant."""

    rsid: str
    alleles: tuple[str, str]
    phased: bool = False

    def count_allele(self, allele: str) -> int:
        target = allele.upper()
        return sum(1 for a in self.alleles if a.upper() == target)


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
    if len(text) == 2 and text.isalpha():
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


def parse_consumer_raw_txt(
    path: Path | str,
    catalog: VariantCatalog | None = None,
) -> dict[str, GenotypeCall]:
    """Parse 23andMe (4-col: rsid, chr, pos, genotype) or AncestryDNA (5-col: rsid, chr, pos, a1, a2) files."""
    cat = catalog or VariantCatalog.load()
    target_rsids = set(cat.variants.keys())
    calls: dict[str, GenotypeCall] = {}

    file_path = Path(path)
    opener = gzip.open if file_path.suffix == ".gz" else open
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
                # AncestryDNA format: rsid, chrom, pos, allele1, allele2
                a1, a2 = parts[3].upper(), parts[4].upper()
                if a1 in {"0", "-"} or a2 in {"0", "-"}:
                    parsed = None
                else:
                    parsed = GenotypeCall(rsid=rsid, alleles=(a1, a2), phased=False)
            if parsed is not None:
                calls[rsid] = parsed
    return calls


def parse_vcf(
    path: Path | str,
    catalog: VariantCatalog | None = None,
    sample_index: int = 0,
) -> dict[str, GenotypeCall]:
    """Parse a standard VCF / VCF.gz (GRCh38) matching by rsID or (chrom, pos_grch38).

    Supports phased (0|1) and unphased (0/1) genotypes, multi-allelic ALT lists, and indels.
    Note: VCF files that omit homozygous-reference sites (e.g. variant-only WGS VCFs)
    will only return sites present in the file; callers can optionally treat missing
    WGS sites as reference when using a gVCF/coverage-verified genome.
    """
    cat = catalog or VariantCatalog.load()
    target_rsids = set(cat.variants.keys())
    calls: dict[str, GenotypeCall] = {}

    file_path = Path(path)
    opener = gzip.open if file_path.suffix == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 10:
                continue
            chrom_raw, pos_str, vid, ref, alt_str = fields[0], fields[1], fields[2], fields[3], fields[4]
            chrom = chrom_raw.removeprefix("chr").removeprefix("CHR")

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
            if spec is None:
                continue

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
            sep = "|" if phased else "/"
            idx_parts = gt_token.split(sep)
            if len(idx_parts) != 2:
                continue

            allele_pool = [ref.upper()] + [a.upper() for a in alt_str.split(",")]
            try:
                a1 = allele_pool[int(idx_parts[0])]
                a2 = allele_pool[int(idx_parts[1])]
            except (ValueError, IndexError):
                continue

            # Normalize ABO 261delG (rs8176719) indel representation to '-' (O del) vs 'C' (non-O)
            if spec.rsid == "rs8176719":
                a1 = "C" if len(a1) > len(ref) or a1 == "C" else "-"
                a2 = "C" if len(a2) > len(ref) or a2 == "C" else "-"

            calls[spec.rsid] = GenotypeCall(rsid=spec.rsid, alleles=(a1, a2), phased=phased)
    return calls
