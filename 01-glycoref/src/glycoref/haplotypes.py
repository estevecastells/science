"""Multi-ancestry functional diplotype callers for FUT2, FUT3, Dbouk FUT groups, and ABO.

v0.2 upgrades:
1. FUT2 now evaluates ALL major world non-secretor null/hypomorphic alleles:
   - EUR/AFR/AMR/SAS: rs601338 (p.Trp154Ter, se428) [or proxy rs492602]
   - EAS:             rs1047781 (p.Ile140Phe, se385)
   - SAS:             rs200157007 (p.Pro112Leu, se302; 13.66% in South Asians!)
   - AFR truncating:  rs1799761 (p.Pro271fs; 1.55%), rs144566043 (p.Arg231Ter; 0.65%)
   - EAS truncating:  rs1800030 (p.Trp294Ter; 0.62%), rs1800028 (p.Arg202Ter; 0.47%)
   - WGS rare:        any additional gnomAD v4.1 truncating/damaging FUT2 variant
2. FUT3 preserves full cis-linkage safety across le_202_314, le_59_508, le_59_1067,
   adds cis-aware African fallback rs28362463 (c.484G>A), and incorporates rare WGS
   FUT3 truncating/damaging variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .parsers import GenotypeCall, RareCodingFinding


@dataclass(frozen=True)
class FUT2Result:
    functional_copies: int          # 2 = Se/Se, 1 = Se/se, 0 = se/se (non-secretor)
    non_secretor_alleles: int       # 0, 1, or 2
    status: str                     # "Secretor (Se/Se)", "Secretor (Se/se)", "Non-secretor (se/se)"
    called_from: tuple[str, ...]
    assumed_ref_for_missing: bool = False


@dataclass(frozen=True)
class FUT3Result:
    functional_copies: int          # 2 = Le/Le, 1 = Le/le, 0 = le/le (FUT3-null / Lewis-negative)
    null_copies: int                # 0, 1, or 2
    diplotype: str                  # e.g. "Le/Le", "Le/le", "le/le (FUT3-null)"
    haplotypes_detected: tuple[str, ...]
    phase_ambiguous: bool
    called_from: tuple[str, ...]


@dataclass(frozen=True)
class ABOResult:
    blood_group: str                # "O", "A", "B", "AB", or "Unknown"
    a1_tag_copies: int | None
    b_tag_copies: int | None
    called_from: tuple[str, ...]


def _is_fut2_null_allele(rsid: str, allele: str, alt: str) -> bool:
    """Return True if a single allele represents a FUT2 null call (incl. consumer I/D for rs1799761)."""
    a = allele.upper()
    if rsid == "rs1799761":
        # GRCh38 REF=AC (insertion 'I'), ALT=A (1-bp deletion 'D' / '-')
        return a in {"A", "D", "-"}
    return a == alt.upper()


def _is_abo_non_o_allele(allele: str) -> bool:
    """Return True if an rs8176719 allele is the intact non-O insertion (C / I / TC)."""
    a = allele.upper()
    return a in {"C", "I"} or (len(a) > 1 and a != "--")


def call_fut2(
    calls: Mapping[str, GenotypeCall],
    *,
    rare_findings: Sequence[RareCodingFinding] = (),
    assume_ref_if_missing: bool = False,
) -> FUT2Result | None:
    """Call global multi-ancestry FUT2 secretor status including SAS se302, cis-phasing & rare truncating alleles."""
    fut2_loci: list[tuple[str, str, str]] = []

    if "rs601338" in calls:
        fut2_loci.append(("rs601338", "A", "rs601338"))
    elif "rs492602" in calls:
        fut2_loci.append(("rs492602", "G", "rs492602(proxy)"))

    # Ancestral non-secretor & truncating alleles
    ancestry_nulls = [
        ("rs1047781", "T"),      # EAS se385
        ("rs200157007", "T"),    # SAS se302 (13.66% SAS!)
        ("rs1799761", "A"),      # AFR frameshift p.Pro271fs (1.55% AFR)
        ("rs144566043", "T"),    # AFR stop-gain p.Arg231Ter (0.65% AFR)
        ("rs1800030", "A"),      # EAS stop-gain p.Trp294Ter (0.62% EAS)
        ("rs1800028", "T"),      # EAS stop-gain p.Arg202Ter (0.47% EAS)
    ]
    for rsid, alt in ancestry_nulls:
        if rsid in calls:
            fut2_loci.append((rsid, alt, rsid))

    rare_fut2 = [rf for rf in rare_findings if rf.gene == "FUT2" and rf.tier == "truncating_lof"]
    used = [label for _, _, label in fut2_loci] + [f"rare:{rf.hgvsp or rf.variant_id}" for rf in rare_fut2]

    if not used:
        if not assume_ref_if_missing:
            return None
        return FUT2Result(
            functional_copies=2,
            non_secretor_alleles=0,
            status="Secretor (Se/Se)",
            called_from=("assumed_ref",),
            assumed_ref_for_missing=True,
        )

    all_phased = bool(fut2_loci) and all(calls[rsid].phased for rsid, _, _ in fut2_loci) and not rare_fut2
    if all_phased:
        chr_null = [
            any(
                _is_fut2_null_allele(rsid, calls[rsid].alleles[idx], alt)
                for rsid, alt, _ in fut2_loci
            )
            for idx in (0, 1)
        ]
        total_null = sum(chr_null)
    else:
        null_total = sum(
            sum(1 for a in calls[rsid].alleles if _is_fut2_null_allele(rsid, a, alt))
            for rsid, alt, _ in fut2_loci
        )
        null_total += sum(rf.dosage for rf in rare_fut2)
        total_null = min(2, null_total)

    func = 2 - total_null
    status_map = {
        2: "Secretor (Se/Se)",
        1: "Secretor (Se/se)",
        0: "Non-secretor (se/se)",
    }
    return FUT2Result(
        functional_copies=func,
        non_secretor_alleles=total_null,
        status=status_map[func],
        called_from=tuple(used),
        assumed_ref_for_missing=False,
    )


def call_fut3(
    calls: Mapping[str, GenotypeCall],
    *,
    rare_findings: Sequence[RareCodingFinding] = (),
    assume_ref_if_missing: bool = False,
) -> FUT3Result | None:
    """Haplotype-aware FUT3 Lewis enzyme activity caller with cis-LD & rare-LoF support."""
    fut3_snps = ("rs812936", "rs778986", "rs3745635", "rs3894326", "rs28362459", "rs28362463")
    present = [s for s in fut3_snps if s in calls]
    rare_fut3 = [rf for rf in rare_findings if rf.gene == "FUT3" and rf.tier == "truncating_lof"]

    if not present and not rare_fut3:
        if not assume_ref_if_missing:
            return None
        return FUT3Result(
            functional_copies=2,
            null_copies=0,
            diplotype="Le/Le",
            haplotypes_detected=(),
            phase_ambiguous=False,
            called_from=("assumed_ref",),
        )

    all_phased = bool(present) and all(calls[s].phased for s in present) and not rare_fut3
    if all_phased:
        chr_null = [False, False]
        haps: list[str] = []
        for idx in (0, 1):
            is_le2 = (
                ("rs812936" in calls and calls["rs812936"].alleles[idx] == "G")
                or ("rs778986" in calls and calls["rs778986"].alleles[idx] == "A")
            )
            is_le1 = "rs3745635" in calls and calls["rs3745635"].alleles[idx] == "T"
            is_le3 = "rs3894326" in calls and calls["rs3894326"].alleles[idx] == "T"
            is_afr484 = (
                "rs3745635" not in calls
                and "rs28362463" in calls
                and calls["rs28362463"].alleles[idx] == "T"
            )
            is_59_only = (
                "rs3745635" not in calls
                and "rs3894326" not in calls
                and "rs28362463" not in calls
                and "rs28362459" in calls
                and calls["rs28362459"].alleles[idx] == "C"
            )
            if is_le2:
                chr_null[idx] = True
                haps.append("le_202_314")
            elif is_le1:
                chr_null[idx] = True
                haps.append("le_59_508")
            elif is_le3:
                chr_null[idx] = True
                haps.append("le_59_1067")
            elif is_afr484:
                chr_null[idx] = True
                haps.append("le_484_afr")
            elif is_59_only:
                chr_null[idx] = True
                haps.append("le_59_tag")
            else:
                haps.append("Le")
        null_copies = sum(chr_null)
        func = 2 - null_copies
        dip_map = {2: "Le/Le", 1: "Le/le", 0: "le/le (FUT3-null)"}
        return FUT3Result(
            functional_copies=func,
            null_copies=null_copies,
            diplotype=dip_map[func],
            haplotypes_detected=tuple(haps),
            phase_ambiguous=False,
            called_from=tuple(present),
        )

    # Unphased cis-aware haplotype resolution
    le2_copies = 0
    if "rs812936" in calls:
        le2_copies = max(le2_copies, calls["rs812936"].count_allele("G"))
    if "rs778986" in calls:
        le2_copies = max(le2_copies, calls["rs778986"].count_allele("A"))

    has_downstream_59 = ("rs3745635" in calls) or ("rs3894326" in calls)
    le1_copies = calls["rs3745635"].count_allele("T") if "rs3745635" in calls else 0
    le3_copies = calls["rs3894326"].count_allele("T") if "rs3894326" in calls else 0

    if has_downstream_59:
        # Cis-safe: never double-count rs28362463 (484A) when rs3745635 (508A) is already typed
        le59_lineage_copies = le1_copies + le3_copies
    elif "rs28362463" in calls:
        le59_lineage_copies = calls["rs28362463"].count_allele("T")
    elif "rs28362459" in calls:
        le59_lineage_copies = calls["rs28362459"].count_allele("C")
    else:
        le59_lineage_copies = 0

    rare_copies = sum(rf.dosage for rf in rare_fut3)
    het_lineages = sum(1 for c in (le2_copies, le1_copies, le3_copies, rare_copies) if c == 1)
    phase_ambiguous = het_lineages >= 2

    detected: list[str] = []
    detected.extend(["le_202_314"] * le2_copies)
    if has_downstream_59:
        detected.extend(["le_59_508"] * le1_copies)
        detected.extend(["le_59_1067"] * le3_copies)
    elif le59_lineage_copies:
        detected.extend(["le_59_or_484_tag"] * le59_lineage_copies)
    for rf in rare_fut3:
        detected.extend([f"rare:{rf.hgvsp or rf.variant_id}"] * rf.dosage)

    called_list = list(present) + [f"rare:{rf.hgvsp or rf.variant_id}" for rf in rare_fut3]
    null_copies = min(2, le2_copies + le59_lineage_copies + rare_copies)
    func = 2 - null_copies
    dip_map = {2: "Le/Le", 1: "Le/le", 0: "le/le (FUT3-null)"}
    return FUT3Result(
        functional_copies=func,
        null_copies=null_copies,
        diplotype=dip_map[func],
        haplotypes_detected=tuple(detected),
        phase_ambiguous=phase_ambiguous,
        called_from=tuple(called_list),
    )


def call_dbouk_fut_group(fut2: FUT2Result | None, fut3: FUT3Result | None) -> str:
    """Assign exact Dbouk, Abe, Goggins et al. (Clin Cancer Res 2023) 4-group FUT class."""
    if fut3 is None:
        return "Unknown"
    if fut3.functional_copies == 0:
        return "FUT3-null"
    if fut2 is None:
        return "Unknown"
    if fut2.functional_copies == 0:
        return "FUT-high"
    if fut3.functional_copies == 2:
        return "FUT-intermediate"
    return "FUT-low"


def call_abo(calls: Mapping[str, GenotypeCall]) -> ABOResult:
    """Infer ABO blood group and GWAS CEA-relevant A1/B tag counts."""
    used: list[str] = []
    a1_tag = calls["rs2519093"].count_allele("T") if "rs2519093" in calls else None
    if a1_tag is not None:
        used.append("rs2519093")
    b_tag = calls["rs10901252"].count_allele("C") if "rs10901252" in calls else None
    if b_tag is not None:
        used.append("rs10901252")

    blood_group = "Unknown"
    if "rs8176719" in calls and "rs8176746" in calls:
        used.extend(["rs8176719", "rs8176746"])
        c719 = calls["rs8176719"]
        c746 = calls["rs8176746"]
        if c719.phased and c746.phased:
            hap_types: set[str] = set()
            for idx in (0, 1):
                if not _is_abo_non_o_allele(c719.alleles[idx]):
                    hap_types.add("O")
                elif c746.alleles[idx].upper() == "T":
                    hap_types.add("B")
                else:
                    hap_types.add("A")
            if "A" in hap_types and "B" in hap_types:
                blood_group = "AB"
            elif "A" in hap_types:
                blood_group = "A"
            elif "B" in hap_types:
                blood_group = "B"
            else:
                blood_group = "O"
        else:
            non_o = sum(1 for a in c719.alleles if _is_abo_non_o_allele(a))
            b_copies = c746.count_allele("T")
            if non_o == 0:
                blood_group = "O"
            elif b_copies == 0:
                blood_group = "A"
            elif b_copies >= non_o:
                blood_group = "B"
            else:
                blood_group = "AB"
    elif a1_tag is not None or b_tag is not None:
        has_a1 = (a1_tag or 0) > 0
        has_b = (b_tag or 0) > 0
        if has_a1 and has_b:
            blood_group = "AB (inferred)"
        elif has_a1:
            blood_group = "A1 (inferred)"
        elif has_b:
            blood_group = "B (inferred)"
        else:
            blood_group = "O or A2 (inferred)"

    return ABOResult(
        blood_group=blood_group,
        a1_tag_copies=a1_tag,
        b_tag_copies=b_tag,
        called_from=tuple(dict.fromkeys(used)),
    )
