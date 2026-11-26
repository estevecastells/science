"""Multi-ancestry functional diplotype callers for FUT2, FUT3, Dbouk FUT groups, and ABO.

Key scientific safeguards implemented here:
1. FUT2 evaluates BOTH EUR/AFR stop-gain rs601338 (G>A) AND EAS missense rs1047781 (A>T),
   with fallback to proxy rs492602 if direct typing is missing.
2. FUT3 accounts explicitly for cis-linkage disequilibrium across the three major
   inactivating haplotypes:
     - le_202_314: rs812936-G + rs778986-A (travel on the SAME chromosome!)
     - le_59_508:  rs28362459-C + rs3745635-T (travel on the SAME chromosome!)
     - le_59_1067: rs28362459-C + rs3894326-T (travel on the SAME chromosome!)
   This prevents naive SNP-counting scripts from falsely calling a single-haplotype
   heterozygote (Le/le) as FUT3-null (le/le).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .parsers import GenotypeCall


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


def call_fut2(
    calls: Mapping[str, GenotypeCall],
    assume_ref_if_missing: bool = False,
) -> FUT2Result | None:
    """Call multi-ancestry FUT2 secretor status from rs601338, rs1047781, and proxy rs492602."""
    used: list[str] = []
    null_428 = 0
    null_385 = 0

    if "rs601338" in calls:
        null_428 = calls["rs601338"].count_allele("A")
        used.append("rs601338")
    elif "rs492602" in calls:
        # rs492602-G is in r^2 ~ 1.0 LD with rs601338-A in EUR/AFR/AMR/SAS
        null_428 = calls["rs492602"].count_allele("G")
        used.append("rs492602(proxy)")

    if "rs1047781" in calls:
        null_385 = calls["rs1047781"].count_allele("T")
        used.append("rs1047781")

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

    # rs601338-A and rs1047781-T are mutually exclusive ancestral alleles (trans if both het)
    total_null = min(2, null_428 + null_385)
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
    assume_ref_if_missing: bool = False,
) -> FUT3Result | None:
    """Haplotype-aware FUT3 Lewis enzyme activity caller.

    Correctly handles cis-linkage:
    - le_202_314: rs812936-G (primary) / rs778986-A (cis companion)
    - le_59_508:  rs3745635-T (cis on rs28362459-C)
    - le_59_1067: rs3894326-T (cis on rs28362459-C)
    - Fallback:   if rs3745635 and rs3894326 are both missing, rs28362459-C acts as
                  a high-sensitivity tag for (le_59_508 + le_59_1067).
    """
    fut3_snps = ("rs812936", "rs778986", "rs3745635", "rs3894326", "rs28362459")
    present = [s for s in fut3_snps if s in calls]
    if not present:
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

    # Check if all present FUT3 SNPs are phased so we can resolve chromosomes directly
    all_phased = all(calls[s].phased for s in present)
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
            is_59_only = (
                "rs3745635" not in calls
                and "rs3894326" not in calls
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

    # Unphased haplotype resolution using known mutually exclusive FUT3 null lineages:
    # 1. le_202_314 count: take max(rs812936-G, rs778986-A) — NEVER sum them (they are cis!)
    le2_copies = 0
    if "rs812936" in calls:
        le2_copies = max(le2_copies, calls["rs812936"].count_allele("G"))
    if "rs778986" in calls:
        le2_copies = max(le2_copies, calls["rs778986"].count_allele("A"))

    # 2. le_59_508 and le_59_1067 counts (distinct downstream mutations on the 59G backbone)
    has_downstream_59 = ("rs3745635" in calls) or ("rs3894326" in calls)
    le1_copies = calls["rs3745635"].count_allele("T") if "rs3745635" in calls else 0
    le3_copies = calls["rs3894326"].count_allele("T") if "rs3894326" in calls else 0

    if has_downstream_59:
        le59_lineage_copies = le1_copies + le3_copies
    elif "rs28362459" in calls:
        # High-sensitivity tag when 508A and 1067A were not directly genotyped
        le59_lineage_copies = calls["rs28362459"].count_allele("C")
    else:
        le59_lineage_copies = 0

    # Because le_202_314, le_59_508, and le_59_1067 arose independently on distinct haplotypes,
    # carrying 1 of each (double heterozygote) is almost always in trans -> compound het FUT3-null.
    # Flag phase_ambiguous=True whenever two distinct lineages are both heterozygous.
    het_lineages = sum(1 for c in (le2_copies, le1_copies, le3_copies) if c == 1)
    phase_ambiguous = het_lineages >= 2

    detected: list[str] = []
    detected.extend(["le_202_314"] * le2_copies)
    if has_downstream_59:
        detected.extend(["le_59_508"] * le1_copies)
        detected.extend(["le_59_1067"] * le3_copies)
    elif le59_lineage_copies:
        detected.extend(["le_59_tag"] * le59_lineage_copies)

    null_copies = min(2, le2_copies + le59_lineage_copies)
    func = 2 - null_copies
    dip_map = {2: "Le/Le", 1: "Le/le", 0: "le/le (FUT3-null)"}
    return FUT3Result(
        functional_copies=func,
        null_copies=null_copies,
        diplotype=dip_map[func],
        haplotypes_detected=tuple(detected),
        phase_ambiguous=phase_ambiguous,
        called_from=tuple(present),
    )


def call_dbouk_fut_group(fut2: FUT2Result | None, fut3: FUT3Result | None) -> str:
    """Assign exact Dbouk, Abe, Goggins et al. (Clin Cancer Res 2023) 4-group FUT class.

    Rules:
    - FUT3-null:        0 functional FUT3 copies (regardless of FUT2)
    - FUT-high:         >= 1 functional FUT3 copy AND 0 functional FUT2 copies (se/se)
    - FUT-intermediate: 2 functional FUT3 copies AND >= 1 functional FUT2 copy (Se/-)
    - FUT-low:          1 functional FUT3 copy AND >= 1 functional FUT2 copy (Se/-)
    """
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
        non_o = calls["rs8176719"].count_allele("C")
        b_copies = calls["rs8176746"].count_allele("T")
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
