"""Automated scientific verification & replication tests for GlycoRef."""

from __future__ import annotations

from pathlib import Path
import pytest

from glycoref import (
    GlycoRefModel,
    MultiMarkerPanel,
    VariantCatalog,
    call_abo,
    call_dbouk_fut_group,
    call_fut2,
    call_fut3,
    parse_consumer_raw_txt,
    parse_manual_dict,
    parse_vcf,
    parse_vcf_with_rare,
    simulate_ancestry,
)
from glycoref.cli import main as cli_main
from glycoref.parsers import parse_genotype_string


def test_catalog_loads_and_matches_known_variants() -> None:
    cat = VariantCatalog.load()
    assert "rs601338" in cat.variants
    assert "rs1047781" in cat.variants
    assert "rs9621" in cat.variants
    assert cat.variants["rs601338"].pos_grch38 == 48703417
    assert cat.variants["rs601338"].effect_allele == "A"
    assert cat.variants["rs1047781"].effect_allele == "T"
    # Verify Dbouk et al. (2023) exact 4-group clinical upper limits
    ca_cfg = cat.clinical_calibration["ca199_fut_groups"]
    assert ca_cfg["FUT3-null"]["upper_99_u_ml"] == pytest.approx(3.0)
    assert ca_cfg["FUT-low"]["upper_99_u_ml"] == pytest.approx(34.9)
    assert ca_cfg["FUT-intermediate"]["upper_99_u_ml"] == pytest.approx(41.8)
    assert ca_cfg["FUT-high"]["upper_99_u_ml"] == pytest.approx(89.2)


def test_multi_ancestry_fut2_secretor_calling() -> None:
    # European non-secretor via rs601338 A/A
    eur_ns = call_fut2(parse_manual_dict({"rs601338": "A/A", "rs1047781": "A/A"}))
    assert eur_ns is not None
    assert eur_ns.functional_copies == 0
    assert eur_ns.non_secretor_alleles == 2

    # East Asian non-secretor via rs1047781 T/T (even though rs601338 is wild-type G/G!)
    eas_ns = call_fut2(parse_manual_dict({"rs601338": "G/G", "rs1047781": "T/T"}))
    assert eas_ns is not None
    assert eas_ns.functional_copies == 0
    assert eas_ns.non_secretor_alleles == 2

    # Proxy rs492602 fallback when rs601338 is missing
    proxy_ns = call_fut2(parse_manual_dict({"rs492602": "G/G"}))
    assert proxy_ns is not None
    assert proxy_ns.functional_copies == 0


def test_fut3_cis_linkage_does_not_double_count() -> None:
    """CRITICAL BIOINFORMATICS TEST:
    rs812936-G (c.202T>C) and rs778986-A (c.314C>T) travel in cis on le^2.
    A heterozygote for both MUST be called Le/le (1 functional copy), NOT FUT3-null!
    """
    het_le2 = call_fut3(parse_manual_dict({"rs812936": "A/G", "rs778986": "G/A"}))
    assert het_le2 is not None
    assert het_le2.functional_copies == 1
    assert het_le2.diplotype == "Le/le"
    assert not het_le2.phase_ambiguous

    # Similarly rs28362459-C (59G) + rs3745635-T (508A) ride in cis on le_59_508!
    het_le1 = call_fut3(parse_manual_dict({"rs28362459": "A/C", "rs3745635": "C/T"}))
    assert het_le1 is not None
    assert het_le1.functional_copies == 1
    assert het_le1.diplotype == "Le/le"

    # Compound heterozygote across TWO distinct haplotypes (le^2 + le_59_508) -> FUT3-null
    comp_het = call_fut3(parse_manual_dict({"rs812936": "A/G", "rs3745635": "C/T"}))
    assert comp_het is not None
    assert comp_het.functional_copies == 0
    assert comp_het.phase_ambiguous is True

    # Phased cis vs trans verification
    phased_cis = call_fut3(parse_manual_dict({"rs812936": "G|A", "rs3745635": "T|C"}))
    assert phased_cis is not None
    assert phased_cis.functional_copies == 1
    assert phased_cis.phase_ambiguous is False

    phased_trans = call_fut3(parse_manual_dict({"rs812936": "G|A", "rs3745635": "C|T"}))
    assert phased_trans is not None
    assert phased_trans.functional_copies == 0
    assert phased_trans.phase_ambiguous is False


def test_dbouk_2023_four_group_replication() -> None:
    model = GlycoRefModel()

    # 1. FUT3-null -> 3.0 U/mL
    r_null = model.score(parse_manual_dict({"rs601338": "A/A", "rs812936": "G/G"}))
    assert r_null.fut_group == "FUT3-null"
    assert r_null.ca199.personalized_p99 == pytest.approx(3.0, abs=0.05)

    # 2. FUT-low -> 34.9 U/mL
    r_low = model.score(parse_manual_dict({"rs601338": "G/G", "rs812936": "A/G"}))
    assert r_low.fut_group == "FUT-low"
    assert r_low.ca199.personalized_p99 == pytest.approx(34.9, abs=0.1)

    # 3. FUT-intermediate -> 41.8 U/mL
    r_int = model.score(parse_manual_dict({"rs601338": "G/A", "rs812936": "A/A"}))
    assert r_int.fut_group == "FUT-intermediate"
    assert r_int.ca199.personalized_p99 == pytest.approx(41.8, abs=0.1)

    # 4. FUT-high -> 89.2 U/mL
    r_high = model.score(parse_manual_dict({"rs601338": "A/A", "rs812936": "A/A"}))
    assert r_high.fut_group == "FUT-high"
    assert r_high.ca199.personalized_p99 == pytest.approx(89.2, abs=0.2)


def test_pleiotropic_joint_scoring_and_warnings() -> None:
    model = GlycoRefModel()
    # Healthy FUT-high + CEACAM5 rs9621-A carrier with CEA=7.5, CA19-9=75
    calls = parse_manual_dict(
        {
            "rs601338": "A/A",
            "rs812936": "A/A",
            "rs9621": "G/A",
            "rs2519093": "C/C",
            "rs10901252": "G/C",
        }
    )
    res = model.score(calls, ancestry="EUR", observed_cea=7.5, observed_ca199=75.0)
    assert res.fut_group == "FUT-high"
    assert res.cea.personalized_p99 > 6.0
    assert res.ca199.personalized_p99 == pytest.approx(89.2, abs=0.2)
    assert res.joint_enrichment_ratio is not None
    assert res.joint_enrichment_ratio > 10.0
    assert any("NEVER rule out cancer" in w for w in res.clinical_warnings)


def test_vcf_and_23andme_parsers(tmp_path: Path) -> None:
    vcf = tmp_path / "sample.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\n"
        "chr19\t48703417\trs601338\tG\tA\t.\tPASS\t.\tGT\t1|1\n"
        "chr19\t5844638\t.\tA\tG\t.\tPASS\t.\tGT\t0|0\n"
        "chr19\t41727239\trs9621\tG\tA\t.\tPASS\t.\tGT\t0/1\n"
        "chr9\t133257522\trs8176719\tT\tTC\t.\tPASS\t.\tGT\t0/0\n"
        "chr9\t133255935\trs8176746\tG\tT\t.\tPASS\t.\tGT\t0/0\n",
        encoding="utf-8",
    )
    calls = parse_vcf(vcf)
    assert set(calls.keys()) == {"rs601338", "rs812936", "rs9621", "rs8176719", "rs8176746"}
    assert calls["rs601338"].alleles == ("A", "A")
    assert calls["rs812936"].alleles == ("A", "A")
    assert call_abo(calls).blood_group == "O"

    raw_23 = tmp_path / "23andme.txt"
    raw_23.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs601338\t19\t48703417\tAA\n"
        "rs812936\t19\t5844638\tAG\n"
        "rs778986\t19\t5844526\tGA\n",
        encoding="utf-8",
    )
    calls_23 = parse_consumer_raw_txt(raw_23)
    assert call_dbouk_fut_group(call_fut2(calls_23), call_fut3(calls_23)) == "FUT-high"


def test_simulation_reproduces_ancestry_equity_and_pleiotropy() -> None:
    eur, _ = simulate_ancestry("EUR", n=25_000, residual_corr=0.0, seed=42)
    eas, _ = simulate_ancestry("EAS", n=25_000, residual_corr=0.0, seed=42)
    afr, _ = simulate_ancestry("AFR", n=25_000, residual_corr=0.0, seed=42)

    # Known biological prevalence benchmarks
    assert 6.0 <= eur.pct_fut3_null <= 10.0
    assert 16.0 <= eur.pct_fut_high <= 20.5
    assert 17.0 <= afr.pct_fut3_null <= 23.0
    # European-only panel misses almost all East Asian FUT-high individuals!
    assert eas.eur_only_missed_fut_high_pct > 95.0
    # Even at rho_resid = 0 (pure genetic pleiotropy), dual FP is enriched over naive independence
    assert eur.std_dual_fpr_pleiotropy_ratio > 1.2
    assert eur.fut_high_dual_vs_naive_ratio > 4.0
    # Personalized 99th-percentile cutoffs calibrate close to 1% marginally
    assert 0.7 <= eur.pers_fpr_cea_pct <= 1.3
    assert 0.7 <= eur.pers_fpr_ca199_pct <= 1.3

    # v0.2 South Asian FUT2 se302 blind spot verification
    sas, _ = simulate_ancestry("SAS", n=25_000, residual_corr=0.0, seed=42)
    assert sas.pct_fut_high >= 14.0
    assert sas.two_snp_fut2_missed_fut_high_pct >= 50.0


def test_v02_south_asian_se302_and_rare_wgs_scanning(tmp_path: Path) -> None:
    model = GlycoRefModel()
    # South Asian compound het (rs601338 G/A + rs200157007 C/T) -> se/se FUT-high!
    sas_calls = parse_manual_dict({"rs601338": "G/A", "rs200157007": "C/T", "rs812936": "A/A"})
    res_sas = model.score(sas_calls, ancestry="SAS")
    assert res_sas.fut2 is not None and res_sas.fut2.functional_copies == 0
    assert res_sas.fut_group == "FUT-high"
    assert res_sas.ca199.personalized_p99 == pytest.approx(89.2, abs=0.2)

    # African frameshift rs1799761 + rs601338 het -> se/se FUT-high!
    afr_calls = parse_manual_dict({"rs601338": "G/A", "rs1799761": "AC/A", "rs812936": "A/A"})
    res_afr = model.score(afr_calls, ancestry="AFR")
    assert res_afr.fut_group == "FUT-high"

    # WGS rare coding VCF scan: rare CEACAM5 stop-gain (rs562531881) + rare UKB rs41309437-A
    vcf = tmp_path / "wgs_rare.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\n"
        "chr19\t48703417\trs601338\tG\tA\t.\tPASS\t.\tGT\t0/0\n"
        "chr19\t5844638\trs812936\tA\tG\t.\tPASS\t.\tGT\t0/0\n"
        "chr19\t41887886\trs41309437\tG\tA\t.\tPASS\t.\tGT\t0/1\n"
        "chr19\t41720042\trs562531881\tG\tA\t.\tPASS\t.\tGT\t0/1\n",
        encoding="utf-8",
    )
    calls, rare = parse_vcf_with_rare(vcf)
    assert "rs41309437" in calls
    assert any(rf.gene == "CEACAM5" and rf.tier == "truncating_lof" for rf in rare)
    res_wgs = model.score(calls, ancestry="EUR", rare_findings=rare)
    assert res_wgs.cea.personalized_p99 > 5.0
    assert any("CEACAM5 pLoF" in w for w in res_wgs.clinical_warnings)


def test_v03_multimarker_panel_and_amy1_amylase() -> None:
    panel = MultiMarkerPanel()
    # CA 15-3 MUC1 rs760077 A/A pushes personalized ceiling well above A/A-unadjusted G/G
    ca15_high = panel.score_marker("CA15_3", {"rs760077": parse_genotype_string("rs760077", "A/A")})
    ca15_low = panel.score_marker("CA15_3", {"rs760077": parse_genotype_string("rs760077", "T/T")})
    assert ca15_high.personalized_p99 > ca15_low.personalized_p99 * 1.5

    # AFP SERPINA1 Pi*Z carrier has substantially lower personalized baseline
    afp_z = panel.score_marker("AFP", {"rs28929474": parse_genotype_string("rs28929474", "C/T")})
    assert afp_z.genetic_shift_sd < -0.7

    # ALP ASGR1/DLG4 del12 carrier has benignly elevated expected ALP ceiling
    alp_asgr = panel.score_marker("ALP", {"rs200489612": parse_genotype_string("rs200489612", "G/A")})
    assert alp_asgr.personalized_p99 > 140.0

    # AMY1 CNV: high diploid copy number (14 copies) yields constitutional amylase ceiling > 130 U/L
    amy_low = panel.score_amy1_amylase(4, observed_amylase_u_l=125.0)
    amy_high = panel.score_amy1_amylase(14, observed_amylase_u_l=125.0)
    assert amy_high.personalized_p99_u_l > amy_low.personalized_p99_u_l + 50.0
    assert amy_high.observed_percentile < amy_low.observed_percentile


def test_consumer_dna_indel_calling_abo_and_fut2(tmp_path: Path) -> None:
    """Consumer raw DNA files (23andMe / AncestryDNA) encode indels as I/D or -/C.
    Blood type A/B/AB users must not be misclassified as O, and African FUT2 rs1799761
    deletion carriers (DD/ID) must be detected.
    """
    # 23andMe Blood Type B (rs8176719=II, rs8176746=TT)
    f_b = tmp_path / "23andme_b.txt"
    f_b.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs8176719\t9\t133257522\tII\n"
        "rs8176746\t9\t133255935\tTT\n",
        encoding="utf-8",
    )
    assert call_abo(parse_consumer_raw_txt(f_b)).blood_group == "B"

    # 23andMe Blood Type A (rs8176719=DI, rs8176746=GG) & AB (II, GT) & O (DD, GG)
    f_a = tmp_path / "23andme_a.txt"
    f_a.write_text(
        "rs8176719\t9\t133257522\tDI\n"
        "rs8176746\t9\t133255935\tGG\n",
        encoding="utf-8",
    )
    assert call_abo(parse_consumer_raw_txt(f_a)).blood_group == "A"

    f_ab = tmp_path / "23andme_ab.txt"
    f_ab.write_text(
        "rs8176719\t9\t133257522\tII\n"
        "rs8176746\t9\t133255935\tGT\n",
        encoding="utf-8",
    )
    assert call_abo(parse_consumer_raw_txt(f_ab)).blood_group == "AB"

    f_o = tmp_path / "23andme_o.txt"
    f_o.write_text(
        "rs8176719\t9\t133257522\tDD\n"
        "rs8176746\t9\t133255935\tGG\n",
        encoding="utf-8",
    )
    assert call_abo(parse_consumer_raw_txt(f_o)).blood_group == "O"

    # 23andMe 2-char deletion notation (-C / C-) and AncestryDNA 5-column (- C)
    assert parse_genotype_string("rs8176719", "-C") is not None
    assert call_abo(
        {
            "rs8176719": parse_genotype_string("rs8176719", "-C"),
            "rs8176746": parse_genotype_string("rs8176746", "GG"),
        }
    ).blood_group == "A"

    f_anc = tmp_path / "ancestry_a.txt"
    f_anc.write_text(
        "rs8176719\t9\t133257522\t-\tC\n"
        "rs8176746\t9\t133255935\tG\tG\n",
        encoding="utf-8",
    )
    assert call_abo(parse_consumer_raw_txt(f_anc)).blood_group == "A"

    # 23andMe African FUT2 frameshift rs1799761 (AC -> A) encoded as DD / ID
    f_afr = tmp_path / "23andme_afr_fut2.txt"
    f_afr.write_text(
        "rs601338\t19\t48703417\tGG\n"
        "rs1799761\t19\t48703766\tDD\n",
        encoding="utf-8",
    )
    fut2_afr = call_fut2(parse_consumer_raw_txt(f_afr))
    assert fut2_afr is not None
    assert fut2_afr.functional_copies == 0
    assert fut2_afr.status == "Non-secretor (se/se)"


def test_vcf_rs8176719_deletion_orientation_and_sample_index_bounds(tmp_path: Path) -> None:
    """Deletion-oriented VCFs (REF=TC, ALT=T) must still call non-O 0/0 correctly,
    and invalid sample_index values must raise ValueError cleanly.
    """
    vcf = tmp_path / "del_oriented.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\r\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\r\n"
        "chr9\t133257522\trs8176719\tTC\tT\t.\tPASS\t.\tGT\t0/0\t1/1\r\n"
        "chr9\t133255935\trs8176746\tG\tT\t.\tPASS\t.\tGT\t0/1\t0/0\r\n",
        encoding="utf-8",
    )
    calls_s1 = parse_vcf(vcf, sample_index=0)
    assert calls_s1["rs8176719"].alleles == ("C", "C")
    assert call_abo(calls_s1).blood_group == "AB"

    calls_s2 = parse_vcf(vcf, sample_index=1)
    assert calls_s2["rs8176719"].alleles == ("-", "-")
    assert call_abo(calls_s2).blood_group == "O"

    # Out-of-bounds or negative sample_index must raise ValueError (not silently read ALT!)
    with pytest.raises(ValueError, match="sample_index"):
        parse_vcf(vcf, sample_index=-1)
    with pytest.raises(ValueError, match="sample_index"):
        parse_vcf(vcf, sample_index=2)


def test_phased_cis_fut2_and_phased_abo_resolution() -> None:
    """Phased cis FUT2 double-variant carriers retain one wild-type Se chromosome (Se/se),
    and phased ABO calls evaluate 261delG (rs8176719) + B-allele (rs8176746) per chromosome.
    """
    # Phased cis: chr0 carries both se428 (A) and se302 (T); chr1 is wild-type Se (G + C)
    fut2_cis = call_fut2(parse_manual_dict({"rs601338": "A|G", "rs200157007": "T|C"}))
    assert fut2_cis is not None
    assert fut2_cis.functional_copies == 1
    assert fut2_cis.non_secretor_alleles == 1
    assert fut2_cis.status == "Secretor (Se/se)"

    # Phased trans: chr0 carries se428 (A), chr1 carries se302 (T) -> se/se
    fut2_trans = call_fut2(parse_manual_dict({"rs601338": "A|G", "rs200157007": "C|T"}))
    assert fut2_trans is not None
    assert fut2_trans.functional_copies == 0
    assert fut2_trans.status == "Non-secretor (se/se)"

    # Phased ABO: chr0 = non-O (C) + non-B (G) => A; chr1 = O-deletion (-) + T => O
    abo_phased_a = call_abo(parse_manual_dict({"rs8176719": "C|-", "rs8176746": "G|T"}))
    assert abo_phased_a.blood_group == "A"

    # Phased ABO: chr0 = non-O (C) + B (T) => B; chr1 = O-deletion (-) + G => O
    abo_phased_b = call_abo(parse_manual_dict({"rs8176719": "C|-", "rs8176746": "T|G"}))
    assert abo_phased_b.blood_group == "B"


def test_invalid_observed_biomarkers_raise_value_error() -> None:
    """Zero, negative, NaN, or infinite observed biomarker values must raise ValueError
    rather than silently returning 'Noneth pct' or NaN/Inf JSON statistics.
    """
    model = GlycoRefModel()
    panel = MultiMarkerPanel()
    calls = parse_manual_dict({"rs601338": "A/A", "rs812936": "A/A"})

    for bad in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="observed_cea"):
            model.score(calls, observed_cea=bad)
        with pytest.raises(ValueError, match="observed_ca199"):
            model.score(calls, observed_ca199=bad)
        with pytest.raises(ValueError, match="observed_value"):
            panel.score_marker("AFP", {}, observed_value=bad)
        with pytest.raises(ValueError, match="observed_amylase_u_l"):
            panel.score_amy1_amylase(6, observed_amylase_u_l=bad)

    with pytest.raises(ValueError, match="Expected RSID=GENOTYPE"):
        cli_main(["panel", "--marker", "AFP", "--snp", "rs760077_missing_eq"])
