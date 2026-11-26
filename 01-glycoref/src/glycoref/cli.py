"""Command-line interface for GlycoRef (100% local, offline DNA scoring & simulation)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .catalog import VALID_ANCESTRIES, VariantCatalog
from .model import GlycoRefModel
from .parsers import parse_consumer_raw_txt, parse_manual_dict, parse_vcf_with_rare
from .simulate import simulate_all_ancestries


def _parse_snp_args(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected RSID=GENOTYPE (e.g. rs601338=A/A), got {pair!r}")
        rsid, gt = pair.split("=", 1)
        out[rsid.strip()] = gt.strip()
    return out


def cmd_score(args: argparse.Namespace) -> int:
    cat = VariantCatalog.load()
    calls = {}
    rare_findings = []
    if args.vcf:
        vcf_calls, vcf_rare = parse_vcf_with_rare(args.vcf, catalog=cat)
        calls.update(vcf_calls)
        rare_findings.extend(vcf_rare)
    if args.raw_txt:
        calls.update(parse_consumer_raw_txt(args.raw_txt, catalog=cat))
    if args.snp:
        calls.update(parse_manual_dict(_parse_snp_args(args.snp), catalog=cat))

    model = GlycoRefModel(cat)
    result = model.score(
        calls,
        ancestry=args.ancestry,
        smoker=args.smoker,
        observed_cea=args.cea,
        observed_ca199=args.ca199,
        rare_findings=rare_findings,
        assume_ref_if_missing=args.assume_ref,
    )

    if args.json:
        print(json.dumps(asdict(result), indent=2))
        return 0

    print("=== GlycoRef Personalized Baseline Report (Research Use Only) ===")
    print(f"Ancestry reference : {result.ancestry} | Smoker: {result.smoker}")
    print(f"FUT2 secretor      : {result.fut2.status if result.fut2 else 'Not genotyped'}")
    print(f"FUT3 Lewis         : {result.fut3.diplotype if result.fut3 else 'Not genotyped'}")
    print(f"Dbouk FUT group    : {result.fut_group}")
    print(f"ABO blood group    : {result.abo.blood_group}")
    print()
    for m in (result.cea, result.ca199):
        obs = f" | Observed: {m.observed_value} ({m.observed_percentile_personalized}th pct)" if m.observed_value is not None else ""
        print(
            f"{m.marker:8s} | Standard <= {m.standard_cutoff:<5} {m.unit:5s} | "
            f"Personalized median={m.personalized_median:<5} p95={m.personalized_p95:<5} p99={m.personalized_p99:<5} {m.unit}{obs}"
        )
    if result.joint_enrichment_ratio is not None:
        print()
        print(f"Naive independent joint prob   : {result.naive_independent_joint_prob:.6g}")
        print(f"Personalized joint prob        : {result.personalized_joint_prob:.6g}")
        print(f"Pleiotropic enrichment ratio   : {result.joint_enrichment_ratio:.2f}x")
    print()
    print(result.plain_english_summary)
    print("\nClinical Safety Notices:")
    for w in result.clinical_warnings:
        print(f"  - {w}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    rows = simulate_all_ancestries(
        n_per_ancestry=args.n,
        residual_corr=args.rho,
        seed=args.seed,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glycoref",
        description="Joint genotype-adjusted reference ranges for CEA and CA 19-9 (100% local).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a local VCF, 23andMe file, or manual SNP list.")
    p_score.add_argument("--vcf", type=str, help="Path to local GRCh38 .vcf or .vcf.gz file")
    p_score.add_argument("--raw-txt", type=str, help="Path to 23andMe / AncestryDNA raw .txt file")
    p_score.add_argument("--snp", action="append", default=[], help="Manual SNP e.g. --snp rs601338=A/A")
    p_score.add_argument("--ancestry", default="EUR", choices=VALID_ANCESTRIES)
    p_score.add_argument("--smoker", action="store_true")
    p_score.add_argument("--assume-ref", action="store_true", help="Treat untyped FUT2/FUT3 sites as wild-type")
    p_score.add_argument("--cea", type=float, default=None, help="Observed serum CEA (ng/mL)")
    p_score.add_argument("--ca199", type=float, default=None, help="Observed serum CA 19-9 (U/mL)")
    p_score.add_argument("--json", action="store_true", help="Output JSON")
    p_score.set_defaults(func=cmd_score)

    p_sim = sub.add_parser("simulate", help="Run 5-ancestry population discovery simulation.")
    p_sim.add_argument("--n", type=int, default=100_000, help="Individuals per ancestry (default: 100000)")
    p_sim.add_argument("--rho", type=float, default=0.15, help="Residual non-genetic correlation (default: 0.15)")
    p_sim.add_argument("--seed", type=int, default=20261126)
    p_sim.add_argument("--out", type=str, default=None, help="Optional output JSON path")
    p_sim.set_defaults(func=cmd_simulate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
