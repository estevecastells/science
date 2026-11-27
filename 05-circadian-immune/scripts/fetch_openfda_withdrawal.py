#!/usr/bin/env python3
"""Fetch LIVE FDA Adverse Event Reporting System (openFDA FAERS) data to reproduce
and quantify the disproportionality signal for post-discontinuation withdrawal pruritus
and urticaria across 2nd-generation H1 antihistamines (cetirizine, levocetirizine,
fexofenadine, loratadine, desloratadine, bilastine).

100% public openFDA API (https://api.fda.gov/drug/event.json).
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OPENFDA = "https://api.fda.gov/drug/event.json"
OUT_RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "openfda_antihistamine_withdrawal.json"

DRUGS = [
    ("CETIRIZINE",      "2nd-gen piperazine (FDA May 2025 warning)"),
    ("LEVOCETIRIZINE",  "2nd-gen piperazine (FDA May 2025 warning)"),
    ("FEXOFENADINE",    "2nd-gen piperidine (control)"),
    ("LORATADINE",      "2nd-gen piperidine (control)"),
    ("DESLORATADINE",   "2nd-gen piperidine (control)"),
    ("BILASTINE",       "2nd-gen benzimidazole (EU control)"),
    ("HYDROXYZINE",     "1st-gen piperazine parent (control)"),
    ("DIPHENHYDRAMINE", "1st-gen ethanolamine (control)"),
]


def query_faers_count(search_expr: str) -> int:
    q = urllib.parse.urlencode({"search": search_expr, "limit": 1})
    url = f"{OPENFDA}?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "science-open-lab/0.5"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return int((data.get("meta") or {}).get("results", {}).get("total", 0))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return 0
        raise


def query_top_reactions(drug_generic: str) -> list[dict]:
    q = urllib.parse.urlencode(
        {
            "search": f'patient.drug.openfda.generic_name:"{drug_generic}"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 15,
        }
    )
    url = f"{OPENFDA}?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "science-open-lab/0.5"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("results", [])[:15]
    except Exception:
        return []


def compute_ror(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Reporting Odds Ratio (ROR) and 95% Wald CI with Haldane 0.5 continuity correction."""
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(ror) - 1.96 * se)
    hi = math.exp(math.log(ror) + 1.96 * se)
    return round(ror, 2), round(lo, 2), round(hi, 2)


def main() -> None:
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

    # Background FAERS totals for disproportionality denominator
    total_all = query_faers_count("_exists_:patient.reaction.reactionmeddrapt")
    total_withdrawal_pruritus = query_faers_count(
        'patient.reaction.reactionmeddrapt.exact:"DRUG WITHDRAWAL SYNDROME" AND patient.reaction.reactionmeddrapt.exact:"PRURITUS"'
    )
    total_withdrawal_any = query_faers_count(
        'patient.reaction.reactionmeddrapt.exact:"DRUG WITHDRAWAL SYNDROME"'
    )
    total_rebound = query_faers_count(
        'patient.reaction.reactionmeddrapt.exact:"REBOUND EFFECT"'
    )
    print(f"[FAERS Background] total={total_all:,} | withdrawal_syndrome={total_withdrawal_any:,} | withdrawal+pruritus={total_withdrawal_pruritus:,} | rebound_effect={total_rebound:,}")

    rows = []
    for name, desc in DRUGS:
        # Match either openfda.generic_name OR medicinalproduct containing the drug name
        drug_q = f'(patient.drug.openfda.generic_name:"{name}" OR patient.drug.medicinalproduct:"{name}")'
        n_total = query_faers_count(drug_q)
        n_pruritus = query_faers_count(f'{drug_q} AND patient.reaction.reactionmeddrapt.exact:"PRURITUS"')
        n_urticaria = query_faers_count(f'{drug_q} AND patient.reaction.reactionmeddrapt.exact:"URTICARIA"')
        n_wd = query_faers_count(f'{drug_q} AND patient.reaction.reactionmeddrapt.exact:"DRUG WITHDRAWAL SYNDROME"')
        n_wd_prur = query_faers_count(
            f'{drug_q} AND patient.reaction.reactionmeddrapt.exact:"DRUG WITHDRAWAL SYNDROME" AND patient.reaction.reactionmeddrapt.exact:"PRURITUS"'
        )
        n_rebound = query_faers_count(f'{drug_q} AND patient.reaction.reactionmeddrapt.exact:"REBOUND EFFECT"')
        n_wd_or_reb_prur = query_faers_count(
            f'{drug_q} AND (patient.reaction.reactionmeddrapt.exact:"DRUG WITHDRAWAL SYNDROME" OR patient.reaction.reactionmeddrapt.exact:"REBOUND EFFECT") AND (patient.reaction.reactionmeddrapt.exact:"PRURITUS" OR patient.reaction.reactionmeddrapt.exact:"URTICARIA")'
        )
        top_rx = query_top_reactions(name)

        # Compute ROR of (DRUG WITHDRAWAL SYNDROME + PRURITUS) vs all other FAERS reports
        a = n_wd_prur
        b = max(0, n_total - a)
        c = max(0, total_withdrawal_pruritus - a)
        d = max(0, total_all - a - b - c)
        ror, ror_lo, ror_hi = compute_ror(a, b, c, d)

        pct_wd_prur = (100.0 * n_wd_prur / n_total) if n_total else 0.0
        pct_prur = (100.0 * n_pruritus / n_total) if n_total else 0.0

        rec = {
            "drug": name,
            "class_note": desc,
            "faers_total_reports": n_total,
            "pruritus_reports": n_pruritus,
            "urticaria_reports": n_urticaria,
            "withdrawal_syndrome_reports": n_wd,
            "withdrawal_plus_pruritus_reports": n_wd_prur,
            "rebound_effect_reports": n_rebound,
            "withdrawal_or_rebound_with_itch_hives": n_wd_or_reb_prur,
            "pct_reports_pruritus": round(pct_prur, 2),
            "pct_reports_withdrawal_pruritus": round(pct_wd_prur, 3),
            "ror_withdrawal_pruritus": ror,
            "ror_ci95_low": ror_lo,
            "ror_ci95_high": ror_hi,
            "top_reactions": top_rx[:8],
        }
        rows.append(rec)
        print(
            f"{name:16s} | total={n_total:7,d} | pruritus={n_pruritus:6,d} ({pct_prur:5.1f}%) | "
            f"wd+prur={n_wd_prur:5,d} ({pct_wd_prur:5.2f}%) | wd/reb+itch={n_wd_or_reb_prur:5,d} | "
            f"ROR={ror:6.1f}x [{ror_lo:.1f}-{ror_hi:.1f}]"
        )
        time.sleep(0.25)

    payload = {
        "source": "openFDA FAERS Drug Adverse Event API (https://api.fda.gov/drug/event.json)",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "background": {
            "total_faers_reports": total_all,
            "total_withdrawal_syndrome": total_withdrawal_any,
            "total_withdrawal_plus_pruritus": total_withdrawal_pruritus,
            "total_rebound_effect": total_rebound,
        },
        "drugs": rows,
    }
    OUT_RAW.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved openFDA FAERS pharmacovigilance dataset to {OUT_RAW}")


if __name__ == "__main__":
    main()
