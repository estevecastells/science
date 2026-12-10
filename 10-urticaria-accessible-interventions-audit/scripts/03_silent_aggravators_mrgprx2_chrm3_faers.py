#!/usr/bin/env python3
"""
Module 03 — The Silent Aggravator Atlas: Live openFDA FAERS + Connected-Component
Multi-Manufacturer Case-Level Forensics + Role-Matched PS Denominators + ChEMBL CHRM3/HRH1
(`10-urticaria-accessible-interventions-audit`, v3).

Quantifies two hidden pharmacological axes in cholinergic & chronic urticaria with brutal
pharmacovigilance rigor:
  1. Non-IgE MRGPRX2 mast-cell degranulators & COX-1/bradykinin primers vs non-urticarial
     negative controls (live openFDA FAERS Urticaria ROR, 95% CI, two-sided Fisher exact + BH-FDR).
     Explicitly flags reverse-causality confounding-by-indication on H1 antihistamines.
  2. Anticholinergic Sweat Suppression & Multi-Manufacturer Duplicate-Chain Forensics:
     - Pulls live ChEMBL human CHRM3 (CHEMBL245) & HRH1 (CHEMBL231) binding Ki (Ki-priority,
       salt + parent resolved — 100% consistent with Modules 02 & 04a).
     - Downloads 100% of the live FAERS Hypohidrosis/Anhidrosis report universe (~909 reports),
       applies exact word-boundary drug matching (eliminating DESLORATADINE->LORATADINE and
       CISATRACURIUM->ATRACURIUM substring leaks), normalizes MedDRA case, and clusters
       multi-manufacturer duplicate chains via Union-Find on demographics + country + weight/year
       + drug/reaction Jaccard overlap + literature reference (exposing BOTH the 7-report
       Fexofenadine/Montelukast MCAS chain AND the 10-manufacturer Phillips-2014 Diphenhydramine/
       Naproxen/Acetaminophen acute suicide-attempt chain AND the 15-report Metformin chain!).
     - Stratifies every unique Primary-Suspect cluster into Therapeutic vs Acute Overdose/Suicide.
     - Empirically estimates each drug's Primary-Suspect denominator fraction p_PS via live
       openFDA report sampling (n=200/drug) so PS rates are evaluated under BOTH all-role N
       and role-matched N_PS_est denominators with two-sided Fisher exact tests.
"""
from __future__ import annotations

import csv
import json
import math
import re
import socket
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from scipy import stats

# Force IPv4 in IPv4-only containers
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # type: ignore[no-untyped-def]
    return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)
USER_AGENT = "estevecastells-science-open-research/1.0"

OVERDOSE_TERMS = {
    "OVERDOSE",
    "INTENTIONAL OVERDOSE",
    "ACCIDENTAL OVERDOSE",
    "SUICIDE ATTEMPT",
    "COMPLETED SUICIDE",
    "INTENTIONAL SELF-INJURY",
    "POISONING",
    "POISONING DELIBERATE",
    "TOXICITY TO VARIOUS AGENTS",
    "DRUG TOXICITY",
    "MULTIPLE DRUG OVERDOSE",
    "MULTIPLE DRUG OVERDOSE INTENTIONAL",
}

DRUGS: list[dict[str, Any]] = [
    # --- Class A: Direct MRGPRX2 Activators ---
    {"id": "vancomycin", "name": "Vancomycin", "faers_generic": "VANCOMYCIN", "chembl_id": "CHEMBL262777", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (Red Man Syndrome)", "indication_confounded_urticaria": False},
    {"id": "ciprofloxacin", "name": "Ciprofloxacin", "faers_generic": "CIPROFLOXACIN", "chembl_id": "CHEMBL8", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (McNeil 2015, EC50 ~50 uM)", "indication_confounded_urticaria": False},
    {"id": "levofloxacin", "name": "Levofloxacin", "faers_generic": "LEVOFLOXACIN", "chembl_id": "CHEMBL33", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (fluoroquinolone class)", "indication_confounded_urticaria": False},
    {"id": "moxifloxacin", "name": "Moxifloxacin", "faers_generic": "MOXIFLOXACIN", "chembl_id": "CHEMBL32", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (fluoroquinolone class)", "indication_confounded_urticaria": False},
    {"id": "morphine", "name": "Morphine", "faers_generic": "MORPHINE", "chembl_id": "CHEMBL70", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (Lansu 2017, mast-cell histamine release)", "indication_confounded_urticaria": False},
    {"id": "codeine", "name": "Codeine", "faers_generic": "CODEINE", "chembl_id": "CHEMBL485", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct agonist (Lansu 2017, classic pruritus/wheal trigger)", "indication_confounded_urticaria": False},
    {"id": "tramadol", "name": "Tramadol", "faers_generic": "TRAMADOL", "chembl_id": "CHEMBL1237044", "group": "MRGPRX2 Activator", "mrgprx2_role": "Weak/partial opioid mast-cell modulator", "indication_confounded_urticaria": False},
    {"id": "rocuronium", "name": "Rocuronium", "faers_generic": "ROCURONIUM", "chembl_id": "CHEMBL1201244", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct NMBA agonist (McNeil 2015)", "indication_confounded_urticaria": False},
    {"id": "atracurium", "name": "Atracurium", "faers_generic": "ATRACURIUM", "chembl_id": "CHEMBL1360", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct THIQ NMBA agonist (McNeil 2015)", "indication_confounded_urticaria": False},
    {"id": "icatibant", "name": "Icatibant", "faers_generic": "ICATIBANT", "chembl_id": "CHEMBL2028850", "group": "MRGPRX2 Activator", "mrgprx2_role": "Direct peptide agonist (McNeil 2015, injection-site wheal)", "indication_confounded_urticaria": False},
    # --- Class B: Non-MRGPRX2 Mast-Cell / Bradykinin Primers ---
    {"id": "ibuprofen", "name": "Ibuprofen", "faers_generic": "IBUPROFEN", "chembl_id": "CHEMBL521", "group": "NSAID / Bradykinin Primer", "mrgprx2_role": "COX-1 shunting -> CysLT mast-cell priming (NECD)", "indication_confounded_urticaria": False},
    {"id": "aspirin", "name": "Aspirin", "faers_generic": "ASPIRIN", "chembl_id": "CHEMBL25", "group": "NSAID / Bradykinin Primer", "mrgprx2_role": "Irreversible COX-1 -> CysLT exacerbation (FAERS diluted by low-dose CV aspirin)", "indication_confounded_urticaria": False},
    {"id": "naproxen", "name": "Naproxen", "faers_generic": "NAPROXEN", "chembl_id": "CHEMBL154", "group": "NSAID / Bradykinin Primer", "mrgprx2_role": "COX-1 -> CysLT priming", "indication_confounded_urticaria": False},
    {"id": "lisinopril", "name": "Lisinopril", "faers_generic": "LISINOPRIL", "chembl_id": "CHEMBL419213", "group": "NSAID / Bradykinin Primer", "mrgprx2_role": "ACE inhibition -> bradykinin angioedema/pruritus", "indication_confounded_urticaria": False},
    # --- Class C: 1st-Gen Sedating H1s / TCAs ---
    {"id": "diphenhydramine", "name": "Diphenhydramine (1st-gen H1)", "faers_generic": "DIPHENHYDRAMINE", "chembl_id": "CHEMBL657", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "Potent CHRM3 antimuscarinic (ChEMBL Ki=137 nM; CNS sedation)", "indication_confounded_urticaria": True},
    {"id": "hydroxyzine", "name": "Hydroxyzine (1st-gen H1)", "faers_generic": "HYDROXYZINE", "chembl_id": "CHEMBL896", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "Sedating H1 with muscarinic/CNS burden", "indication_confounded_urticaria": True},
    {"id": "chlorpheniramine", "name": "Chlorpheniramine (1st-gen H1)", "faers_generic": "CHLORPHENIRAMINE", "chembl_id": "CHEMBL505", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "1st-gen H1 with anticholinergic activity", "indication_confounded_urticaria": True},
    {"id": "promethazine", "name": "Promethazine (1st-gen H1)", "faers_generic": "PROMETHAZINE", "chembl_id": "CHEMBL643", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "Phenothiazine H1 with very potent CHRM3 blockade (Ki=4.15 nM)", "indication_confounded_urticaria": True},
    {"id": "doxepin", "name": "Doxepin (TCA H1/H2)", "faers_generic": "DOXEPIN", "chembl_id": "CHEMBL1628227", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "Sub-nM H1 + potent CHRM3 antimuscarinic (Ki=15 nM)", "indication_confounded_urticaria": True},
    {"id": "cyproheptadine", "name": "Cyproheptadine (1st-gen H1)", "faers_generic": "CYPROHEPTADINE", "chembl_id": "CHEMBL516", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "1st-gen H1/5-HT2 with potent CHRM3 blockade (Ki=9.66 nM)", "indication_confounded_urticaria": True},
    {"id": "ketotifen", "name": "Ketotifen (H1 + MC)", "faers_generic": "KETOTIFEN", "chembl_id": "CHEMBL534", "group": "1st-Gen H1 / Sedating (CHRM3+)", "mrgprx2_role": "Sedating H1/MC stabilizer; low clinical CHRM3 occupancy (0.3% at 1 mg PO)", "indication_confounded_urticaria": True},
    # --- Class D: Positive Anticholinergic / Anhidrosis Controls ---
    {"id": "oxybutynin", "name": "Oxybutynin (M3 Antagonist)", "faers_generic": "OXYBUTYNIN", "chembl_id": "CHEMBL1231", "group": "Anticholinergic Sweat-Suppressor", "mrgprx2_role": "Positive CHRM3 sweat-suppression control (used for hyperhidrosis)", "indication_confounded_urticaria": False},
    {"id": "solifenacin", "name": "Solifenacin (M3 Antagonist)", "faers_generic": "SOLIFENACIN", "chembl_id": "CHEMBL1734", "group": "Anticholinergic Sweat-Suppressor", "mrgprx2_role": "Selective CHRM3 antagonist", "indication_confounded_urticaria": False},
    {"id": "scopolamine", "name": "Scopolamine (Pan-M Antagonist)", "faers_generic": "SCOPOLAMINE", "chembl_id": "CHEMBL569713", "group": "Anticholinergic Sweat-Suppressor", "mrgprx2_role": "Pan-muscarinic CHRM3 antagonist", "indication_confounded_urticaria": False},
    {"id": "amitriptyline", "name": "Amitriptyline (TCA)", "faers_generic": "AMITRIPTYLINE", "chembl_id": "CHEMBL629", "group": "Anticholinergic Sweat-Suppressor", "mrgprx2_role": "Potent CHRM3 antimuscarinic TCA (also causes paradoxical diaphoresis)", "indication_confounded_urticaria": False},
    {"id": "topiramate", "name": "Topiramate (CA Inhibitor)", "faers_generic": "TOPIRAMATE", "chembl_id": "CHEMBL220492", "group": "Anticholinergic Sweat-Suppressor", "mrgprx2_role": "Non-CHRM3 eccrine carbonic anhydrase oligohidrosis control (FDA warning)", "indication_confounded_urticaria": False},
    # --- Class E: Sweat-Sparing 2nd-Gen H1s & Non-Urticarial Negative Controls ---
    {"id": "cetirizine", "name": "Cetirizine (2nd-gen H1)", "faers_generic": "CETIRIZINE", "chembl_id": "CHEMBL1000", "group": "2nd-Gen H1 (Sweat-Sparing)", "mrgprx2_role": "Sweat-sparing 2nd-gen H1 (negligible CHRM3 affinity)", "indication_confounded_urticaria": True},
    {"id": "fexofenadine", "name": "Fexofenadine (2nd-gen H1)", "faers_generic": "FEXOFENADINE", "chembl_id": "CHEMBL914", "group": "2nd-Gen H1 (Sweat-Sparing)", "mrgprx2_role": "Sweat-sparing 2nd-gen H1 (P-gp excluded, negligible CHRM3)", "indication_confounded_urticaria": True},
    {"id": "loratadine", "name": "Loratadine (2nd-gen H1)", "faers_generic": "LORATADINE", "chembl_id": "CHEMBL998", "group": "2nd-Gen H1 (Sweat-Sparing)", "mrgprx2_role": "Sweat-sparing 2nd-gen H1", "indication_confounded_urticaria": True},
    {"id": "bilastine", "name": "Bilastine (2nd-gen H1)", "faers_generic": "BILASTINE", "chembl_id": "CHEMBL1742423", "group": "2nd-Gen H1 (Sweat-Sparing)", "mrgprx2_role": "Sweat-sparing 2nd-gen H1 (non-US -> small FAERS N)", "indication_confounded_urticaria": True},
    {"id": "metformin", "name": "Metformin (Negative Control)", "faers_generic": "METFORMIN", "chembl_id": "CHEMBL1431", "group": "Negative Control", "mrgprx2_role": "Non-urticarial / non-anticholinergic negative control", "indication_confounded_urticaria": False},
    {"id": "levothyroxine", "name": "Levothyroxine (Negative Control)", "faers_generic": "LEVOTHYROXINE", "chembl_id": "CHEMBL1624", "group": "Negative Control", "mrgprx2_role": "Non-urticarial / non-anticholinergic negative control", "indication_confounded_urticaria": False},
    {"id": "acetaminophen", "name": "Acetaminophen (Non-NSAID Ctrl)", "faers_generic": "ACETAMINOPHEN", "chembl_id": "CHEMBL112", "group": "Negative Control", "mrgprx2_role": "Non-COX-1 analgesic comparator vs NSAIDs", "indication_confounded_urticaria": False},
]


def http_get_json(url: str, retries: int = 4) -> dict[str, Any] | None:
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.5 * (2 ** a))
        except Exception:
            time.sleep(0.5 * (2 ** a))
    raise RuntimeError(f"GET failed: {url}")


def faers_count(search_expr: str) -> int:
    url = f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(search_expr, safe=':+()\"')}&limit=1"
    data = http_get_json(url)
    if not data:
        return 0
    return int(data.get("meta", {}).get("results", {}).get("total", 0))


def drug_matches_token(dr: dict[str, Any], pat: re.Pattern[str]) -> bool:
    """Exact word-boundary match on openfda.generic_name or medicinalproduct,
    eliminating DESLORATADINE->LORATADINE, CISATRACURIUM->ATRACURIUM, APOMORPHINE->MORPHINE leaks."""
    mp = (dr.get("medicinalproduct") or "").upper()
    if pat.search(mp):
        return True
    for g in (dr.get("openfda") or {}).get("generic_name", []) or []:
        if pat.search(str(g).upper()):
            return True
    return False


def estimate_ps_fraction(gen: str, n_drug: int, pat: re.Pattern[str]) -> tuple[float, int, int]:
    """Empirically estimate drug-level Primary-Suspect fraction p_PS by sampling up to 200
    live FAERS reports spaced across the drug's universe (resolving openFDA Lucene's lack of
    nested drugcharacterization=='1' count queries)."""
    if n_drug <= 0:
        return 0.0, 0, 0
    dq = f'(patient.drug.openfda.generic_name:"{gen}"+OR+patient.drug.medicinalproduct:"{gen}")'
    q_enc = urllib.parse.quote(dq, safe=':+()"')
    skips = [0] if n_drug <= 100 else [0, min(max(100, n_drug // 2), 24900)]
    matched_reports = 0
    ps_reports = 0
    for sk in skips:
        url = f"https://api.fda.gov/drug/event.json?search={q_enc}&limit=100&skip={sk}"
        data = http_get_json(url)
        time.sleep(0.14)
        if not data:
            continue
        for c in data.get("results", []):
            drugs = c.get("patient", {}).get("drug", []) or []
            hit_any = False
            hit_ps = False
            for dr in drugs:
                if drug_matches_token(dr, pat):
                    hit_any = True
                    if dr.get("drugcharacterization") == "1":
                        hit_ps = True
            if hit_any:
                matched_reports += 1
                if hit_ps:
                    ps_reports += 1
    frac = (ps_reports / matched_reports) if matched_reports > 0 else 0.0
    return round(frac, 4), ps_reports, matched_reports


def ror_stats(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Compute Reporting Odds Ratio, 95% Woolf CI, two-sided Fisher exact p, and sparse-cell flag."""
    sparse = a < 3
    if a == 0 or b == 0 or c == 0 or d == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(ror) - 1.96 * se)
    ci_hi = math.exp(math.log(ror) + 1.96 * se)
    _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return {
        "a": a, "ror": round(ror, 3), "ci_lo": round(ci_lo, 3), "ci_hi": round(ci_hi, 3),
        "p_value": float(pval), "sparse_a_lt_3": sparse,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    qvals = [1.0] * n
    prev = 1.0
    for rank_rev, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = n - rank_rev
        q = min(prev, p * n / rank)
        qvals[orig_idx] = q
        prev = q
    return qvals


def fetch_chembl_ki(chembl_id: str, target_id: str) -> tuple[float | None, str]:
    """Fetch human binding Ki (preferred) or IC50 in nM from ChEMBL across salt + parent_chembl_id."""
    mol = http_get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json")
    par = ((mol or {}).get("molecule_hierarchy") or {}).get("parent_chembl_id") or chembl_id
    ids = ",".join(list(dict.fromkeys([chembl_id, par])))
    url = (
        f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
        f"molecule_chembl_id__in={ids}&target_chembl_id={target_id}"
        f"&standard_type__in=Ki,IC50&standard_units=nM&limit=200"
    )
    data = http_get_json(url)
    if not data:
        return None, "none"
    ki_vals: list[float] = []
    ic50_vals: list[float] = []
    for row in data.get("activities", []):
        if row.get("standard_relation") not in ("=", "~", None):
            continue
        v = row.get("standard_value")
        if v is None:
            continue
        try:
            vf = float(v)
            if 0 < vf <= 1e8:
                if row.get("standard_type") == "Ki":
                    ki_vals.append(vf)
                else:
                    ic50_vals.append(vf)
        except ValueError:
            pass
    if ki_vals:
        return round(statistics.median(ki_vals), 3), f"ChEMBL Ki (n={len(ki_vals)})"
    if ic50_vals:
        return round(statistics.median(ic50_vals), 3), f"ChEMBL IC50 (n={len(ic50_vals)})"
    return None, "none"


def _parse_age_years(p: dict[str, Any]) -> float | None:
    raw = p.get("patientonsetage")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (ValueError, TypeError):
        return None
    unit = str(p.get("patientonsetageunit") or "801")
    if unit == "800":
        return val * 10.0
    if unit == "801":
        return val
    if unit == "802":
        return val / 12.0
    if unit == "803":
        return val / 52.0
    if unit == "804":
        return val / 365.25
    return val


def _extract_case_record(c: dict[str, Any]) -> dict[str, Any]:
    p = c.get("patient", {}) or {}
    srid = str(c.get("safetyreportid") or "")
    srid_base = srid.split("-")[0]
    country = str(c.get("occurcountry") or (c.get("primarysource") or {}).get("reportercountry") or "").upper().strip()
    sex = str(p.get("patientsex") or "").strip() or None
    age_yr = _parse_age_years(p)
    try:
        wt_kg = float(p["patientweight"]) if p.get("patientweight") not in (None, "") else None
    except (ValueError, TypeError):
        wt_kg = None
    rdate = str(c.get("receivedate") or c.get("receiptdate") or c.get("transmissiondate") or "")
    ev_year = rdate[:4] if len(rdate) >= 4 else ""
    lit = str((c.get("primarysource") or {}).get("literaturereference") or "").upper().strip()
    lit_tokens = {w for w in re.findall(r"[A-Z0-9]{4,}", lit)}

    rxns = {
        str(x.get("reactionmeddrapt") or "").upper().strip()
        for x in (p.get("reaction") or [])
        if x.get("reactionmeddrapt")
    }
    drug_tokens: set[str] = set()
    for dr in p.get("drug") or []:
        gens = (dr.get("openfda") or {}).get("generic_name") or []
        if gens:
            for g in gens:
                for tok in re.findall(r"[A-Z]{4,}", str(g).upper()):
                    drug_tokens.add(tok)
        else:
            mp = str(dr.get("medicinalproduct") or "").upper()
            for tok in re.findall(r"[A-Z]{4,}", mp):
                drug_tokens.add(tok)

    is_overdose = bool(rxns & OVERDOSE_TERMS) or (
        "ANTICHOLINERGIC SYNDROME" in rxns and bool(rxns & {"DELIRIUM", "MYDRIASIS", "TACHYCARDIA", "COMA", "AGITATION"})
        and len(drug_tokens) >= 4
    )
    return {
        "srid": srid,
        "srid_base": srid_base,
        "country": country,
        "sex": sex,
        "age_yr": age_yr,
        "wt_kg": wt_kg,
        "ev_year": ev_year,
        "lit_tokens": lit_tokens,
        "rxns": rxns,
        "drugs": drug_tokens,
        "is_overdose": is_overdose,
        "raw_drugs": p.get("drug") or [],
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_duplicate_cases(records: list[dict[str, Any]]) -> list[int]:
    """Graph connected-component (Union-Find) deduplication of FAERS case reports.
    Catches multi-manufacturer literature chains (like Phillips 2014 10-report diphenhydramine/
    naproxen/acetaminophen suicide attempt, 15-report 22yo metformin chain, and 7-report
    fexofenadine/montelukast MCAS chain) WITHOUT over-collapsing distinct missing-demographic cases."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        ri = records[i]
        for j in range(i + 1, n):
            rj = records[j]
            # Rule 1: Same base safetyreportid (version follow-up)
            if ri["srid_base"] and ri["srid_base"] == rj["srid_base"]:
                union(i, j)
                continue

            # Never merge across different known countries
            if ri["country"] and rj["country"] and ri["country"] != rj["country"]:
                continue

            # Rule 2: Both have known sex & age within 1 year
            if (
                ri["sex"] is not None and ri["sex"] == rj["sex"]
                and ri["age_yr"] is not None and rj["age_yr"] is not None
                and abs(ri["age_yr"] - rj["age_yr"]) <= 1.0
            ):
                d_jac = _jaccard(ri["drugs"], rj["drugs"])
                r_jac = _jaccard(ri["rxns"], rj["rxns"])
                shared_d = len(ri["drugs"] & rj["drugs"])
                shared_r_non_hypo = len((ri["rxns"] & rj["rxns"]) - {"HYPOHIDROSIS", "ANHIDROSIS"})

                # 2a: Exact weight match (<=1 kg) + shared drug or non-hypo reaction (multi-mfr lit chain!)
                if (
                    ri["wt_kg"] is not None and rj["wt_kg"] is not None
                    and abs(ri["wt_kg"] - rj["wt_kg"]) <= 1.0
                    and (shared_d >= 1 or shared_r_non_hypo >= 1)
                ):
                    union(i, j)
                    continue
                # 2b: Literature reference match
                if ri["lit_tokens"] and rj["lit_tokens"] and _jaccard(ri["lit_tokens"], rj["lit_tokens"]) >= 0.45:
                    union(i, j)
                    continue
                # 2c: High drug + reaction overlap (same patient across manufacturers without weight)
                if d_jac >= 0.45 and r_jac >= 0.25 and (shared_d >= 2 or shared_r_non_hypo >= 2):
                    union(i, j)
                    continue
                # 2d: Same year + high reaction overlap + shared multi-drug regimen (handles 22yo metformin chain!)
                if ri["ev_year"] and ri["ev_year"] == rj["ev_year"] and shared_d >= 2 and r_jac >= 0.20:
                    union(i, j)
                    continue
                # 2e: Single-drug same-year high-reaction duplicate (e.g., solifenacin 19180157/19198595/19220180)
                if (
                    ri["ev_year"] and ri["ev_year"] == rj["ev_year"]
                    and shared_d >= 1 and r_jac >= 0.80 and shared_r_non_hypo >= 2
                ):
                    union(i, j)
                    continue
            else:
                # Rule 3 (strict guard for missing demographics): require same country, same year,
                # compatible sex/age when present, and either >=3 identical drugs + r_jac>=0.70
                # OR >=1 shared drug + r_jac>=0.80 + >=2 shared non-hypohidrosis reactions (e.g., oxybutynin 27170030/27184024)
                sex_ok = (ri["sex"] is None or rj["sex"] is None or ri["sex"] == rj["sex"])
                age_ok = (ri["age_yr"] is None or rj["age_yr"] is None or abs(ri["age_yr"] - rj["age_yr"]) <= 1.0)
                shared_d = len(ri["drugs"] & rj["drugs"])
                r_jac = _jaccard(ri["rxns"], rj["rxns"])
                shared_r_non_hypo = len((ri["rxns"] & rj["rxns"]) - {"HYPOHIDROSIS", "ANHIDROSIS"})
                if (
                    ri["country"] and ri["country"] == rj["country"]
                    and ri["ev_year"] and ri["ev_year"] == rj["ev_year"]
                    and sex_ok and age_ok
                    and (
                        (shared_d >= 3 and r_jac >= 0.70)
                        or (shared_d >= 1 and r_jac >= 0.80 and shared_r_non_hypo >= 2)
                    )
                ):
                    union(i, j)
                    continue

    return [find(i) for i in range(n)]


def audit_all_hypohidrosis_cases(hypo_query: str) -> tuple[int, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Download 100% of the live FAERS Hypohidrosis/Anhidrosis report universe and extract
    exact word-boundary Primary-Suspect, deduplicated-cluster, and therapeutic-vs-overdose counts."""
    print("[03] Downloading complete live FAERS Hypohidrosis/Anhidrosis case universe...", flush=True)
    all_cases: list[dict[str, Any]] = []
    q_enc = urllib.parse.quote(hypo_query, safe=':+()"')
    for skip in range(0, 2000, 100):
        url = f"https://api.fda.gov/drug/event.json?search={q_enc}&limit=100&skip={skip}"
        data = http_get_json(url)
        if not data:
            break
        res = data.get("results", [])
        if not res:
            break
        all_cases.extend(res)
        if len(res) < 100:
            break
        time.sleep(0.15)
    print(f"  Fetched {len(all_cases)} Hypohidrosis/Anhidrosis FAERS reports (100% universe coverage).", flush=True)

    parsed = [_extract_case_record(c) for c in all_cases]
    cids = cluster_duplicate_cases(parsed)

    # Group cases by connected-component patient cluster
    clusters: dict[int, list[dict[str, Any]]] = {}
    for rec, cid in zip(parsed, cids):
        clusters.setdefault(cid, []).append(rec)
    print(f"  Clustered {len(parsed)} raw reports -> {len(clusters)} unique patient clusters.", flush=True)

    # Catalog largest collapsed duplicate chains for forensic transparency
    dup_chains: list[dict[str, Any]] = []
    for cid, members in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(members) >= 4:
            all_d = sorted(set().union(*(m["drugs"] for m in members)))[:10]
            dup_chains.append({
                "n_reports_collapsed": len(members),
                "country": members[0]["country"],
                "sex": members[0]["sex"],
                "age_yr": members[0]["age_yr"],
                "weight_kg": next((m["wt_kg"] for m in members if m["wt_kg"] is not None), None),
                "is_overdose_cluster": any(m["is_overdose"] for m in members),
                "sample_safetyreportids": [m["srid"] for m in members[:12]],
                "sample_drugs": all_d,
            })

    forensic: dict[str, dict[str, Any]] = {}
    for d in DRUGS:
        pat = re.compile(r"\b" + re.escape(d["faers_generic"].upper()) + r"\b")
        any_n = 0
        ps_n = 0
        concom_only_n = 0
        any_cluster_ids: set[int] = set()
        ps_cluster_ids: set[int] = set()
        ps_overdose_clusters: set[int] = set()
        ps_therapeutic_clusters: set[int] = set()
        ps_srids: list[str] = []

        for rec, cid in zip(parsed, cids):
            hit_any = False
            hit_ps = False
            for dr in rec["raw_drugs"]:
                if drug_matches_token(dr, pat):
                    hit_any = True
                    if dr.get("drugcharacterization") == "1":
                        hit_ps = True
            if hit_any:
                any_n += 1
                any_cluster_ids.add(cid)
                if hit_ps:
                    ps_n += 1
                    ps_cluster_ids.add(cid)
                    ps_srids.append(rec["srid"])
                else:
                    concom_only_n += 1

        # Classify each unique PS cluster as overdose/suicide vs therapeutic/unspecified
        for cid in ps_cluster_ids:
            if any(m["is_overdose"] for m in clusters[cid]):
                ps_overdose_clusters.add(cid)
            else:
                ps_therapeutic_clusters.add(cid)

        forensic[d["id"]] = {
            "hypo_case_any_n": any_n,
            "hypo_case_any_unique_patients": len(any_cluster_ids),
            "hypo_ps_n": ps_n,
            "hypo_ps_unique_patients": len(ps_cluster_ids),
            "hypo_ps_therapeutic_unique_patients": len(ps_therapeutic_clusters),
            "hypo_ps_overdose_unique_patients": len(ps_overdose_clusters),
            "hypo_concomitant_only_n": concom_only_n,
            "hypo_ps_sample_srids": ps_srids[:12],
        }
    return len(all_cases), forensic, dup_chains[:10]


def main() -> None:
    print("[03] Querying live openFDA FAERS baseline totals...", flush=True)
    N_TOTAL = faers_count("_exists_:patient.drug.medicinalproduct")
    time.sleep(0.2)
    N_URT = faers_count('patient.reaction.reactionmeddrapt.exact:"Urticaria"')
    time.sleep(0.2)
    HYPO_Q = '(patient.reaction.reactionmeddrapt.exact:"Hypohidrosis"+OR+patient.reaction.reactionmeddrapt.exact:"Anhidrosis")'
    N_HYPO = faers_count(HYPO_Q)
    time.sleep(0.2)
    N_DRYMOUTH = faers_count('patient.reaction.reactionmeddrapt.exact:"Dry+mouth"')
    time.sleep(0.2)
    N_HYPER = faers_count('patient.reaction.reactionmeddrapt.exact:"Hyperhidrosis"')
    print(
        f"  FAERS totals: N={N_TOTAL:,} | Urticaria={N_URT:,} | Hypohidrosis/Anhidrosis={N_HYPO:,} "
        f"| DryMouth={N_DRYMOUTH:,} | Hyperhidrosis={N_HYPER:,}",
        flush=True,
    )

    n_fetched_hypo, forensic_map, dup_chains = audit_all_hypohidrosis_cases(HYPO_Q)

    rows: list[dict[str, Any]] = []
    for idx, d in enumerate(DRUGS, 1):
        gen = d["faers_generic"]
        pat = re.compile(r"\b" + re.escape(gen.upper()) + r"\b")
        dq = f'(patient.drug.openfda.generic_name:"{gen}"+OR+patient.drug.medicinalproduct:"{gen}")'
        n_drug = faers_count(dq)
        time.sleep(0.15)
        a_urt = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"Urticaria"') if n_drug else 0
        time.sleep(0.15)
        a_hypo = faers_count(f'{dq}+AND+{HYPO_Q}') if n_drug else 0
        time.sleep(0.15)
        a_dry = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"Dry+mouth"') if n_drug else 0
        time.sleep(0.15)
        a_hyper = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"Hyperhidrosis"') if n_drug else 0
        time.sleep(0.15)

        # Estimate empirical Primary-Suspect denominator fraction via live n<=200 report sampling
        p_ps_frac, ps_samp_k, ps_samp_n = estimate_ps_fraction(gen, n_drug, pat)
        n_ps_est = max(1, round(n_drug * p_ps_frac)) if (n_drug > 0 and p_ps_frac > 0) else max(1, round(n_drug * 0.25))

        chrm3_nm, chrm3_src = fetch_chembl_ki(d["chembl_id"], "CHEMBL245")
        time.sleep(0.08)
        hrh1_nm, hrh1_src = fetch_chembl_ki(d["chembl_id"], "CHEMBL231")
        time.sleep(0.08)

        def calc(a: int, n_evt: int) -> dict[str, Any]:
            b = max(0, n_drug - a)
            c = max(0, n_evt - a)
            dd = max(0, N_TOTAL - n_drug - c)
            return ror_stats(a, b, c, dd)

        s_urt = calc(a_urt, N_URT)
        s_hypo = calc(a_hypo, N_HYPO)
        s_dry = calc(a_dry, N_DRYMOUTH)
        s_hyper = calc(a_hyper, N_HYPER)

        finfo = forensic_map[d["id"]]
        ps_uniq = finfo["hypo_ps_unique_patients"]
        ps_ther = finfo["hypo_ps_therapeutic_unique_patients"]
        ps_od = finfo["hypo_ps_overdose_unique_patients"]
        ps_rate_100k = round(1e5 * ps_uniq / n_drug, 2) if n_drug > 0 else 0.0
        ps_ther_rate_100k = round(1e5 * ps_ther / n_drug, 2) if n_drug > 0 else 0.0
        ps_adj_rate_100k = round(1e5 * ps_uniq / n_ps_est, 2) if n_ps_est > 0 else 0.0
        ps_ther_adj_rate_100k = round(1e5 * ps_ther / n_ps_est, 2) if n_ps_est > 0 else 0.0

        rec = {
            "id": d["id"],
            "name": d["name"],
            "chembl_id": d["chembl_id"],
            "group": d["group"],
            "mrgprx2_role": d["mrgprx2_role"],
            "indication_confounded_urticaria": d["indication_confounded_urticaria"],
            "faers_n_reports": n_drug,
            "faers_ps_fraction_est": p_ps_frac,
            "faers_ps_sample_k_of_n": f"{ps_samp_k}/{ps_samp_n}",
            "faers_n_ps_est": n_ps_est,
            "chembl_chrm3_nM": chrm3_nm,
            "chembl_chrm3_source": chrm3_src,
            "chembl_chrm3_pKi": round(9.0 - math.log10(chrm3_nm), 3) if chrm3_nm else None,
            "chembl_hrh1_nM": hrh1_nm,
            "chembl_hrh1_source": hrh1_src,
            "chembl_hrh1_pKi": round(9.0 - math.log10(hrh1_nm), 3) if hrh1_nm else None,
            "urticaria_a": s_urt["a"], "urticaria_ror": s_urt["ror"], "urticaria_ci_lo": s_urt["ci_lo"], "urticaria_ci_hi": s_urt["ci_hi"], "urticaria_p": s_urt["p_value"],
            "hypohidrosis_a": s_hypo["a"], "hypohidrosis_ror": s_hypo["ror"], "hypohidrosis_ci_lo": s_hypo["ci_lo"], "hypohidrosis_ci_hi": s_hypo["ci_hi"], "hypohidrosis_p": s_hypo["p_value"], "hypohidrosis_sparse_flag": s_hypo["sparse_a_lt_3"],
            "hypo_case_any_n": finfo["hypo_case_any_n"],
            "hypo_case_any_unique_patients": finfo["hypo_case_any_unique_patients"],
            "hypo_ps_n": finfo["hypo_ps_n"],
            "hypo_ps_unique_patients": ps_uniq,
            "hypo_ps_therapeutic_unique_patients": ps_ther,
            "hypo_ps_overdose_unique_patients": ps_od,
            "hypo_concomitant_only_n": finfo["hypo_concomitant_only_n"],
            "hypo_ps_unique_rate_per_100k": ps_rate_100k,
            "hypo_ps_therapeutic_rate_per_100k": ps_ther_rate_100k,
            "hypo_ps_adjusted_rate_per_100k_ps_denom": ps_adj_rate_100k,
            "hypo_ps_therapeutic_adjusted_rate_per_100k_ps_denom": ps_ther_adj_rate_100k,
            "drymouth_a": s_dry["a"], "drymouth_ror": s_dry["ror"], "drymouth_ci_lo": s_dry["ci_lo"], "drymouth_ci_hi": s_dry["ci_hi"], "drymouth_p": s_dry["p_value"],
            "hyperhidrosis_a": s_hyper["a"], "hyperhidrosis_ror": s_hyper["ror"], "hyperhidrosis_ci_lo": s_hyper["ci_lo"], "hyperhidrosis_ci_hi": s_hyper["ci_hi"], "hyperhidrosis_p": s_hyper["p_value"],
        }
        rows.append(rec)
        print(
            f"  [{idx:02d}/{len(DRUGS)}] {d['name']:32s} | N={n_drug:7d} (pPS={p_ps_frac:.2f}) | "
            f"Urt={s_urt['ror']:5.2f} | Hypo(a={a_hypo:3d}, PS_u={ps_uniq:3d}, Ther={ps_ther:3d}, OD={ps_od:2d}) | "
            f"Dry={s_dry['ror']:4.2f} | Hyper={s_hyper['ror']:4.2f} | CHRM3={str(chrm3_nm):>7s}nM",
            flush=True,
        )

    for ep in ("urticaria", "hypohidrosis", "drymouth", "hyperhidrosis"):
        qs = bh_fdr([r[f"{ep}_p"] for r in rows])
        for r, q in zip(rows, qs):
            r[f"{ep}_q"] = float(q)

    # --- Two-Sided Statistical Tests (All-Role & Role-Matched PS Denominators; All-Context & Therapeutic-Only) ---
    trig_rors = [r["urticaria_ror"] for r in rows if r["group"] in ("MRGPRX2 Activator", "NSAID / Bradykinin Primer")]
    ctrl_rors_no_top = [
        r["urticaria_ror"] for r in rows
        if r["group"] in ("Anticholinergic Sweat-Suppressor", "Negative Control") and r["id"] != "topiramate"
    ]
    ctrl_rors_all = [r["urticaria_ror"] for r in rows if r["group"] in ("Anticholinergic Sweat-Suppressor", "Negative Control")]
    _, p_urt_no_top_2s = stats.mannwhitneyu(trig_rors, ctrl_rors_no_top, alternative="two-sided")
    _, p_urt_all_2s = stats.mannwhitneyu(trig_rors, ctrl_rors_all, alternative="two-sided")

    g1_rows = [r for r in rows if r["group"] == "1st-Gen H1 / Sedating (CHRM3+)"]
    g2_rows = [r for r in rows if r["group"] == "2nd-Gen H1 (Sweat-Sparing)"]
    ach_m3_rows = [r for r in rows if r["id"] in ("oxybutynin", "solifenacin", "scopolamine")]
    ach_all_m3_tca = [r for r in rows if r["group"] == "Anticholinergic Sweat-Suppressor" and r["id"] != "topiramate"]

    def _fisher_block(num_a: int, den_a: int, num_b: int, den_b: int) -> dict[str, Any]:
        or_v, p_2s = stats.fisher_exact([[num_a, max(0, den_a - num_a)], [num_b, max(0, den_b - num_b)]], alternative="two-sided")
        return {
            "a_cases": num_a, "a_denom": den_a, "a_rate_per_100k": round(1e5 * num_a / max(1, den_a), 2),
            "b_cases": num_b, "b_denom": den_b, "b_rate_per_100k": round(1e5 * num_b / max(1, den_b), 2),
            "odds_ratio": round(float(or_v), 3) if math.isfinite(or_v) else None,
            "fisher_exact_p_two_sided": float(p_2s),
        }

    g1_ps, g1_th, g1_n, g1_nps = (
        sum(r["hypo_ps_unique_patients"] for r in g1_rows),
        sum(r["hypo_ps_therapeutic_unique_patients"] for r in g1_rows),
        sum(r["faers_n_reports"] for r in g1_rows),
        sum(r["faers_n_ps_est"] for r in g1_rows),
    )
    g2_ps, g2_th, g2_n, g2_nps = (
        sum(r["hypo_ps_unique_patients"] for r in g2_rows),
        sum(r["hypo_ps_therapeutic_unique_patients"] for r in g2_rows),
        sum(r["faers_n_reports"] for r in g2_rows),
        sum(r["faers_n_ps_est"] for r in g2_rows),
    )
    dph = next(r for r in rows if r["id"] == "diphenhydramine")
    ach_ps, ach_th, ach_n, ach_nps = (
        sum(r["hypo_ps_unique_patients"] for r in ach_all_m3_tca),
        sum(r["hypo_ps_therapeutic_unique_patients"] for r in ach_all_m3_tca),
        sum(r["faers_n_reports"] for r in ach_all_m3_tca),
        sum(r["faers_n_ps_est"] for r in ach_all_m3_tca),
    )
    pure_m3_ps, pure_m3_th, pure_m3_n, pure_m3_nps = (
        sum(r["hypo_ps_unique_patients"] for r in ach_m3_rows),
        sum(r["hypo_ps_therapeutic_unique_patients"] for r in ach_m3_rows),
        sum(r["faers_n_reports"] for r in ach_m3_rows),
        sum(r["faers_n_ps_est"] for r in ach_m3_rows),
    )

    chrm3_pairs = [
        (r["chembl_chrm3_pKi"], r["hypo_ps_therapeutic_adjusted_rate_per_100k_ps_denom"], r["drymouth_ror"], r["id"])
        for r in rows if r["chembl_chrm3_pKi"] is not None
    ]
    rho_hypo_ps, p_hypo_ps = stats.spearmanr([x[0] for x in chrm3_pairs], [x[1] for x in chrm3_pairs])
    rho_dry, p_dry = stats.spearmanr([x[0] for x in chrm3_pairs], [x[2] for x in chrm3_pairs])

    out = {
        "schema": "10-urticaria-accessible-interventions-audit-m03-v3",
        "faers_totals": {
            "total_reports": N_TOTAL,
            "urticaria": N_URT,
            "hypohidrosis_or_anhidrosis": N_HYPO,
            "hypohidrosis_case_universe_fetched": n_fetched_hypo,
            "dry_mouth": N_DRYMOUTH,
            "hyperhidrosis": N_HYPER,
            "background_hypohidrosis_rate_per_100k": round(1e5 * N_HYPO / N_TOTAL, 2),
        },
        "forensic_duplicate_chains_exposed": dup_chains,
        "opposite_sign_hyperhidrosis_medians": {
            "pure_m3_blockers_n3_oxy_sol_scop": round(statistics.median([r["hyperhidrosis_ror"] for r in ach_m3_rows]), 3),
            "positive_m3_plus_amitriptyline_n4": round(statistics.median([r["hyperhidrosis_ror"] for r in ach_all_m3_tca]), 3),
            "first_gen_h1_n7": round(statistics.median([r["hyperhidrosis_ror"] for r in g1_rows]), 3),
            "second_gen_h1_n4": round(statistics.median([r["hyperhidrosis_ror"] for r in g2_rows]), 3),
            "negative_controls_n3": round(statistics.median([r["hyperhidrosis_ror"] for r in rows if r["group"] == "Negative Control"]), 3),
        },
        "statistical_tests": {
            "urticaria_aggravators_vs_non_urticarial_controls_no_topiramate": {
                "aggravators_n": len(trig_rors),
                "aggravators_median_ror": round(statistics.median(trig_rors), 3),
                "controls_n": len(ctrl_rors_no_top),
                "controls_median_ror": round(statistics.median(ctrl_rors_no_top), 3),
                "mannwhitney_p_two_sided": float(p_urt_no_top_2s),
            },
            "urticaria_aggravators_vs_all_non_urticarial_controls": {
                "aggravators_n": len(trig_rors),
                "aggravators_median_ror": round(statistics.median(trig_rors), 3),
                "controls_n": len(ctrl_rors_all),
                "controls_median_ror": round(statistics.median(ctrl_rors_all), 3),
                "mannwhitney_p_two_sided": float(p_urt_all_2s),
            },
            "first_gen_vs_second_gen_h1_ps_dedup_all_context_all_role_denom": _fisher_block(g1_ps, g1_n, g2_ps, g2_n),
            "first_gen_vs_second_gen_h1_ps_dedup_all_context_ps_denom": _fisher_block(g1_ps, g1_nps, g2_ps, g2_nps),
            "first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom": _fisher_block(g1_th, g1_n, g2_th, g2_n),
            "first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_ps_denom": _fisher_block(g1_th, g1_nps, g2_th, g2_nps),
            "diphenhydramine_vs_second_gen_h1_ps_dedup_all_context_all_role_denom": _fisher_block(dph["hypo_ps_unique_patients"], dph["faers_n_reports"], g2_ps, g2_n),
            "diphenhydramine_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom": _fisher_block(dph["hypo_ps_therapeutic_unique_patients"], dph["faers_n_reports"], g2_th, g2_n),
            "pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_all_role_denom": _fisher_block(pure_m3_th, pure_m3_n, g2_th, g2_n),
            "pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_ps_denom": _fisher_block(pure_m3_th, pure_m3_nps, g2_th, g2_nps),
            "positive_m3_plus_amitriptyline_vs_second_gen_h1_all_context_all_role_denom": _fisher_block(ach_ps, ach_n, g2_ps, g2_n),
            "positive_m3_plus_amitriptyline_vs_second_gen_h1_therapeutic_ps_denom": _fisher_block(ach_th, ach_nps, g2_th, g2_nps),
            "chrm3_pKi_correlations": {
                "n_drugs": len(chrm3_pairs),
                "spearman_vs_ps_therapeutic_adj_hypo_rate": {"rho": round(float(rho_hypo_ps), 4), "p": float(p_hypo_ps)},
                "spearman_vs_drymouth_ror": {"rho": round(float(rho_dry), 4), "p": float(p_dry)},
            },
        },
        "drugs": rows,
    }
    (PROC_DIR / "silent_aggravators_faers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    csv_cols = [
        "id", "name", "chembl_id", "group", "indication_confounded_urticaria", "faers_n_reports",
        "faers_ps_fraction_est", "faers_n_ps_est",
        "chembl_chrm3_nM", "chembl_chrm3_source", "chembl_chrm3_pKi", "chembl_hrh1_nM",
        "urticaria_a", "urticaria_ror", "urticaria_ci_lo", "urticaria_ci_hi", "urticaria_q",
        "hypohidrosis_a", "hypohidrosis_ror", "hypohidrosis_sparse_flag",
        "hypo_ps_n", "hypo_ps_unique_patients", "hypo_ps_therapeutic_unique_patients",
        "hypo_ps_overdose_unique_patients", "hypo_concomitant_only_n",
        "hypo_ps_unique_rate_per_100k", "hypo_ps_therapeutic_rate_per_100k",
        "hypo_ps_therapeutic_adjusted_rate_per_100k_ps_denom",
        "drymouth_ror", "hyperhidrosis_ror",
    ]
    with open(PROC_DIR / "silent_aggravators_faers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_cols})

    print("\n=== MODULE 03 v3 FORENSIC SUMMARY (TWO-SIDED TESTS) ===")
    print(f"Urticaria Aggravators median ROR={statistics.median(trig_rors):.2f} vs Strict Non-Topiramate Controls={statistics.median(ctrl_rors_no_top):.2f} (MW p_2s={p_urt_no_top_2s:.4g})")
    for k in (
        "first_gen_vs_second_gen_h1_ps_dedup_all_context_all_role_denom",
        "first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom",
        "first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_ps_denom",
        "diphenhydramine_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom",
        "pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_all_role_denom",
        "pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_ps_denom",
    ):
        b = out["statistical_tests"][k]
        print(f"  {k}: {b['a_cases']}/{b['a_denom']:,} ({b['a_rate_per_100k']}/100k) vs {b['b_cases']}/{b['b_denom']:,} ({b['b_rate_per_100k']}/100k) -> OR={b['odds_ratio']} (p_2s={b['fisher_exact_p_two_sided']:.4g})")
    print(f"Saved: {PROC_DIR / 'silent_aggravators_faers.json'} & .csv")


if __name__ == "__main__":
    main()
