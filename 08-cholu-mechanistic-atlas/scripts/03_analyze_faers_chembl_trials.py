#!/usr/bin/env python3
"""Module 03 — 21M-Report openFDA FAERS × ChEMBL Quantitative Receptor Pharmacology
("The Anticholinergic Sweat-Shutdown & Cholinergic Urticaria Paradox") + ClinicalTrials.gov v2 Audit.

Fast parallelized live-API pipeline testing across 59 approved/clinical drugs spanning 8 classes:
  1. Experimental human ChEMBL bioactivity (exact '=' Ki/IC50/Kb/EC50/AC50 AND '>' low-affinity
     censored bounds, e.g. >10,000 nM for clean 2nd-gen antihistamines!) across
     HRH1 (CHEMBL231), CHRM3 (CHEMBL245), BTK (CHEMBL5251), MRGPRX2 (CHEMBL2007625), ACHE (CHEMBL220).
  2. Live openFDA FAERS 2x2 Reporting Odds Ratios (ROR, 95% CI, Fisher p, BH-FDR) for:
       - Combined Eccrine Sweat Shutdown (ANHIDROSIS OR HYPOHIDROSIS)
       - ANHIDROSIS alone & HYPOHIDROSIS alone
       - URTICARIA CHOLINERGIC (all reports AND indication-filtered excluding urticaria/pruritus)
       - HYPERHIDROSIS (opposite-sign pharmacodynamic specificity control)
  3. Quantitative dose-response correlation testing whether human CHRM3 affinity (both exact '='
     only AND including '>' low-affinity censored drugs) predicts human sweat-shutdown ROR and
     non-indicated drug-induced CholU!
  4. Live ClinicalTrials.gov v2 catalog of Cholinergic Urticaria trials mapped to Axis A vs Axis B.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "HRH1": "CHEMBL231",
    "CHRM3": "CHEMBL245",
    "BTK": "CHEMBL5251",
    "MRGPRX2": "CHEMBL2007625",
    "ACHE": "CHEMBL220",
}
TARGET_ID_TO_NAME = {v: k for k, v in TARGETS.items()}

DRUG_PANEL: list[tuple[str, str, list[str], str]] = [
    # 2nd-gen H1 antihistamines
    ("Cetirizine", "H1_2nd_Gen", ["CETIRIZINE", "CETIRIZINE HYDROCHLORIDE"], "CETIRIZINE"),
    ("Levocetirizine", "H1_2nd_Gen", ["LEVOCETIRIZINE", "LEVOCETIRIZINE DIHYDROCHLORIDE"], "LEVOCETIRIZINE"),
    ("Fexofenadine", "H1_2nd_Gen", ["FEXOFENADINE", "FEXOFENADINE HYDROCHLORIDE"], "FEXOFENADINE"),
    ("Bilastine", "H1_2nd_Gen", ["BILASTINE"], "BILASTINE"),
    ("Loratadine", "H1_2nd_Gen", ["LORATADINE"], "LORATADINE"),
    ("Desloratadine", "H1_2nd_Gen", ["DESLORATADINE"], "DESLORATADINE"),
    ("Ebastine", "H1_2nd_Gen", ["EBASTINE"], "EBASTINE"),
    ("Rupatadine", "H1_2nd_Gen", ["RUPATADINE", "RUPATADINE FUMARATE"], "RUPATADINE"),
    ("Azelastine", "H1_2nd_Gen", ["AZELASTINE", "AZELASTINE HYDROCHLORIDE"], "AZELASTINE"),
    ("Ketotifen", "H1_2nd_Gen", ["KETOTIFEN", "KETOTIFEN FUMARATE"], "KETOTIFEN"),
    # 1st-gen H1 antihistamines
    ("Hydroxyzine", "H1_1st_Gen", ["HYDROXYZINE", "HYDROXYZINE HYDROCHLORIDE", "HYDROXYZINE PAMOATE"], "HYDROXYZINE"),
    ("Diphenhydramine", "H1_1st_Gen", ["DIPHENHYDRAMINE", "DIPHENHYDRAMINE HYDROCHLORIDE"], "DIPHENHYDRAMINE"),
    ("Chlorpheniramine", "H1_1st_Gen", ["CHLORPHENIRAMINE", "CHLORPHENIRAMINE MALEATE"], "CHLORPHENIRAMINE"),
    ("Cyproheptadine", "H1_1st_Gen", ["CYPROHEPTADINE", "CYPROHEPTADINE HYDROCHLORIDE"], "CYPROHEPTADINE"),
    ("Promethazine", "H1_1st_Gen", ["PROMETHAZINE", "PROMETHAZINE HYDROCHLORIDE"], "PROMETHAZINE"),
    ("Doxepin", "H1_1st_Gen", ["DOXEPIN", "DOXEPIN HYDROCHLORIDE"], "DOXEPIN"),
    # Muscarinic CHRM3 antagonists (positive control)
    ("Oxybutynin", "Muscarinic_Antag", ["OXYBUTYNIN", "OXYBUTYNIN CHLORIDE"], "OXYBUTYNIN"),
    ("Glycopyrrolate", "Muscarinic_Antag", ["GLYCOPYRROLATE", "GLYCOPYRRONIUM", "GLYCOPYRRONIUM BROMIDE"], "GLYCOPYRROLATE"),
    ("Scopolamine", "Muscarinic_Antag", ["SCOPOLAMINE", "SCOPOLAMINE HYDROBROMIDE"], "SCOPOLAMINE"),
    ("Solifenacin", "Muscarinic_Antag", ["SOLIFENACIN", "SOLIFENACIN SUCCINATE"], "SOLIFENACIN"),
    ("Tolterodine", "Muscarinic_Antag", ["TOLTERODINE", "TOLTERODINE TARTRATE"], "TOLTERODINE"),
    ("Trospium", "Muscarinic_Antag", ["TROSPIUM", "TROSPIUM CHLORIDE"], "TROSPIUM"),
    ("Atropine", "Muscarinic_Antag", ["ATROPINE", "ATROPINE SULFATE"], "ATROPINE"),
    ("Tiotropium", "Muscarinic_Antag", ["TIOTROPIUM", "TIOTROPIUM BROMIDE"], "TIOTROPIUM"),
    ("Benztropine", "Muscarinic_Antag", ["BENZTROPINE", "BENZTROPINE MESYLATE"], "BENZTROPINE"),
    ("Trihexyphenidyl", "Muscarinic_Antag", ["TRIHEXYPHENIDYL", "TRIHEXYPHENIDYL HYDROCHLORIDE"], "TRIHEXYPHENIDYL"),
    # Antipsychotics & Antidepressants (ZERO urticaria indication, wide CHRM3 affinity range!)
    ("Clozapine", "CNS_Psych", ["CLOZAPINE"], "CLOZAPINE"),
    ("Olanzapine", "CNS_Psych", ["OLANZAPINE"], "OLANZAPINE"),
    ("Amitriptyline", "CNS_Psych", ["AMITRIPTYLINE", "AMITRIPTYLINE HYDROCHLORIDE"], "AMITRIPTYLINE"),
    ("Nortriptyline", "CNS_Psych", ["NORTRIPTYLINE", "NORTRIPTYLINE HYDROCHLORIDE"], "NORTRIPTYLINE"),
    ("Imipramine", "CNS_Psych", ["IMIPRAMINE", "IMIPRAMINE HYDROCHLORIDE"], "IMIPRAMINE"),
    ("Clomipramine", "CNS_Psych", ["CLOMIPRAMINE", "CLOMIPRAMINE HYDROCHLORIDE"], "CLOMIPRAMINE"),
    ("Chlorpromazine", "CNS_Psych", ["CHLORPROMAZINE", "CHLORPROMAZINE HYDROCHLORIDE"], "CHLORPROMAZINE"),
    ("Quetiapine", "CNS_Psych", ["QUETIAPINE", "QUETIAPINE FUMARATE"], "QUETIAPINE"),
    ("Paroxetine", "CNS_Psych", ["PAROXETINE", "PAROXETINE HYDROCHLORIDE"], "PAROXETINE"),
    ("Haloperidol", "CNS_Psych", ["HALOPERIDOL", "HALOPERIDOL DECANOATE"], "HALOPERIDOL"),
    ("Risperidone", "CNS_Psych", ["RISPERIDONE"], "RISPERIDONE"),
    ("Aripiprazole", "CNS_Psych", ["ARIPIPRAZOLE"], "ARIPIPRAZOLE"),
    ("Sertraline", "CNS_Psych", ["SERTRALINE", "SERTRALINE HYDROCHLORIDE"], "SERTRALINE"),
    ("Fluoxetine", "CNS_Psych", ["FLUOXETINE", "FLUOXETINE HYDROCHLORIDE"], "FLUOXETINE"),
    ("Duloxetine", "CNS_Psych", ["DULOXETINE", "DULOXETINE HYDROCHLORIDE"], "DULOXETINE"),
    ("Venlafaxine", "CNS_Psych", ["VENLAFAXINE", "VENLAFAXINE HYDROCHLORIDE"], "VENLAFAXINE"),
    # Carbonic anhydrase inhibitors (non-CHRM3 eccrine CA2/CA12 positive mechanistic control!)
    ("Topiramate", "CAI_SweatBlock", ["TOPIRAMATE"], "TOPIRAMATE"),
    ("Zonisamide", "CAI_SweatBlock", ["ZONISAMIDE"], "ZONISAMIDE"),
    ("Acetazolamide", "CAI_SweatBlock", ["ACETAZOLAMIDE"], "ACETAZOLAMIDE"),
    # Cholinergic / Sudomotor agonists (opposite-direction negative control!)
    ("Pilocarpine", "Cholinergic_Agonist", ["PILOCARPINE", "PILOCARPINE HYDROCHLORIDE"], "PILOCARPINE"),
    ("Cevimeline", "Cholinergic_Agonist", ["CEVIMELINE", "CEVIMELINE HYDROCHLORIDE"], "CEVIMELINE"),
    ("Bethanechol", "Cholinergic_Agonist", ["BETHANECHOL", "BETHANECHOL CHLORIDE"], "BETHANECHOL"),
    ("Pyridostigmine", "Cholinergic_Agonist", ["PYRIDOSTIGMINE", "PYRIDOSTIGMINE BROMIDE"], "PYRIDOSTIGMINE"),
    # CholU / CSU Biologics, BTK inhibitors & Immunomodulators
    ("Omalizumab", "Urticaria_Immuno", ["OMALIZUMAB"], "OMALIZUMAB"),
    ("Dupilumab", "Urticaria_Immuno", ["DUPILUMAB"], "DUPILUMAB"),
    ("Cyclosporine", "Urticaria_Immuno", ["CYCLOSPORINE"], "CYCLOSPORINE"),
    ("Methotrexate", "Urticaria_Immuno", ["METHOTREXATE", "METHOTREXATE SODIUM"], "METHOTREXATE"),
    ("Mycophenolate", "Urticaria_Immuno", ["MYCOPHENOLATE MOFETIL", "MYCOPHENOLATE MOFETIL HYDROCHLORIDE"], "MYCOPHENOLATE MOFETIL"),
    ("Montelukast", "Urticaria_Immuno", ["MONTELUKAST", "MONTELUKAST SODIUM"], "MONTELUKAST"),
    ("Remibrutinib", "BTK_Inhibitor", ["REMIBRUTINIB"], "REMIBRUTINIB"),
    ("Rilzabrutinib", "BTK_Inhibitor", ["RILZABRUTINIB"], "RILZABRUTINIB"),
    ("Fenebrutinib", "BTK_Inhibitor", ["FENEBRUTINIB"], "FENEBRUTINIB"),
    ("Ibrutinib", "BTK_Inhibitor", ["IBRUTINIB"], "IBRUTINIB"),
]


def fetch_json(url: str, timeout: int = 25, retries: int = 3) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenScienceLab/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429:
                time.sleep(1.0 * (attempt + 1))
                continue
            if attempt == retries - 1:
                return None
            time.sleep(0.4)
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.4)
    return None


def fetch_one_drug_chembl(item: tuple[str, str, list[str], str]) -> dict[str, Any]:
    drug, dclass, _, cname = item
    q = urllib.parse.quote(cname)
    d = fetch_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact={q}&limit=5")
    if not d or not d.get("molecules"):
        d = fetch_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q={q}&limit=5")
    mol_id, smi = None, None
    if d and d.get("molecules"):
        chosen = d["molecules"][0]
        for m in d["molecules"]:
            if (m.get("pref_name") or "").upper() == cname.upper():
                chosen = m
                break
        mol_id = (chosen.get("molecule_hierarchy") or {}).get("parent_chembl_id") or chosen["molecule_chembl_id"]
        smi = (chosen.get("molecule_structures") or {}).get("canonical_smiles")
        if not smi and mol_id != chosen["molecule_chembl_id"]:
            pm = fetch_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{mol_id}.json")
            if pm:
                smi = (pm.get("molecule_structures") or {}).get("canonical_smiles")

    row: dict[str, Any] = {"drug": drug, "drug_class": dclass, "chembl_id": mol_id, "smiles": smi}
    for tname in TARGETS:
        row[f"{tname}_pchembl"] = None
        row[f"{tname}_nm"] = None
        row[f"{tname}_censored_low"] = False
        row[f"{tname}_n"] = 0

    if mol_id:
        tids = ",".join(TARGETS.values())
        # Single batched query across all 5 targets capturing BOTH exact '=' and '>' low-affinity bounds (incl. AC50!)
        url = (
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
            f"molecule_chembl_id={mol_id}&target_chembl_id__in={tids}"
            f"&standard_type__in=Ki,IC50,Kb,EC50,AC50&limit=500"
        )
        act = fetch_json(url)
        by_t_exact_primary: dict[str, list[tuple[float, float]]] = {t: [] for t in TARGETS}
        by_t_exact_ac50: dict[str, list[tuple[float, float]]] = {t: [] for t in TARGETS}
        by_t_cens: dict[str, list[float]] = {t: [] for t in TARGETS}
        for a in (act or {}).get("activities", []):
            tname = TARGET_ID_TO_NAME.get(a.get("target_chembl_id", ""))
            if not tname:
                continue
            stype = (a.get("standard_type") or "").strip()
            rel = (a.get("standard_relation") or "").strip()
            su = a.get("standard_units")
            sv = a.get("standard_value")
            pv = a.get("pchembl_value")
            if rel == "=":
                nm = float(sv) if (sv is not None and su == "nM" and float(sv) > 0) else None
                p = float(pv) if pv is not None else (9.0 - math.log10(nm) if nm is not None else None)
                if p is not None:
                    pair = (p, nm if nm is not None else 10.0 ** (9.0 - p))
                    if stype == "AC50":
                        by_t_exact_ac50[tname].append(pair)
                    else:
                        by_t_exact_primary[tname].append(pair)
            elif rel in (">", ">=") and sv is not None and su == "nM":
                try:
                    nm = float(sv)
                    if nm >= 1000.0:
                        by_t_cens[tname].append(nm)
                except ValueError:
                    pass

        for tname in TARGETS:
            # Strict pharmacological hierarchy: primary binding/functional Ki/IC50/Kb/EC50 supersedes qHTS AC50;
            # AC50 exact/censored bounds are used only when primary binding measurements are absent.
            chosen_exact = by_t_exact_primary[tname] or by_t_exact_ac50[tname]
            if chosen_exact:
                ps = [x[0] for x in chosen_exact]
                med_p = float(np.median(ps))
                row[f"{tname}_pchembl"] = round(med_p, 3)
                # Geometric median in nM derived directly from median pChEMBL so pChEMBL = 9 - log10(Ki_nM) holds exactly
                row[f"{tname}_nm"] = round(float(10.0 ** (9.0 - med_p)), 2)
                row[f"{tname}_n"] = len(ps)
            elif by_t_cens[tname]:
                max_nm = float(np.max(by_t_cens[tname]))
                # Conservative upper-bound pKi for '>' censored low-affinity measurement
                row[f"{tname}_pchembl"] = round(9.0 - math.log10(max_nm), 3)
                row[f"{tname}_nm"] = round(max_nm, 2)
                row[f"{tname}_censored_low"] = True
                row[f"{tname}_n"] = len(by_t_cens[tname])

    if row["HRH1_pchembl"] is not None and row["CHRM3_pchembl"] is not None:
        row["HRH1_minus_CHRM3_log10"] = round(row["HRH1_pchembl"] - row["CHRM3_pchembl"], 3)
    else:
        row["HRH1_minus_CHRM3_log10"] = None
    return row


def faers_count(search_query: str) -> int:
    url = "https://api.fda.gov/drug/event.json?search=" + urllib.parse.quote(search_query, safe=':+()"') + "&limit=1"
    d = fetch_json(url)
    if not d:
        return 0
    return int(d.get("meta", {}).get("results", {}).get("total", 0))


def calc_ror(a: int, b: int, c: int, d: int) -> tuple[float, float, float, float]:
    if a == 0:
        return 0.0, 0.0, 0.0, 1.0
    aa, bb, cc, dd = float(a), max(float(b), 0.5), max(float(c), 0.5), max(float(d), 0.5)
    ror = (aa * dd) / (bb * cc)
    se_log = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(ror) - 1.96 * se_log)
    ci_hi = math.exp(math.log(ror) + 1.96 * se_log)
    _, pval = stats.fisher_exact([[a, max(b, 0)], [max(c, 0), max(d, 0)]], alternative="two-sided")
    return round(ror, 3), round(ci_lo, 3), round(ci_hi, 3), float(pval)


def fetch_clinical_trials() -> dict[str, Any]:
    print("[3/3] Querying live ClinicalTrials.gov v2 Cholinergic Urticaria landscape (with exclusion screening)...", flush=True)
    url = "https://clinicaltrials.gov/api/v2/studies?query.cond=cholinergic+urticaria&pageSize=100"
    d = fetch_json(url) or {}
    studies = d.get("studies", [])
    rows = []
    excluded_rows = []
    for s in studies:
        ps = s.get("protocolSection", {})
        idm = ps.get("identificationModule", {})
        stm = ps.get("statusModule", {})
        des = ps.get("designModule", {})
        arms = ps.get("armsInterventionsModule", {})
        conds = [c.lower() for c in (ps.get("conditionsModule", {}).get("conditions", []) or [])]
        elig = (ps.get("eligibilityModule", {}).get("eligibilityCriteria", "") or "")
        elig_low = elig.lower()
        title = idm.get("briefTitle", "")
        nct = idm.get("nctId", "")

        # Guard against trials matched ONLY because 'cholinergic urticaria' appears in Exclusion Criteria (e.g. NCT01916967!)
        has_cholu_cond = any(("cholinergic" in c) or ("inducible" in c) for c in conds) or ("cholinergic" in title.lower())
        excl_part = elig_low.split("exclusion criteria", 1)[1] if "exclusion criteria" in elig_low else ""
        if (not has_cholu_cond) and ("cholinergic urticaria" in excl_part):
            excluded_rows.append({"nct_id": nct, "title": title, "reason": "Explicitly excludes cholinergic urticaria in eligibility criteria"})
            continue

        excludes_anhidrosis = ("anhidrosis" in elig_low) and ("must not be included" in elig_low or "exclu" in elig_low)
        study_type = des.get("studyType", "")
        primary_purpose = (des.get("designInfo") or {}).get("primaryPurpose", "")
        intervs = [iv.get("name", "") for iv in arms.get("interventions", [])]
        intervs_str = "; ".join(intervs)
        il = (intervs_str + " " + title).lower()
        if any(k in il for k in ["remibrutinib", "lou064", "fenebrutinib", "rilzabrutinib"]):
            axis = "Axis_A_BTK"
        elif any(k in il for k in ["omalizumab", "ligelizumab", "qge031"]):
            axis = "Axis_A_IgE"
        elif any(k in il for k in ["dupilumab"]):
            axis = "Axis_A_IL4R"
        elif any(k in il for k in ["cdx-0159", "barzolvolimab", "lirentelimab", "ep262", "evo756"]):
            axis = "Axis_B_MastCell_KIT_MRGPRX2"
        elif any(k in il for k in ["leo 152020", "desloratadine", "bilastine", "cetirizine", "danazol", "scopolamine"]):
            axis = "Downstream_Histamine_Other"
        else:
            axis = "Interventional_Diagnostic" if study_type == "INTERVENTIONAL" else "Observational_Diagnostic"
        rows.append({
            "nct_id": nct,
            "title": title,
            "study_type": study_type,
            "primary_purpose": primary_purpose,
            "status": stm.get("overallStatus", ""),
            "phases": ",".join(des.get("phases", [])),
            "enrollment": des.get("enrollmentInfo", {}).get("count"),
            "start_date": stm.get("startDateStruct", {}).get("date", ""),
            "interventions": intervs_str[:160],
            "excludes_anhidrosis": bool(excludes_anhidrosis),
            "mechanistic_axis": axis,
        })

    # Audit adjacent MRGPRX2 CIndU/CSU trials (EP262 & EVO756) to document exact translational landscape
    mrg_audit = []
    for nct_m in ["NCT06050928", "NCT06077773", "NCT06603220"]:
        ms = fetch_json(f"https://clinicaltrials.gov/api/v2/studies/{nct_m}")
        if ms and "protocolSection" in ms:
            ps = ms["protocolSection"]
            mrg_audit.append({
                "nct_id": nct_m,
                "title": ps.get("identificationModule", {}).get("briefTitle", ""),
                "status": ps.get("statusModule", {}).get("overallStatus", ""),
                "why_stopped": ps.get("statusModule", {}).get("whyStopped", ""),
                "conditions": ps.get("conditionsModule", {}).get("conditions", []),
                "phases": ps.get("designModule", {}).get("phases", []),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "clinicaltrials_cholu_landscape.csv", index=False)
    print(f"  Found {len(df)} valid CholU trials (excluded {len(excluded_rows)} false-match) | Axis: {df['mechanistic_axis'].value_counts().to_dict() if not df.empty else {}}", flush=True)
    return {
        "n_trials": int(len(df)),
        "excluded_false_matches": excluded_rows,
        "axis_counts": df["mechanistic_axis"].value_counts().to_dict() if not df.empty else {},
        "trials_excluding_anhidrosis": df[df["excludes_anhidrosis"]]["nct_id"].tolist() if not df.empty else [],
        "mrgprx2_adjacent_cindu_csu_audit": mrg_audit,
        "trials": rows,
    }


def main() -> None:
    print(f"[1/3] Parallel ChEMBL human receptor bioactivity fetch ({len(DRUG_PANEL)} drugs x 5 targets, Ki/IC50/Kb/EC50/AC50, exact '=' + '>' bounds)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        c_rows = list(ex.map(fetch_one_drug_chembl, DRUG_PANEL))
    cdf = pd.DataFrame(c_rows)
    cdf.to_csv(OUT / "chembl_59drug_receptor_panel.csv", index=False)
    n_chrm3_exact = int((cdf["CHRM3_pchembl"].notna() & (~cdf["CHRM3_censored_low"])).sum())
    n_chrm3_cens = int((cdf["CHRM3_pchembl"].notna() & (cdf["CHRM3_censored_low"])).sum())
    print(f"  ChEMBL done: {n_chrm3_exact} exact CHRM3 + {n_chrm3_cens} '>' censored low-affinity CHRM3 drugs!", flush=True)

    reuse_faers = "--reuse-faers" in sys.argv and (OUT / "faers_chembl_chrm3_audit.csv").exists() and (OUT / "module03_faers_chembl_summary.json").exists()
    if reuse_faers:
        print("\n[2/3] Reusing live openFDA FAERS counts fetched earlier in this session (--reuse-faers)...", flush=True)
        prev_m3 = json.loads((OUT / "module03_faers_chembl_summary.json").read_text())["faers_denominators"]
        n_total = int(prev_m3["total_reports"])
        n_total_clean = int(prev_m3["total_reports_indication_clean"])
        n_shut = int(prev_m3["sweat_shutdown_total"])
        n_anhid = int(prev_m3["anhidrosis_total"])
        n_hypoh = int(prev_m3["hypohidrosis_total"])
        n_cholu = int(prev_m3["cholu_total"])
        n_cholu_clean = int(prev_m3["cholu_indication_clean_total"])
        n_hyper = int(prev_m3["hyperhidrosis_total"])
        faers_cols = [
            "drug", "drug_class", "faers_n_total", "faers_n_clean",
            "a_sweat_shutdown", "a_anhidrosis", "a_hypohidrosis",
            "ror_sweat_shutdown", "ci_lo_shut", "ci_hi_shut", "p_shut",
            "a_cholu", "ror_cholu", "ci_lo_cholu", "ci_hi_cholu", "p_cholu",
            "a_cholu_ind_clean", "ror_cholu_clean", "ci_lo_clean", "ci_hi_clean", "p_cholu_clean",
            "a_hyperhidrosis", "ror_hyperhidrosis", "p_hyper", "fdr_shut", "fdr_cholu_clean",
        ]
        fdf = pd.read_csv(OUT / "faers_chembl_chrm3_audit.csv")[faers_cols]
    else:
        print("\n[2/3] Parallel openFDA FAERS (>21M reports) across 59 drugs x 5 sweat/CholU endpoints (matched clean denominators)...", flush=True)
        n_total = faers_count("receivedate:[20040101+TO+20261231]")
        n_anhid = faers_count('patient.reaction.reactionmeddrapt.exact:"ANHIDROSIS"')
        n_hypoh = faers_count('patient.reaction.reactionmeddrapt.exact:"HYPOHIDROSIS"')
        n_shut = faers_count('(patient.reaction.reactionmeddrapt.exact:"ANHIDROSIS"+OR+patient.reaction.reactionmeddrapt.exact:"HYPOHIDROSIS")')
        n_cholu = faers_count('patient.reaction.reactionmeddrapt.exact:"URTICARIA CHOLINERGIC"')
        n_hyper = faers_count('patient.reaction.reactionmeddrapt.exact:"HYPERHIDROSIS"')
        no_urt_filter = 'NOT+patient.drug.drugindication:URTICARIA+AND+NOT+patient.drug.drugindication:PRURITUS'
        n_total_clean = faers_count(f"receivedate:[20040101+TO+20261231]+AND+{no_urt_filter}")
        n_cholu_clean = faers_count(f'patient.reaction.reactionmeddrapt.exact:"URTICARIA CHOLINERGIC"+AND+{no_urt_filter}')
        print(f"  FAERS totals: N={n_total:,} (CleanN={n_total_clean:,}) | SweatShutdown={n_shut:,} (Anhid={n_anhid}, Hypoh={n_hypoh}) | CholU={n_cholu} (IndClean={n_cholu_clean}) | Hyperhid={n_hyper:,}", flush=True)

        def fetch_one_faers(item: tuple[str, str, list[str], str]) -> dict[str, Any]:
            drug, dclass, qterms, _ = item
            or_clause = "+OR+".join([f'patient.drug.openfda.generic_name.exact:"{t}"' for t in qterms])
            dq = f"({or_clause})"
            n_drug = faers_count(dq)
            if n_drug == 0:
                or_mp = "+OR+".join([f'patient.drug.medicinalproduct.exact:"{t}"' for t in qterms])
                dq = f"({or_mp})"
                n_drug = faers_count(dq)
            n_drug_clean = faers_count(f"{dq}+AND+{no_urt_filter}") if n_drug > 0 else 0
            a_shut = faers_count(f'{dq}+AND+(patient.reaction.reactionmeddrapt.exact:"ANHIDROSIS"+OR+patient.reaction.reactionmeddrapt.exact:"HYPOHIDROSIS")') if n_drug > 0 else 0
            a_anhid = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"ANHIDROSIS"') if a_shut > 0 else 0
            a_hypoh = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"HYPOHIDROSIS"') if a_shut > 0 else 0
            a_cholu = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"URTICARIA CHOLINERGIC"') if n_drug > 0 else 0
            a_cholu_clean = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"URTICARIA CHOLINERGIC"+AND+{no_urt_filter}') if a_cholu > 0 else 0
            a_hyper = faers_count(f'{dq}+AND+patient.reaction.reactionmeddrapt.exact:"HYPERHIDROSIS"') if n_drug > 0 else 0

            ror_shut, lo_shut, hi_shut, p_shut = calc_ror(a_shut, n_drug - a_shut, n_shut - a_shut, n_total - n_drug - n_shut + a_shut)
            ror_cholu, lo_cholu, hi_cholu, p_cholu = calc_ror(a_cholu, n_drug - a_cholu, n_cholu - a_cholu, n_total - n_drug - n_cholu + a_cholu)
            ror_clean, lo_clean, hi_clean, p_clean = calc_ror(a_cholu_clean, n_drug_clean - a_cholu_clean, n_cholu_clean - a_cholu_clean, n_total_clean - n_drug_clean - n_cholu_clean + a_cholu_clean)
            ror_hyper, lo_hyper, hi_hyper, p_hyper = calc_ror(a_hyper, n_drug - a_hyper, n_hyper - a_hyper, n_total - n_drug - n_hyper + a_hyper)
            return {
                "drug": drug, "drug_class": dclass, "faers_n_total": n_drug, "faers_n_clean": n_drug_clean,
                "a_sweat_shutdown": a_shut, "a_anhidrosis": a_anhid, "a_hypohidrosis": a_hypoh,
                "ror_sweat_shutdown": ror_shut, "ci_lo_shut": lo_shut, "ci_hi_shut": hi_shut, "p_shut": p_shut,
                "a_cholu": a_cholu, "ror_cholu": ror_cholu, "ci_lo_cholu": lo_cholu, "ci_hi_cholu": hi_cholu, "p_cholu": p_cholu,
                "a_cholu_ind_clean": a_cholu_clean, "ror_cholu_clean": ror_clean, "ci_lo_clean": lo_clean, "ci_hi_clean": hi_clean, "p_cholu_clean": p_clean,
                "a_hyperhidrosis": a_hyper, "ror_hyperhidrosis": ror_hyper, "p_hyper": p_hyper,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f_rows = list(ex.map(fetch_one_faers, DRUG_PANEL))

        fdf = pd.DataFrame(f_rows)
        fdf["fdr_shut"] = multipletests(fdf["p_shut"].values, method="fdr_bh")[1]
        fdf["fdr_cholu_clean"] = multipletests(fdf["p_cholu_clean"].values, method="fdr_bh")[1]
    merged = cdf.merge(fdf, on=["drug", "drug_class"], how="inner")
    merged.to_csv(OUT / "faers_chembl_chrm3_audit.csv", index=False)

    # Quantitative Dose-Response & Stratified Sensitivity Tests (transparent reporting of class confounding!)
    sub_all = merged[
        merged["CHRM3_pchembl"].notna()
        & (~merged["drug_class"].isin(["CAI_SweatBlock", "Cholinergic_Agonist", "Urticaria_Immuno", "BTK_Inhibitor"]))
        & (merged["faers_n_total"] >= 500)
    ].copy()
    sub_exact = sub_all[~sub_all["CHRM3_censored_low"]].copy()
    sub_all["log2_ror_shut"] = np.log2(sub_all["ror_sweat_shutdown"].values + 0.1)
    sub_exact["log2_ror_shut"] = np.log2(sub_exact["ror_sweat_shutdown"].values + 0.1)

    rho_all, p_all = stats.spearmanr(sub_all["CHRM3_pchembl"], sub_all["ror_sweat_shutdown"])
    r_all, pr_all = stats.pearsonr(sub_all["CHRM3_pchembl"], sub_all["log2_ror_shut"])
    rho_ex, p_ex = stats.spearmanr(sub_exact["CHRM3_pchembl"], sub_exact["ror_sweat_shutdown"])
    r_ex, pr_ex = stats.pearsonr(sub_exact["CHRM3_pchembl"], sub_exact["log2_ror_shut"])
    rho_hyp, p_hyp = stats.spearmanr(sub_all["CHRM3_pchembl"], sub_all["ror_hyperhidrosis"])

    sub_nonurt = sub_all[sub_all["drug_class"].isin(["CNS_Psych", "Muscarinic_Antag"])]
    rho_nonurt_shut, p_nonurt_shut = stats.spearmanr(sub_nonurt["CHRM3_pchembl"], sub_nonurt["ror_sweat_shutdown"])
    rho_cholu_c, p_cholu_c = stats.spearmanr(sub_nonurt["CHRM3_pchembl"], sub_nonurt["ror_cholu_clean"])

    # Stratified sensitivity excluding explicit Muscarinic_Antag (testing class confounding openly!)
    sub_nonmusc = sub_all[sub_all["drug_class"] != "Muscarinic_Antag"]
    rho_nonmusc, p_nonmusc = stats.spearmanr(sub_nonmusc["CHRM3_pchembl"], sub_nonmusc["ror_sweat_shutdown"])
    sub_cns = sub_all[sub_all["drug_class"] == "CNS_Psych"]
    rho_cns, p_cns = stats.spearmanr(sub_cns["CHRM3_pchembl"], sub_cns["ror_sweat_shutdown"])
    sub_h1 = sub_all[sub_all["drug_class"].isin(["H1_1st_Gen", "H1_2nd_Gen"])]
    rho_h1, p_h1 = stats.spearmanr(sub_h1["CHRM3_pchembl"], sub_h1["ror_sweat_shutdown"])

    h1_all = merged[merged["drug_class"].isin(["H1_1st_Gen", "H1_2nd_Gen"])].copy()
    h1_summary = h1_all[
        ["drug", "drug_class", "HRH1_pchembl", "CHRM3_pchembl", "CHRM3_nm", "CHRM3_censored_low", "HRH1_minus_CHRM3_log10", "faers_n_total", "a_sweat_shutdown", "ror_sweat_shutdown", "a_cholu"]
    ].sort_values("CHRM3_pchembl", ascending=False, na_position="last").to_dict("records")

    ct_res = fetch_clinical_trials()

    summary = {
        "faers_denominators": {
            "total_reports": n_total,
            "total_reports_indication_clean": n_total_clean,
            "sweat_shutdown_total": n_shut,
            "anhidrosis_total": n_anhid,
            "hypohidrosis_total": n_hypoh,
            "cholu_total": n_cholu,
            "cholu_indication_clean_total": n_cholu_clean,
            "hyperhidrosis_total": n_hyper,
        },
        "chrm3_dose_response_tests": {
            "n_drugs_all_incl_censored": int(len(sub_all)),
            "spearman_chrm3_vs_sweat_shutdown_all": round(float(rho_all), 4),
            "spearman_p_all": float(p_all),
            "pearson_chrm3_vs_log2_ror_all": round(float(r_all), 4),
            "pearson_p_all": float(pr_all),
            "n_drugs_exact_only": int(len(sub_exact)),
            "spearman_chrm3_vs_sweat_shutdown_exact": round(float(rho_ex), 4),
            "spearman_p_exact": float(p_ex),
            "pearson_chrm3_vs_log2_ror_exact": round(float(r_ex), 4),
            "pearson_p_exact": float(pr_ex),
            "non_urticaria_n": int(len(sub_nonurt)),
            "non_urticaria_chrm3_vs_sweat_shutdown_rho": round(float(rho_nonurt_shut), 4),
            "non_urticaria_chrm3_vs_sweat_shutdown_p": float(p_nonurt_shut),
            "non_muscarinic_sensitivity_n": int(len(sub_nonmusc)),
            "non_muscarinic_chrm3_vs_sweat_shutdown_rho": round(float(rho_nonmusc), 4),
            "non_muscarinic_chrm3_vs_sweat_shutdown_p": float(p_nonmusc),
            "within_cns_psych_n": int(len(sub_cns)),
            "within_cns_psych_rho": round(float(rho_cns), 4),
            "within_cns_psych_p": float(p_cns),
            "within_h1_n": int(len(sub_h1)),
            "within_h1_rho": round(float(rho_h1), 4),
            "within_h1_p": float(p_h1),
            "specificity_ctrl_chrm3_vs_hyperhidrosis_rho": round(float(rho_hyp), 4),
            "specificity_ctrl_hyperhidrosis_p": float(p_hyp),
            "non_urticaria_chrm3_vs_clean_cholu_rho": round(float(rho_cholu_c), 4),
            "non_urticaria_chrm3_vs_clean_cholu_p": float(p_cholu_c),
        },
        "top_sweat_shutdown_signals": merged[merged["a_sweat_shutdown"] >= 3].sort_values("ror_sweat_shutdown", ascending=False).head(18)[
            ["drug", "drug_class", "CHRM3_pchembl", "CHRM3_nm", "faers_n_total", "a_sweat_shutdown", "ror_sweat_shutdown", "ci_lo_shut", "ci_hi_shut", "fdr_shut"]
        ].to_dict("records"),
        "top_indication_clean_cholu_signals": merged[merged["a_cholu_ind_clean"] >= 2].sort_values("ror_cholu_clean", ascending=False).head(15)[
            ["drug", "drug_class", "CHRM3_pchembl", "faers_n_total", "faers_n_clean", "a_cholu_ind_clean", "ror_cholu_clean", "ci_lo_clean", "ci_hi_clean", "fdr_cholu_clean"]
        ].to_dict("records"),
        "h1_antihistamine_selectivity_audit": h1_summary,
        "clinical_trials": ct_res,
    }
    def sanitize_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            fv = float(obj)
            return None if (math.isnan(fv) or math.isinf(fv)) else fv
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    summary = sanitize_json(summary)
    (OUT / "module03_faers_chembl_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("\n=== MODULE 03 COMPLETE ===")
    print(json.dumps(summary["chrm3_dose_response_tests"], indent=2))
    print("\nTop 10 Sweat-Shutdown Signals:")
    for r in summary["top_sweat_shutdown_signals"][:10]:
        print(" ", r)
    print("\nTop Indication-Clean Drug-Induced CholU Signals:")
    for r in summary["top_indication_clean_cholu_signals"][:10]:
        print(" ", r)


if __name__ == "__main__":
    main()
