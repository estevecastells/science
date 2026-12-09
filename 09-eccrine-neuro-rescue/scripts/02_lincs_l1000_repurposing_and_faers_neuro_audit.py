#!/usr/bin/env python3
"""
Module 02 (09-eccrine-neuro-rescue):
1. Wet-Lab Perturbation Signature Reversal via SigCom LINCS API (l1000_mean_cp, l1000_xpr, l1000_oe):
   - Query A: Axis B1 Deep Eccrine Proteotoxic/ER Collapse (GSE305684 Within-Dark + Within-Clear)
   - Query B: Axis B2 Retention Hyperkeratosis / Poral Occlusion (GSE192832 Lamellar Ichthyosis)
   - Specificity Controls: CSU (GSE72540) + 5 random gene-set queries + explicit acute ER-toxin/cytotoxic filter
2. Expanded Real-World openFDA FAERS (21M+ reports) x 9-Target Ki-Prioritized ChEMBL x RDKit Topical/BBB Audit:
   - Sweat shutdown (ANHIDROSIS/HYPOHIDROSIS), Pro-sweat (HYPERHIDROSIS), Clean CholU,
     Clean Pruritus/Stinging/Paraesthesia, and Cardiac Muscarinic (BRADYCARDIA/AV BLOCK) endpoints
   - Exact geometric-median Ki/nM = 10^(9 - median(pChEMBL)) across CHRM3, CHRM2, HRH1, MRGPRX2,
     TRPV1, F2RL1 (PAR2), CACNA2D1, SCN10A (NaV1.8), CHRNA7
   - RDKit Potts-Guy dermal permeability (log Kp) & BBB-exclusion profiling

100% real public APIs (SigCom LINCS, openFDA FAERS, ChEMBL, PubChem). Zero personal data.
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
P2_OUT = ROOT.parent / "08-cholu-mechanistic-atlas" / "data" / "processed"

SIGCOM_META = "https://maayanlab.cloud/sigcom-lincs/metadata-api"
SIGCOM_DATA = "https://maayanlab.cloud/sigcom-lincs/data-api/api/v1"
FAERS_URL = "https://api.fda.gov/drug/event.json"
CHEMBL_URL = "https://www.ebi.ac.uk/chembl/api/data"

TARGETS = {
    "CHRM3": "CHEMBL245",
    "CHRM2": "CHEMBL211",
    "HRH1": "CHEMBL231",
    "MRGPRX2": "CHEMBL5849",
    "TRPV1": "CHEMBL4794",
    "F2RL1": "CHEMBL5963",
    "CACNA2D1": "CHEMBL1919",
    "SCN10A": "CHEMBL5451",
    "CHRNA7": "CHEMBL2492",
}

# Known acute ER toxins / proteasome poisons / cardiac glycosides / mitotic poisons / translation blockers
# that artificially induce compensatory UPR (XBP1/HSPA5) or pan-transcriptional shutdown in L1000
CYTOTOXIC_OR_ER_TOXIN_TOKENS = {
    "thapsigargin", "brefeldin-a", "tunicamycin", "fccp", "cccp", "oligomycin", "rotenone",
    "bortezomib", "mg-132", "carfilzomib", "ixazomib", "epoxomicin", "geldanamycin", "tanespimycin",
    "alvespimycin", "celastrol", "withaferin-a", "ouabain", "digoxin", "digitoxin", "strophanthidin",
    "proscillaridin", "convallatoxin", "emetine", "cycloheximide", "anisomycin", "puromycin",
    "homoharringtonine", "paclitaxel", "docetaxel", "vincristine", "vinblastine", "vinorelbine",
    "colchicine", "nocodazole", "camptothecin", "topotecan", "irinotecan", "doxorubicin",
    "daunorubicin", "epirubicin", "idarubicin", "mitoxantrone", "actinomycin-d", "dactinomycin",
    "triptolide", "flavopiridol", "alvocidib", "dinaciclib", "staurosporine", "vorinostat",
    "panobinostat", "romidepsin", "belinostat", "trichostatin-a", "menadione", "arsenic",
    "aflatoxin", "verrucarin", "parbendazole", "mebendazole", "albendazole", "podophyllotoxin",
    # Pro-apoptotic BH3 mimetics, withdrawn torsadogenic/hepatotoxic drugs, pesticides & solvents (Reviewer #2A/2B)
    "abt-737", "abt-263", "navitoclax", "lidoflazine", "cisapride", "phenacemide",
    "dimpylate", "diazinon", "isopropanol",
}


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def is_flagged_toxin(name: str) -> bool:
    s = str(name or "").strip().lower()
    if any(tok in s for tok in CYTOTOXIC_OR_ER_TOXIN_TOKENS):
        return True
    return False


_LINCS_UUID_CACHE: dict[str, str] = {}
_HTTP_SESS = requests.Session()


def req_with_retry(method: str, url: str, retries: int = 5, timeout: int = 45, **kwargs: Any) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = _HTTP_SESS.request(method, url, timeout=timeout, **kwargs)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Request failed after {retries} attempts: {url} ({last_err})")


def get_lincs_entity_uuids(genes: list[str]) -> dict[str, str]:
    missing = [g for g in dict.fromkeys(genes) if g not in _LINCS_UUID_CACHE]
    for i in range(0, len(missing), 150):
        chunk = missing[i:i + 150]
        r = req_with_retry(
            "GET",
            f"{SIGCOM_META}/entities",
            params={"filter": json.dumps({"where": {"meta.symbol": {"inq": chunk}}, "fields": ["id", "meta.symbol"]})},
            timeout=45,
        )
        for row in r.json():
            sym = row.get("meta", {}).get("symbol")
            if sym and sym not in _LINCS_UUID_CACHE:
                _LINCS_UUID_CACHE[sym] = row["id"]
    return {g: _LINCS_UUID_CACHE[g] for g in genes if g in _LINCS_UUID_CACHE}


def fetch_sig_metadata(uuids: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    uniq = list(dict.fromkeys(uuids))
    for i in range(0, len(uniq), 150):
        chunk = uniq[i:i + 150]
        r = req_with_retry(
            "POST",
            f"{SIGCOM_META}/signatures/find",
            json={"filter": {"where": {"id": {"inq": chunk}}}},
            timeout=45,
        )
        for m in r.json():
            out[m["id"]] = m.get("meta", {})
    return out


def query_sigcom_twosided(
    up_genes: list[str],
    down_genes: list[str],
    database: str = "l1000_mean_cp",
    limit: int = 200,
) -> pd.DataFrame:
    u_map = get_lincs_entity_uuids(up_genes + down_genes)
    up_ids = [u_map[g] for g in up_genes if g in u_map]
    dn_ids = [u_map[g] for g in down_genes if g in u_map]
    r = req_with_retry(
        "POST",
        f"{SIGCOM_DATA}/enrich/ranktwosided",
        json={"up_entities": up_ids, "down_entities": dn_ids, "limit": limit, "database": database},
        timeout=60,
    )
    res = r.json().get("results", [])
    if not res:
        return pd.DataFrame()
    meta = fetch_sig_metadata([x["uuid"] for x in res])
    rows = []
    for x in res:
        mm = meta.get(x["uuid"], {})
        pname = mm.get("pert_name") or mm.get("cmap_name") or mm.get("local_id") or ""
        rows.append({
            "database": database,
            "uuid": x["uuid"],
            "pert_name": str(pname),
            "cell_line": mm.get("cell_line"),
            "type": x.get("type"),
            "z_sum": round(float(x.get("z-sum", 0.0)), 4),
            "z_up": round(float(x.get("z-up", 0.0)), 4),
            "z_down": round(float(x.get("z-down", 0.0)), 4),
            "dir_up": int(x.get("direction-up", 0)),
            "dir_down": int(x.get("direction-down", 0)),
            "p_up": float(x.get("p-up", 1.0)),
            "p_down": float(x.get("p-down", 1.0)),
            "fdr_up": float(x.get("fdr-up", 1.0)),
            "fdr_down": float(x.get("fdr-down", 1.0)),
            "is_brd_unannotated": str(pname).startswith("BRD-"),
            "is_flagged_er_or_cytotoxin": is_flagged_toxin(str(pname)),
        })
    return pd.DataFrame(rows)


def run_lincs_repurposing() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("[1/3] Running SigCom LINCS L1000 Signature Reversal (Axis B1, Axis B2, CRISPR/OE, + CSU & Random Controls)...", flush=True)
    # Axis B1 signature from GSE305684 subtype-stratified DE (Paper #2 processed CSV)
    sub_de = pd.read_csv(P2_OUT / "gse305684_eccrine_subtype_stratified_de.csv")
    dark = sub_de[sub_de["subtype"] == "Dark_Secretory"]
    clear = sub_de[sub_de["subtype"] == "Clear_Secretory"]
    b1_up = sorted(set(
        dark[(dark["both_sig_concordant"]) & (dark["delta_log_pool"] > 0.25)]["gene"].tolist()
        + clear[(clear["both_sig_concordant"]) & (clear["delta_log_pool"] > 0.25)]["gene"].tolist()
    ))
    # Patient-concordant downregulated genes (strict concordant + secondary FDR<0.05 patient-concordant delta<-0.15 for power)
    b1_dn = sorted(set(
        dark[(dark["both_sig_concordant"]) & (dark["delta_log_pool"] < -0.25)]["gene"].tolist()
        + clear[(clear["both_sig_concordant"]) & (clear["delta_log_pool"] < -0.25)]["gene"].tolist()
        + dark[(dark["patient_concordant_log"]) & (dark["fdr_pool"] < 0.05) & (dark["delta_log_pool"] < -0.15)]["gene"].tolist()
        + clear[(clear["patient_concordant_log"]) & (clear["fdr_pool"] < 0.05) & (clear["delta_log_pool"] < -0.15)]["gene"].tolist()
    ))
    print(f"  Axis B1 query genes: {len(b1_up)} UP, {len(b1_dn)} DOWN (incl. XBP1={ 'XBP1' in b1_dn }, HSPA5={ 'HSPA5' in b1_dn })")

    # Axis B2 signature from GSE192832 Lamellar Ichthyosis top DEGs (Module 01)
    li_de = pd.read_csv(OUT / "gse192832_li_top400_de.csv")
    b2_up = li_de[li_de["log2fc_LI"] > 1.0].sort_values("log2fc_LI", ascending=False)["gene"].head(80).tolist()
    b2_dn = li_de[li_de["log2fc_LI"] < -1.0].sort_values("log2fc_LI", ascending=True)["gene"].head(80).tolist()
    print(f"  Axis B2 query genes (LI hyperkeratosis): {len(b2_up)} UP, {len(b2_dn)} DOWN")

    # Specificity control #1: Chronic Spontaneous Urticaria (CSU, GSE72540)
    csu_de = pd.read_csv(P2_OUT / "csu_meta_lesional_de.csv").dropna(subset=["csu_mean_lfc_ls_vs_ns"])
    csu_up = csu_de.sort_values("csu_mean_lfc_ls_vs_ns", ascending=False)["gene"].head(60).tolist()
    csu_dn = csu_de.sort_values("csu_mean_lfc_ls_vs_ns", ascending=True)["gene"].head(60).tolist()

    # Query SigCom LINCS
    b1_cp = query_sigcom_twosided(b1_up, b1_dn, "l1000_mean_cp", limit=250)
    b1_xpr = query_sigcom_twosided(b1_up, b1_dn, "l1000_xpr", limit=100)
    b1_oe = query_sigcom_twosided(b1_up, b1_dn, "l1000_oe", limit=100)
    b2_cp = query_sigcom_twosided(b2_up, b2_dn, "l1000_mean_cp", limit=250)
    b2_xpr = query_sigcom_twosided(b2_up, b2_dn, "l1000_xpr", limit=100)
    csu_cp = query_sigcom_twosided(csu_up, csu_dn, "l1000_mean_cp", limit=250)

    # Specificity control #2: genuinely size-matched random gene-set queries at identical limit=250
    # (5 x 64/61 from GSE305684 eccrine universe for Axis B1; 5 x 80/80 from bulk skin universe for Axis B2)
    rng_b1 = np.random.default_rng(123)
    universe_b1 = sorted(set(dark["gene"].dropna().astype(str).tolist()))
    rand_b1_counts: dict[str, int] = {}
    for _ in range(5):
        pick = rng_b1.choice(universe_b1, size=len(b1_up) + len(b1_dn), replace=False).tolist()
        rdf = query_sigcom_twosided(pick[:len(b1_up)], pick[len(b1_up):], "l1000_mean_cp", limit=250)
        for pn in rdf[rdf["type"] == "reversers"]["pert_name"].str.lower().unique():
            rand_b1_counts[pn] = rand_b1_counts.get(pn, 0) + 1

    rng_b2 = np.random.default_rng(456)
    universe_b2 = sorted(set(csu_de["gene"].dropna().astype(str).tolist()))
    rand_b2_counts: dict[str, int] = {}
    for _ in range(5):
        pick = rng_b2.choice(universe_b2, size=len(b2_up) + len(b2_dn), replace=False).tolist()
        rdf = query_sigcom_twosided(pick[:len(b2_up)], pick[len(b2_up):], "l1000_mean_cp", limit=250)
        for pn in rdf[rdf["type"] == "reversers"]["pert_name"].str.lower().unique():
            rand_b2_counts[pn] = rand_b2_counts.get(pn, 0) + 1

    csu_rev_set = set(csu_cp[csu_cp["type"] == "reversers"]["pert_name"].str.lower())
    b2_rev_set = set(b2_cp[b2_cp["type"] == "reversers"]["pert_name"].str.lower())
    b1_rev_set = set(b1_cp[b1_cp["type"] == "reversers"]["pert_name"].str.lower())

    b1_cp["random_hit_freq_of_5"] = b1_cp["pert_name"].str.lower().map(lambda x: rand_b1_counts.get(x, 0))
    b2_cp["random_hit_freq_of_5"] = b2_cp["pert_name"].str.lower().map(lambda x: rand_b2_counts.get(x, 0))
    for df_ in (b1_cp, b2_cp):
        df_["also_reverses_csu"] = df_["pert_name"].str.lower().isin(csu_rev_set)
    b1_cp["also_reverses_axis_b2"] = b1_cp["pert_name"].str.lower().isin(b2_rev_set)
    b2_cp["also_reverses_axis_b1"] = b2_cp["pert_name"].str.lower().isin(b1_rev_set)

    # Combine genetic CRISPR/OE table
    gen_df = pd.concat([
        b1_xpr.assign(query="Axis_B1_AIGA"),
        b1_oe.assign(query="Axis_B1_AIGA"),
        b2_xpr.assign(query="Axis_B2_LI_Hyperkeratosis"),
    ], ignore_index=True)

    # Compute exact overlap metrics and named non-toxin reversers
    b1_revs = b1_cp[b1_cp["type"] == "reversers"].copy()
    b1_clean_revs = b1_revs[(~b1_revs["is_brd_unannotated"]) & (~b1_revs["is_flagged_er_or_cytotoxin"]) & (b1_revs["random_hit_freq_of_5"] <= 1)]
    b2_revs = b2_cp[b2_cp["type"] == "reversers"].copy()
    b2_clean_revs = b2_revs[(~b2_revs["is_brd_unannotated"]) & (~b2_revs["is_flagged_er_or_cytotoxin"]) & (b2_revs["random_hit_freq_of_5"] <= 1)]

    # Check glucocorticoid clinical control & ER toxin artifact counts
    steroid_tokens = ("dexamethasone", "methylprednisolone", "prednisolone", "hydrocortisone", "triamcinolone", "betamethasone", "fluticasone", "budesonide", "clobetasol", "fluocinonide", "mometasone", "halcinonide", "cortisone")
    retinoid_tokens = ("tretinoin", "adapalene", "isotretinoin", "acitretin", "tazarotene", "alitretinoin", "bexarotene", "retinoic", "etretinate", "tamibarotene", "fenretinide")
    b1_steroids = b1_revs[b1_revs["pert_name"].str.lower().apply(lambda s: any(t in s for t in steroid_tokens))]["pert_name"].tolist()
    b2_steroids = b2_revs[b2_revs["pert_name"].str.lower().apply(lambda s: any(t in s for t in steroid_tokens))]["pert_name"].tolist()
    b2_retinoids = b2_revs[b2_revs["pert_name"].str.lower().apply(lambda s: any(t in s for t in retinoid_tokens))]["pert_name"].tolist()

    lincs_sum = {
        "axis_b1_query_counts": {"n_up": len(b1_up), "n_down": len(b1_dn), "up_sample": b1_up[:12], "down_genes": b1_dn},
        "axis_b2_query_counts": {"n_up": len(b2_up), "n_down": len(b2_dn), "up_sample": b2_up[:12], "down_sample": b2_dn[:12]},
        "random_control_protocol": {"b1_size": [len(b1_up), len(b1_dn)], "b2_size": [len(b2_up), len(b2_dn)], "n_draws_each": 5, "limit": 250},
        "axis_b1_n_reversers_returned": int(len(b1_revs)),
        "axis_b1_n_flagged_er_or_cytotoxins_in_top250": int(b1_revs["is_flagged_er_or_cytotoxin"].sum()),
        "axis_b2_n_flagged_er_or_cytotoxins_in_top250": int(b2_revs["is_flagged_er_or_cytotoxin"].sum()),
        "axis_b1_n_clean_named_reversers": int(len(b1_clean_revs)),
        "axis_b1_top15_clean_reversers": b1_clean_revs.head(15)[["pert_name", "z_sum", "z_up", "z_down", "also_reverses_csu", "also_reverses_axis_b2", "random_hit_freq_of_5"]].to_dict(orient="records"),
        "axis_b1_top10_mimickers": b1_cp[(b1_cp["type"] == "mimickers") & (~b1_cp["is_brd_unannotated"])].head(10)[["pert_name", "z_sum", "z_up", "z_down"]].to_dict(orient="records"),
        "axis_b1_glucocorticoid_reversers_in_top250": b1_steroids,
        "axis_b2_n_clean_named_reversers": int(len(b2_clean_revs)),
        "axis_b2_top15_clean_reversers": b2_clean_revs.head(15)[["pert_name", "z_sum", "z_up", "z_down", "also_reverses_csu", "also_reverses_axis_b1", "random_hit_freq_of_5"]].to_dict(orient="records"),
        "axis_b2_glucocorticoid_reversers_in_top250": b2_steroids,
        "axis_b2_retinoid_reversers_in_top250": b2_retinoids,
        "dual_b1_b2_clean_reversers": sorted(set(b1_clean_revs["pert_name"].str.lower()) & set(b2_clean_revs["pert_name"].str.lower())),
        "b1_vs_csu_reverser_overlap_n": int(len(b1_rev_set & csu_rev_set)),
        "b2_vs_csu_reverser_overlap_n": int(len(b2_rev_set & csu_rev_set)),
        "top_axis_b1_crispr_reversers": b1_xpr[(b1_xpr["type"] == "reversers") & (b1_xpr["pert_name"] != "None") & (b1_xpr["pert_name"] != "")].head(10)[["pert_name", "cell_line", "z_sum"]].to_dict(orient="records"),
        "top_axis_b2_crispr_reversers": b2_xpr[(b2_xpr["type"] == "reversers") & (b2_xpr["pert_name"] != "None") & (b2_xpr["pert_name"] != "")].head(10)[["pert_name", "cell_line", "z_sum"]].to_dict(orient="records"),
    }
    return b1_cp, b2_cp, gen_df, lincs_sum


# ----------------------------------------------------------------------
# Part 2B: openFDA FAERS + 9-Target Ki-Prioritized ChEMBL + RDKit Dermal/BBB
# ----------------------------------------------------------------------
def faers_count(search_q: str, retries: int = 3) -> int:
    for attempt in range(retries):
        try:
            r = requests.get(FAERS_URL, params={"search": search_q, "limit": 1}, timeout=25)
            if r.status_code == 404:
                return 0
            if r.status_code == 429:
                time.sleep(1.2 * (attempt + 1))
                continue
            r.raise_for_status()
            return int(r.json().get("meta", {}).get("results", {}).get("total", 0))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return 0


def calc_ror(a: int, b: int, c: int, d: int) -> tuple[float | None, float | None, float | None, float | None]:
    if a <= 0 or b <= 0 or c <= 0 or d <= 0:
        return (None, None, None, None)
    ror = (a * d) / (b * c)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(ror) - 1.96 * se)
    ci_hi = math.exp(math.log(ror) + 1.96 * se)
    _, pv = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return (round(ror, 3), round(ci_lo, 3), round(ci_hi, 3), float(pv))


def fetch_chembl_molecule(drug: str, query_name: str) -> tuple[str | None, str | None, str]:
    """Resolve ChEMBL ID and canonical_smiles (fallback to PubChem SMILES stereospecific key)."""
    try:
        r = requests.get(
            f"{CHEMBL_URL}/molecule.json",
            params={"pref_name__iexact": query_name, "limit": 5},
            timeout=25,
        )
        if r.status_code == 200:
            mols = r.json().get("molecules", [])
            # Prefer parent with molecule_structures
            for m in mols:
                st = m.get("molecule_structures") or {}
                if st.get("canonical_smiles"):
                    return m["molecule_chembl_id"], st["canonical_smiles"], "ChEMBL"
            if mols:
                return mols[0]["molecule_chembl_id"], None, "ChEMBL_biologic"
    except Exception:
        pass
    # Synonym search in ChEMBL
    try:
        r = requests.get(
            f"{CHEMBL_URL}/molecule.json",
            params={"molecule_synonyms__molecule_synonym__iexact": query_name, "limit": 5},
            timeout=25,
        )
        if r.status_code == 200:
            for m in r.json().get("molecules", []):
                st = m.get("molecule_structures") or {}
                if st.get("canonical_smiles"):
                    return m["molecule_chembl_id"], st["canonical_smiles"], "ChEMBL_syn"
    except Exception:
        pass
    # PubChem fallback with stereochemistry preserved (SMILES key first!)
    try:
        q = urllib.parse.quote(query_name)
        pc = requests.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/SMILES,IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON",
            timeout=20,
        ).json()
        props = pc["PropertyTable"]["Properties"][0]
        smi = props.get("SMILES") or props.get("IsomericSMILES") or props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
        return f"CID_{props['CID']}", smi, "PubChem_SMILES"
    except Exception:
        return None, None, "none"


def fetch_chembl_9targets_batched(chembl_id: str | None) -> dict[str, tuple[float | None, float | None, str]]:
    """Single batched ChEMBL call across all 9 targets; exact geometric median nM = 10^(9 - median(pChEMBL))."""
    res = {t: (None, None, "none") for t in TARGETS}
    if not chembl_id or not chembl_id.startswith("CHEMBL"):
        return res
    id_to_name = {v: k for k, v in TARGETS.items()}
    try:
        r = _HTTP_SESS.get(
            f"{CHEMBL_URL}/activity.json",
            params={
                "molecule_chembl_id": chembl_id,
                "target_chembl_id__in": ",".join(TARGETS.values()),
                "pchembl_value__isnull": "false",
                "standard_relation": "=",
                "limit": 500,
            },
            timeout=25,
        )
        if r.status_code != 200:
            return res
        by_t: dict[str, dict[str, list[float]]] = {t: {} for t in TARGETS}
        for a in r.json().get("activities", []):
            tname = id_to_name.get(a.get("target_chembl_id", ""))
            pv = a.get("pchembl_value")
            if tname and pv is not None:
                st = str(a.get("standard_type", "")).upper()
                by_t[tname].setdefault(st, []).append(float(pv))
        for tname in TARGETS:
            d = by_t[tname]
            if not d:
                continue
            chosen = False
            for pref in ("KI", "KD", "IC50", "KB", "EC50", "AC50"):
                if pref in d and d[pref]:
                    med_p = float(np.median(d[pref]))
                    res[tname] = (round(med_p, 3), round(10.0 ** (9.0 - med_p), 2), pref)
                    chosen = True
                    break
            if not chosen:
                all_p = [v for lst in d.values() for v in lst]
                med_p = float(np.median(all_p))
                res[tname] = (round(med_p, 3), round(10.0 ** (9.0 - med_p), 2), "OTHER")
    except Exception:
        pass
    return res


def rdkit_dermal_bbb_props(smiles: str | None) -> dict[str, Any]:
    if not smiles:
        return {"mw": None, "logp": None, "tpsa": None, "hbd": None, "hba": None, "rotb": None, "potts_guy_log_kp": None, "topical_viable": None, "neutral_potts_guy_pass": None, "ionizable_dermal_caveat": None, "bbb_excluded": None}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"mw": None, "logp": None, "tpsa": None, "hbd": None, "hba": None, "rotb": None, "potts_guy_log_kp": None, "topical_viable": None, "neutral_potts_guy_pass": None, "ionizable_dermal_caveat": None, "bbb_excluded": None}
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    log_kp = -2.72 + 0.71 * logp - 0.0061 * mw
    has_quat_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[#7+;H0;!$([#7+][O-])]"))
    has_cooh = mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]"))
    has_basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]"))
    is_zwitterion = bool(has_cooh and has_basic_n)
    ionizable_caveat = bool(has_quat_n or is_zwitterion or has_cooh)
    neutral_pg_pass = bool((mw <= 500.0) and (1.0 <= logp <= 4.5) and (tpsa <= 90.0) and (log_kp >= -3.2))
    topical = bool(neutral_pg_pass and (not ionizable_caveat))
    bbb_excl = (tpsa > 90.0) or (mw > 450.0) or (hbd >= 4)
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotb": rotb,
        "potts_guy_log_kp": round(log_kp, 3),
        "topical_viable": bool(topical),
        "neutral_potts_guy_pass": bool(neutral_pg_pass),
        "ionizable_dermal_caveat": bool(ionizable_caveat),
        "bbb_excluded": bool(bbb_excl),
    }


def run_faers_chembl_neuro_audit(lincs_b1: pd.DataFrame, lincs_b2: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[2/3] Auditing Axis B Neuro-Eccrine & Repurposing Panel across 21M openFDA FAERS x 9-Target ChEMBL x RDKit...", flush=True)
    curated_panel = [
        ("Pregabalin", "PREGABALIN", "Neurogenic_a2d"),
        ("Gabapentin", "GABAPENTIN", "Neurogenic_a2d"),
        ("Duloxetine", "DULOXETINE", "Neurogenic_SNRI"),
        ("Amitriptyline", "AMITRIPTYLINE", "Neurogenic_TCA"),
        ("Nortriptyline", "NORTRIPTYLINE", "Neurogenic_TCA"),
        ("Carbamazepine", "CARBAMAZEPINE", "Neurogenic_NaV"),
        ("Oxcarbazepine", "OXCARBAZEPINE", "Neurogenic_NaV"),
        ("Lidocaine", "LIDOCAINE", "Neurogenic_NaV_Topical"),
        ("Capsaicin", "CAPSAICIN", "Neurogenic_TRPV1_Topical"),
        ("Pramoxine", "PRAMOXINE", "Neurogenic_Topical"),
        ("Naltrexone", "NALTREXONE", "Neurogenic_Opioid"),
        ("Butorphanol", "BUTORPHANOL", "Neurogenic_Opioid"),
        ("Difelikefalin", "DIFELIKEFALIN", "Neurogenic_KOR"),
        ("Mirtazapine", "MIRTAZAPINE", "Neurogenic_Central"),
        ("Dupilumab", "DUPILUMAB", "Biologic_IL4R"),
        ("Nemolizumab", "NEMOLIZUMAB", "Biologic_IL31RA"),
        ("Omalizumab", "OMALIZUMAB", "Biologic_IgE"),
        ("Baricitinib", "BARICITINIB", "JAK_Inhibitor"),
        ("Upadacitinib", "UPADACITINIB", "JAK_Inhibitor"),
        ("Abrocitinib", "ABROCITINIB", "JAK_Inhibitor"),
        ("Ruxolitinib", "RUXOLITINIB", "JAK_Inhibitor"),
        ("Tofacitinib", "TOFACITINIB", "JAK_Inhibitor"),
        ("Apremilast", "APREMILAST", "PDE4_Inhibitor"),
        ("Cyclosporine", "CYCLOSPORINE", "Calcineurin_Inhibitor"),
        ("Methotrexate", "METHOTREXATE", "Antimetabolite"),
        ("Pilocarpine", "PILOCARPINE", "ProSudomotor_Muscarinic"),
        ("Cevimeline", "CEVIMELINE", "ProSudomotor_Muscarinic"),
        ("Bethanechol", "BETHANECHOL", "ProSudomotor_Muscarinic"),
        ("Pyridostigmine", "PYRIDOSTIGMINE", "ProSudomotor_AChEI"),
        ("Donepezil", "DONEPEZIL", "ProSudomotor_AChEI"),
        ("Rivastigmine", "RIVASTIGMINE", "ProSudomotor_AChEI"),
        ("Memantine", "MEMANTINE", "Dementia_ActiveComparator_Ctrl"),
        ("Adapalene", "ADAPALENE", "AxisB2_Retinoid"),
        ("Tretinoin", "TRETINOIN", "AxisB2_Retinoid"),
        ("Tazarotene", "TAZAROTENE", "AxisB2_Retinoid"),
        ("Isotretinoin", "ISOTRETINOIN", "AxisB2_Retinoid"),
        ("Acitretin", "ACITRETIN", "AxisB2_Retinoid"),
        ("Salicylic acid", "SALICYLIC ACID", "AxisB2_Keratolytic"),
        ("Urea", "UREA", "AxisB2_Keratolytic"),
        ("Methylprednisolone", "METHYLPREDNISOLONE", "Steroid_Pulse_Anchor"),
        ("Dexamethasone", "DEXAMETHASONE", "Steroid_Pulse_Anchor"),
        ("Prednisolone", "PREDNISOLONE", "Steroid_Pulse_Anchor"),
        ("Triamcinolone", "TRIAMCINOLONE", "Steroid_Pulse_Anchor"),
        ("Bilastine", "BILASTINE", "H1_2ndGen_Clean"),
        ("Cetirizine", "CETIRIZINE", "H1_2ndGen_Clean"),
        ("Fexofenadine", "FEXOFENADINE", "H1_2ndGen_Clean"),
        ("Ebastine", "EBASTINE", "H1_2ndGen_Clean"),
        ("Desloratadine", "DESLORATADINE", "H1_2ndGen_Clean"),
        ("Diphenhydramine", "DIPHENHYDRAMINE", "H1_1stGen_Antichol"),
        ("Hydroxyzine", "HYDROXYZINE", "H1_1stGen_Antichol"),
        ("Cyproheptadine", "CYPROHEPTADINE", "H1_1stGen_Antichol"),
        ("Promethazine", "PROMETHAZINE", "H1_1stGen_Antichol"),
        ("Olanzapine", "OLANZAPINE", "CNS_Antichol_Anchor"),
        ("Clozapine", "CLOZAPINE", "CNS_Antichol_Anchor"),
        ("Glycopyrrolate", "GLYCOPYRROLATE", "Muscarinic_Antagonist"),
        ("Oxybutynin", "OXYBUTYNIN", "Muscarinic_Antagonist"),
        ("Topiramate", "TOPIRAMATE", "CA2_12_SweatShutdown"),
        ("Atropine", "ATROPINE", "Muscarinic_Antagonist"),
    ]

    clin_lib_p = ROOT.parent / "06-mrgprx2-virtual-screen" / "data" / "curated" / "clinical_drug_library.csv"
    clin_names: set[str] = set()
    if clin_lib_p.exists():
        clib = pd.read_csv(clin_lib_p)
        clin_names = {str(x).strip().lower() for x in clib["pref_name"].dropna()}
    seen_lower = {d[0].lower() for d in curated_panel}
    lincs_additions = []
    for label, ldf in [("LINCS_AxisB1_Reverser", lincs_b1), ("LINCS_AxisB2_Reverser", lincs_b2)]:
        clean = ldf[(ldf["type"] == "reversers") & (~ldf["is_brd_unannotated"]) & (~ldf["is_flagged_er_or_cytotoxin"]) & (ldf["random_hit_freq_of_5"] <= 1)]
        added = 0
        for _, row in clean.iterrows():
            nm = str(row["pert_name"]).strip()
            nml = nm.lower()
            if not nm or nml in seen_lower:
                continue
            if clin_names and (nml not in clin_names):
                continue
            seen_lower.add(nml)
            lincs_additions.append((nm.title(), nm.upper(), label))
            added += 1
            if added >= 6:
                break
    full_panel = curated_panel + lincs_additions
    print(f"  Total audited drugs: {len(full_panel)} (incl. {len(lincs_additions)} FDA/clinical LINCS reversers: {[x[0] for x in lincs_additions]})", flush=True)

    # Exact openFDA FAERS 21M+ denominators (verified MedDRA PT: "URTICARIA CHOLINERGIC"!; BASE_Q applied consistently)
    BASE_Q = "receivedate:[20040101 TO 20261231]"
    Q_SWEAT_DOWN = '(patient.reaction.reactionmeddrapt.exact:"ANHIDROSIS" OR patient.reaction.reactionmeddrapt.exact:"HYPOHIDROSIS")'
    Q_PRO_SWEAT = 'patient.reaction.reactionmeddrapt.exact:"HYPERHIDROSIS"'
    Q_CHOLU = 'patient.reaction.reactionmeddrapt.exact:"URTICARIA CHOLINERGIC"'
    Q_NO_URT_IND = 'NOT patient.drug.drugindication:URTICARIA AND NOT patient.drug.drugindication:PRURITUS'
    Q_STING = '(patient.reaction.reactionmeddrapt.exact:"SKIN BURNING SENSATION" OR patient.reaction.reactionmeddrapt.exact:"PRURITUS" OR patient.reaction.reactionmeddrapt.exact:"PARAESTHESIA")'
    Q_NO_DERM_IND = 'NOT patient.drug.drugindication:PRURITUS AND NOT patient.drug.drugindication:URTICARIA AND NOT patient.drug.drugindication:DERMATITIS AND NOT patient.drug.drugindication:PSORIASIS'
    Q_CARDIAC = '(patient.reaction.reactionmeddrapt.exact:"BRADYCARDIA" OR patient.reaction.reactionmeddrapt.exact:"SINUS BRADYCARDIA" OR patient.reaction.reactionmeddrapt.exact:"ATRIOVENTRICULAR BLOCK")'

    N_TOTAL = faers_count(BASE_Q)
    N_SWEAT_DOWN = faers_count(f"{BASE_Q} AND {Q_SWEAT_DOWN}")
    N_PRO_SWEAT = faers_count(f"{BASE_Q} AND {Q_PRO_SWEAT}")
    N_CLEAN_BASE = faers_count(f"{BASE_Q} AND {Q_NO_URT_IND}")
    N_CHOLU_CLEAN = faers_count(f"{BASE_Q} AND {Q_CHOLU} AND {Q_NO_URT_IND}")
    N_DERM_CLEAN_BASE = faers_count(f"{BASE_Q} AND {Q_NO_DERM_IND}")
    N_STING_CLEAN = faers_count(f"{BASE_Q} AND {Q_STING} AND {Q_NO_DERM_IND}")
    N_CARDIAC = faers_count(f"{BASE_Q} AND {Q_CARDIAC}")
    print(f"  FAERS totals: N={N_TOTAL:,} | sweat_down={N_SWEAT_DOWN:,} | pro_sweat={N_PRO_SWEAT:,} | cholu_clean={N_CHOLU_CLEAN:,} | sting_clean={N_STING_CLEAN:,} | cardiac={N_CARDIAC:,}", flush=True)

    def audit_one(item: tuple[str, str, str]) -> dict[str, Any]:
        drug, fda_name, dclass = item
        dq_raw = f'patient.drug.openfda.generic_name:"{fda_name}"'
        dq = f"{BASE_Q} AND {dq_raw}"
        n_drug = faers_count(dq)
        if n_drug < 50:
            dq_mp = f'{BASE_Q} AND patient.drug.medicinalproduct:"{fda_name}"'
            n_mp = faers_count(dq_mp)
            if n_mp > n_drug:
                dq = dq_mp
                n_drug = n_mp

        n_sd = faers_count(f'{dq} AND {Q_SWEAT_DOWN}') if n_drug > 0 else 0
        n_ps = faers_count(f'{dq} AND {Q_PRO_SWEAT}') if n_drug > 0 else 0
        n_clean_d = faers_count(f'{dq} AND {Q_NO_URT_IND}') if n_drug > 0 else 0
        n_cu = faers_count(f'{dq} AND {Q_CHOLU} AND {Q_NO_URT_IND}') if n_clean_d > 0 else 0
        n_dclean_d = faers_count(f'{dq} AND {Q_NO_DERM_IND}') if n_drug > 0 else 0
        n_st = faers_count(f'{dq} AND {Q_STING} AND {Q_NO_DERM_IND}') if n_dclean_d > 0 else 0
        n_card = faers_count(f'{dq} AND {Q_CARDIAC}') if n_drug > 0 else 0

        sd_ror, sd_lo, sd_hi, sd_p = calc_ror(n_sd, n_drug - n_sd, N_SWEAT_DOWN - n_sd, N_TOTAL - n_drug - (N_SWEAT_DOWN - n_sd))
        ps_ror, ps_lo, ps_hi, ps_p = calc_ror(n_ps, n_drug - n_ps, N_PRO_SWEAT - n_ps, N_TOTAL - n_drug - (N_PRO_SWEAT - n_ps))
        cu_ror, cu_lo, cu_hi, cu_p = calc_ror(n_cu, n_clean_d - n_cu, N_CHOLU_CLEAN - n_cu, N_CLEAN_BASE - n_clean_d - (N_CHOLU_CLEAN - n_cu))
        st_ror, st_lo, st_hi, st_p = calc_ror(n_st, n_dclean_d - n_st, N_STING_CLEAN - n_st, N_DERM_CLEAN_BASE - n_dclean_d - (N_STING_CLEAN - n_st))
        ca_ror, ca_lo, ca_hi, ca_p = calc_ror(n_card, n_drug - n_card, N_CARDIAC - n_card, N_TOTAL - n_drug - (N_CARDIAC - n_card))

        cid, smi, smi_src = fetch_chembl_molecule(drug, drug)
        props = rdkit_dermal_bbb_props(smi)
        t_res = fetch_chembl_9targets_batched(cid)
        row: dict[str, Any] = {
            "drug": drug,
            "drug_class": dclass,
            "chembl_id": cid,
            "smiles_source": smi_src,
            "smiles": smi,
            "faers_total": n_drug,
            "n_sweat_shutdown": n_sd,
            "ror_sweat_shutdown": sd_ror,
            "ror_sweat_shutdown_ci_lo": sd_lo,
            "ror_sweat_shutdown_ci_hi": sd_hi,
            "p_sweat_shutdown": sd_p,
            "n_pro_sweat": n_ps,
            "ror_pro_sweat": ps_ror,
            "p_pro_sweat": ps_p,
            "n_cholu_clean": n_cu,
            "ror_cholu_clean": cu_ror,
            "p_cholu_clean": cu_p,
            "n_stinging_pruritus_clean": n_st,
            "ror_stinging_pruritus_clean": st_ror,
            "p_stinging_pruritus_clean": st_p,
            "n_cardiac_brady_avb": n_card,
            "ror_cardiac_brady_avb": ca_ror,
            "ror_cardiac_ci_lo": ca_lo,
            "ror_cardiac_ci_hi": ca_hi,
            "p_cardiac_brady_avb": ca_p,
        }
        row.update(props)
        for tname in TARGETS:
            pmed, nm, dtype = t_res[tname]
            row[f"pchembl_{tname}"] = pmed
            row[f"nm_{tname}"] = nm
            row[f"type_{tname}"] = dtype
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(audit_one, item) for item in full_panel]
        for idx_done, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx_done % 10 == 0 or idx_done == len(full_panel):
                print(f"  [FAERS+ChEMBL] {idx_done}/{len(full_panel)} drugs audited", flush=True)

    order_map = {d[0]: i for i, d in enumerate(full_panel)}
    df = pd.DataFrame(rows).sort_values("drug", key=lambda s: s.map(order_map)).reset_index(drop=True)

    # Quantitative muscarinic selectivity & cardiac liability audit
    neuro = df[df["drug_class"].str.startswith("Neurogenic_")]
    ret = df[df["drug_class"] == "AxisB2_Retinoid"]

    # Check CHRM2 affinity vs cardiac bradycardia ROR (all drugs & excluding cardiac-indication Atropine/Lidocaine)
    chrm2_sub = df.dropna(subset=["pchembl_CHRM2", "ror_cardiac_brady_avb"])
    chrm2_noncard = chrm2_sub[~chrm2_sub["drug"].isin(["Atropine", "Lidocaine"])]
    chrm2_corr = None
    if len(chrm2_sub) >= 8:
        r2, p2 = stats.spearmanr(chrm2_sub["pchembl_CHRM2"], chrm2_sub["ror_cardiac_brady_avb"])
        r2_nc, p2_nc = stats.spearmanr(chrm2_noncard["pchembl_CHRM2"], chrm2_noncard["ror_cardiac_brady_avb"])
        chrm2_corr = {
            "n_all": int(len(chrm2_sub)),
            "spearman_rho_all": round(float(r2), 4),
            "p_all": float(p2),
            "n_excl_cardiac_ind": int(len(chrm2_noncard)),
            "spearman_rho_excl_cardiac_ind": round(float(r2_nc), 4),
            "p_excl_cardiac_ind": float(p2_nc),
        }

    # Active-comparator Alzheimer's dementia cardiac bradycardia audit (Donepezil/Rivastigmine vs Memantine)
    # Include BOTH marginal counts and mutually-exclusive queries excluding co-prescribed dual-therapy reports!
    f_idx = df.set_index("drug")
    mem_card = float(f_idx.loc["Memantine", "ror_cardiac_brady_avb"]) if "Memantine" in f_idx.index and pd.notna(f_idx.loc["Memantine", "ror_cardiac_brady_avb"]) else None
    dementia_ac = {}
    if mem_card:
        q_mem = 'patient.drug.openfda.generic_name:"MEMANTINE"'
        for d in ("Donepezil", "Rivastigmine", "Memantine"):
            r_d = f_idx.loc[d]
            a_d = int(r_d["n_cardiac_brady_avb"])
            b_d = int(r_d["faers_total"]) - a_d
            a_m = int(f_idx.loc["Memantine", "n_cardiac_brady_avb"])
            b_m = int(f_idx.loc["Memantine", "faers_total"]) - a_m
            ac_ror, ac_lo, ac_hi, ac_p = calc_ror(a_d, b_d, a_m, b_m) if d != "Memantine" else (1.0, 1.0, 1.0, 1.0)
            entry = {
                "faers_total": int(r_d["faers_total"]),
                "n_cardiac_brady_avb": a_d,
                "raw_cardiac_ror": float(r_d["ror_cardiac_brady_avb"]),
                "ror_vs_memantine_active_comparator": ac_ror,
                "ci_vs_memantine": [ac_lo, ac_hi],
                "p_vs_memantine": ac_p,
            }
            if d != "Memantine":
                q_d = f'patient.drug.openfda.generic_name:"{d.upper()}"'
                n_d_excl = faers_count(f"{BASE_Q} AND {q_d} AND NOT {q_mem}")
                a_d_excl = faers_count(f"{BASE_Q} AND {q_d} AND NOT {q_mem} AND {Q_CARDIAC}")
                n_m_excl = faers_count(f"{BASE_Q} AND {q_mem} AND NOT {q_d}")
                a_m_excl = faers_count(f"{BASE_Q} AND {q_mem} AND NOT {q_d} AND {Q_CARDIAC}")
                n_coprescr = faers_count(f"{BASE_Q} AND {q_d} AND {q_mem}")
                me_ror, me_lo, me_hi, me_p = calc_ror(a_d_excl, n_d_excl - a_d_excl, a_m_excl, n_m_excl - a_m_excl)
                entry.update({
                    "n_co_prescribed_with_memantine": n_coprescr,
                    "faers_total_excl_memantine": n_d_excl,
                    "n_cardiac_excl_memantine": a_d_excl,
                    "memantine_total_excl_comparator": n_m_excl,
                    "memantine_cardiac_excl_comparator": a_m_excl,
                    "ror_vs_memantine_mutually_exclusive": me_ror,
                    "ci_vs_memantine_mutually_exclusive": [me_lo, me_hi],
                    "p_vs_memantine_mutually_exclusive": me_p,
                })
            dementia_ac[d] = entry

    faers_sum = {
        "n_drugs_audited": int(len(df)),
        "faers_denominators": {
            "total_reports": N_TOTAL,
            "sweat_shutdown": N_SWEAT_DOWN,
            "pro_sweat_hyperhidrosis": N_PRO_SWEAT,
            "cholu_clean": N_CHOLU_CLEAN,
            "stinging_pruritus_clean": N_STING_CLEAN,
            "cardiac_brady_avb": N_CARDIAC,
        },
        "dementia_active_comparator_cardiac_audit": dementia_ac,
        "pro_sudomotor_tradeoff_table": df[df["drug_class"].isin(["ProSudomotor_Muscarinic", "ProSudomotor_AChEI", "Dementia_ActiveComparator_Ctrl"])][
            ["drug", "drug_class", "faers_total", "ror_pro_sweat", "ror_cardiac_brady_avb", "ror_sweat_shutdown", "nm_CHRM3", "type_CHRM3", "nm_CHRM2", "type_CHRM2"]
        ].to_dict(orient="records"),
        "neurogenic_modulators_summary": neuro[
            ["drug", "drug_class", "faers_total", "n_sweat_shutdown", "ror_sweat_shutdown", "p_sweat_shutdown", "ror_pro_sweat", "ror_cardiac_brady_avb", "nm_CHRM3", "potts_guy_log_kp", "topical_viable", "ionizable_dermal_caveat"]
        ].to_dict(orient="records"),
        "axis_b2_retinoids_summary": ret[
            ["drug", "faers_total", "ror_sweat_shutdown", "ror_stinging_pruritus_clean", "potts_guy_log_kp", "topical_viable"]
        ].to_dict(orient="records"),
        "lincs_clinical_reversers_audited": df[df["drug_class"].str.startswith("LINCS_")][
            ["drug", "drug_class", "faers_total", "ror_sweat_shutdown", "ror_pro_sweat", "ror_cardiac_brady_avb", "nm_CHRM3", "potts_guy_log_kp", "topical_viable"]
        ].to_dict(orient="records"),
        "chrm2_vs_cardiac_brady_corr": chrm2_corr,
    }
    return df, faers_sum


def main() -> None:
    b1_cp, b2_cp, gen_df, lincs_sum = run_lincs_repurposing()
    faers_df, faers_sum = run_faers_chembl_neuro_audit(b1_cp, b2_cp)

    b1_cp.to_csv(OUT / "lincs_l1000_axis_b1_repurposing.csv", index=False)
    b2_cp.to_csv(OUT / "lincs_l1000_axis_b2_hyperkeratosis_repurposing.csv", index=False)
    gen_df.to_csv(OUT / "lincs_l1000_crispr_oe_targets.csv", index=False)
    faers_df.to_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv", index=False)

    summary = sanitize_json({
        "module": "02_lincs_l1000_repurposing_and_faers_neuro_audit",
        "lincs_l1000": lincs_sum,
        "faers_chembl_audit": faers_sum,
    })
    (OUT / "module02_lincs_faers_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("\n=== MODULE 02 COMPLETE ===", flush=True)
    print("Top Axis B1 Clean Reversers:")
    for r in lincs_sum["axis_b1_top15_clean_reversers"][:10]:
        print(f"  {r['pert_name']:24s} z_sum={r['z_sum']:+6.2f} (z_up={r['z_up']:+5.2f}, z_dn={r['z_down']:+5.2f}) csu={r['also_reverses_csu']} b2={r['also_reverses_axis_b2']} rand={r['random_hit_freq_of_5']}/5")
    print("Axis B1 Glucocorticoids in top 250:", lincs_sum["axis_b1_glucocorticoid_reversers_in_top250"][:8])
    print("Axis B1 Flagged ER-toxin/cytotoxic artifacts in top 250:", lincs_sum["axis_b1_n_flagged_er_or_cytotoxins_in_top250"])
    print("\nTop Axis B2 (LI Hyperkeratosis) Clean Reversers:")
    for r in lincs_sum["axis_b2_top15_clean_reversers"][:10]:
        print(f"  {r['pert_name']:24s} z_sum={r['z_sum']:+6.2f} csu={r['also_reverses_csu']} b1={r['also_reverses_axis_b1']} rand={r['random_hit_freq_of_5']}/5")
    print("Axis B2 Glucocorticoids:", lincs_sum["axis_b2_glucocorticoid_reversers_in_top250"][:8], "| Retinoids:", lincs_sum["axis_b2_retinoid_reversers_in_top250"][:8])
    print("\nPro-Sudomotor vs Cardiac Bradycardia Trade-Off (FAERS):")
    for r in faers_sum["pro_sudomotor_tradeoff_table"]:
        print(f"  {r['drug']:16s} pro_sweat_ROR={str(r['ror_pro_sweat']):>6s} | cardiac_ROR={str(r['ror_cardiac_brady_avb']):>6s} | CHRM3={str(r['nm_CHRM3']):>7s} nM | CHRM2={str(r['nm_CHRM2']):>7s} nM")
    print("\nNeurogenic Dermal-Pain Modulators (Sweat-Shutdown vs Topical Safety):")
    for r in faers_sum["neurogenic_modulators_summary"]:
        print(f"  {r['drug']:16s} ({r['drug_class']:22s}) sweat_down_ROR={str(r['ror_sweat_shutdown']):>6s} | CHRM3={str(r['nm_CHRM3']):>8s} nM | logKp={str(r['potts_guy_log_kp']):>6s}")


if __name__ == "__main__":
    main()
