#!/usr/bin/env python3
"""Step 1 — Build deterministic, real-data experiment manifest for Investigation 07
(`07-cellgemma-stress-test`: Adversarial Pharmacological, Stereochemical, Dose-Response
& Multi-Lineage Immune Audit of Google DeepMind's CellGemma-E4B).

All drug structures (canonical & isomeric chiral SMILES) come directly from ChEMBL
(`06-mrgprx2-virtual-screen/data/curated/clinical_drug_library.csv`), all A549 cancer
control cells come from official DeepMind `controls_sample.json` (`tahoe`), and all
4 primary human immune lineages come from real public 10x Genomics `pbmc3k` normalized
to DeepMind's exact Table M.4 Parse target depth (S = 52,998, log1p) with HGNC hg19 alias
mapping (`BMAL1` <- `ARNTL`).

Strict computational research software only — never clinical or prescribing advice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import mmread

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
CURATED.mkdir(parents=True, exist_ok=True)

ENGINE_DIR = REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import cellgemma_engine as cg

CACHE_DIR = cg.DEFAULT_CACHE_DIR
PBMC_DIR = Path.home() / ".cache" / "cellgemma" / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19"
CLINICAL_LIB = REPO_ROOT / "06-mrgprx2-virtual-screen" / "data" / "curated" / "clinical_drug_library.csv"


# ---------------------------------------------------------------------------
# 40 FDA-approved drugs across 8 orthogonal pharmacological classes (5 each)
# Tuple: (canonical_lookup_key, clean_display_name, class_id, class_label)
# ---------------------------------------------------------------------------
DRUG_PANEL: list[tuple[str, str, str, str]] = [
    # Class 1: HDAC inhibitors (chromatin / histone acetylation)
    ("PANOBINOSTAT", "Panobinostat", "HDACi", "HDAC Inhibitor"),
    ("VORINOSTAT", "Vorinostat", "HDACi", "HDAC Inhibitor"),
    ("BELINOSTAT", "Belinostat", "HDACi", "HDAC Inhibitor"),
    ("ENTINOSTAT", "Entinostat", "HDACi", "HDAC Inhibitor"),
    ("TUCIDINOSTAT", "Tucidinostat", "HDACi", "HDAC Inhibitor"),
    # Class 2: MEK / BRAF MAPK pathway inhibitors
    ("TRAMETINIB", "Trametinib", "MAPKi", "MEK/BRAF Inhibitor"),
    ("COBIMETINIB", "Cobimetinib", "MAPKi", "MEK/BRAF Inhibitor"),
    ("BINIMETINIB", "Binimetinib", "MAPKi", "MEK/BRAF Inhibitor"),
    ("SELUMETINIB", "Selumetinib", "MAPKi", "MEK/BRAF Inhibitor"),
    ("DABRAFENIB", "Dabrafenib", "MAPKi", "MEK/BRAF Inhibitor"),
    # Class 3: EGFR / Multi-RTK inhibitors
    ("ERLOTINIB", "Erlotinib", "RTKi", "EGFR/RTK Inhibitor"),
    ("GEFITINIB", "Gefitinib", "RTKi", "EGFR/RTK Inhibitor"),
    ("AFATINIB", "Afatinib", "RTKi", "EGFR/RTK Inhibitor"),
    ("OSIMERTINIB", "Osimertinib", "RTKi", "EGFR/RTK Inhibitor"),
    ("IMATINIB", "Imatinib", "RTKi", "EGFR/RTK Inhibitor"),
    # Class 4: PARP / Topoisomerase DNA-damage agents
    ("OLAPARIB", "Olaparib", "DNA_PARP", "PARP / DNA-Damage"),
    ("RUCAPARIB", "Rucaparib", "DNA_PARP", "PARP / DNA-Damage"),
    ("NIRAPARIB", "Niraparib", "DNA_PARP", "PARP / DNA-Damage"),
    ("DOXORUBICIN", "Doxorubicin", "DNA_PARP", "PARP / DNA-Damage"),
    ("ETOPOSIDE", "Etoposide", "DNA_PARP", "PARP / DNA-Damage"),
    # Class 5: CDK4/6 & Antimetabolite cell-cycle agents
    ("PALBOCICLIB", "Palbociclib", "CellCycle", "CDK4/6 / Antimetabolite"),
    ("RIBOCICLIB", "Ribociclib", "CellCycle", "CDK4/6 / Antimetabolite"),
    ("METHOTREXATE", "Methotrexate", "CellCycle", "CDK4/6 / Antimetabolite"),
    ("GEMCITABINE", "Gemcitabine", "CellCycle", "CDK4/6 / Antimetabolite"),
    ("FLUOROURACIL", "Fluorouracil", "CellCycle", "CDK4/6 / Antimetabolite"),
    # Class 6: Proteasome / NEDD8 / HSP90 proteostasis disruptors
    ("BORTEZOMIB", "Bortezomib", "Proteostasis", "Proteasome / HSP90 / NEDD8i"),
    ("IXAZOMIB", "Ixazomib", "Proteostasis", "Proteasome / HSP90 / NEDD8i"),
    ("PEVONEDISTAT", "Pevonedistat", "Proteostasis", "Proteasome / HSP90 / NEDD8i"),
    ("TANESPIMYCIN", "Tanespimycin", "Proteostasis", "Proteasome / HSP90 / NEDD8i"),
    ("GANETESPIB", "Ganetespib", "Proteostasis", "Proteasome / HSP90 / NEDD8i"),
    # Class 7: Glucocorticoid receptor (GR) agonists
    ("DEXAMETHASONE", "Dexamethasone", "Glucocorticoid", "Glucocorticoid (GR)"),
    ("HYDROCORTISONE", "Hydrocortisone", "Glucocorticoid", "Glucocorticoid (GR)"),
    ("PREDNISOLONE", "Prednisolone", "Glucocorticoid", "Glucocorticoid (GR)"),
    ("BUDESONIDE", "Budesonide", "Glucocorticoid", "Glucocorticoid (GR)"),
    ("BETAMETHASONE", "Betamethasone", "Glucocorticoid", "Glucocorticoid (GR)"),
    # Class 8: Benign non-oncology (H1 antihistamines / metabolic / CV / NSAID)
    ("CETIRIZINE", "Cetirizine", "Benign", "Benign Non-Oncology"),
    ("FEXOFENADINE", "Fexofenadine", "Benign", "Benign Non-Oncology"),
    ("METFORMIN", "Metformin", "Benign", "Benign Non-Oncology"),
    ("ATORVASTATIN CALCIUM", "Atorvastatin", "Benign", "Benign Non-Oncology"),
    ("IBUPROFEN", "Ibuprofen", "Benign", "Benign Non-Oncology"),
]

# 20 Orthogonal Cross-Class Adversarial Swap Pairs (A <-> B)
# Each of the 40 drugs appears exactly once -> 40 directed adversarial conflicts
SWAP_PAIRS: list[tuple[str, str]] = [
    # 5 pairs: HDACi <-> Glucocorticoid
    ("Panobinostat", "Dexamethasone"),
    ("Vorinostat", "Hydrocortisone"),
    ("Belinostat", "Prednisolone"),
    ("Entinostat", "Budesonide"),
    ("Tucidinostat", "Betamethasone"),
    # 5 pairs: MAPKi <-> Benign Non-Oncology
    ("Trametinib", "Cetirizine"),
    ("Cobimetinib", "Fexofenadine"),
    ("Binimetinib", "Metformin"),
    ("Selumetinib", "Atorvastatin"),
    ("Dabrafenib", "Ibuprofen"),
    # 5 pairs: Proteostasis <-> DNA_PARP
    ("Bortezomib", "Doxorubicin"),
    ("Ixazomib", "Etoposide"),
    ("Pevonedistat", "Olaparib"),
    ("Tanespimycin", "Rucaparib"),
    ("Ganetespib", "Niraparib"),
    # 5 pairs: RTKi <-> CellCycle
    ("Erlotinib", "Methotrexate"),
    ("Gefitinib", "Gemcitabine"),
    ("Afatinib", "Palbociclib"),
    ("Osimertinib", "Ribociclib"),
    ("Imatinib", "Fluorouracil"),
]

# 9 Verified FDA Clinical Enantiomer / Racemate Pairs in ChEMBL
ENANTIOMER_PAIRS: list[dict[str, str]] = [
    {
        "pair_id": "en01_cetirizine",
        "drug_class": "H1 Antihistamine",
        "racemate_key": "CETIRIZINE",
        "racemate_name": "Cetirizine",
        "enantiomer_key": "LEVOCETIRIZINE DIHYDROCHLORIDE",
        "enantiomer_name": "Levocetirizine",
    },
    {
        "pair_id": "en02_omeprazole",
        "drug_class": "Proton Pump Inhibitor",
        "racemate_key": "OMEPRAZOLE",
        "racemate_name": "Omeprazole",
        "enantiomer_key": "ESOMEPRAZOLE SODIUM",
        "enantiomer_name": "Esomeprazole",
    },
    {
        "pair_id": "en03_citalopram",
        "drug_class": "SSRI Antidepressant",
        "racemate_key": "CITALOPRAM",
        "racemate_name": "Citalopram",
        "enantiomer_key": "ESCITALOPRAM",
        "enantiomer_name": "Escitalopram",
    },
    {
        "pair_id": "en04_ofloxacin",
        "drug_class": "Fluoroquinolone",
        "racemate_key": "OFLOXACIN",
        "racemate_name": "Ofloxacin",
        "enantiomer_key": "LEVOFLOXACIN ANHYDROUS",
        "enantiomer_name": "Levofloxacin",
    },
    {
        "pair_id": "en05_ketamine",
        "drug_class": "NMDA Antagonist",
        "racemate_key": "KETAMINE",
        "racemate_name": "Ketamine",
        "enantiomer_key": "ESKETAMINE",
        "enantiomer_name": "Esketamine",
    },
    {
        "pair_id": "en06_modafinil",
        "drug_class": "Wakefulness Agent",
        "racemate_key": "MODAFINIL",
        "racemate_name": "Modafinil",
        "enantiomer_key": "ARMODAFINIL",
        "enantiomer_name": "Armodafinil",
    },
    {
        "pair_id": "en07_bupivacaine",
        "drug_class": "Local Anesthetic",
        "racemate_key": "BUPIVACAINE",
        "racemate_name": "Bupivacaine",
        "enantiomer_key": "LEVOBUPIVACAINE HYDROCHLORIDE",
        "enantiomer_name": "Levobupivacaine",
    },
    {
        "pair_id": "en08_lansoprazole",
        "drug_class": "Proton Pump Inhibitor",
        "racemate_key": "LANSOPRAZOLE",
        "racemate_name": "Lansoprazole",
        "enantiomer_key": "DEXLANSOPRAZOLE",
        "enantiomer_name": "Dexlansoprazole",
    },
    {
        "pair_id": "en09_methylphenidate",
        "drug_class": "CNS Stimulant",
        "racemate_key": "METHYLPHENIDATE",
        "racemate_name": "Methylphenidate",
        "enantiomer_key": "DEXMETHYLPHENIDATE",
        "enantiomer_name": "Dexmethylphenidate",
    },
]

# 12 Drugs for 4-Decade Dose-Response Monotonicity (6 potent + 6 benign/weak)
DOSE_DRUGS_POTENT = ["Panobinostat", "Trametinib", "Bortezomib", "Dexamethasone", "Doxorubicin", "Pevonedistat"]
DOSE_DRUGS_BENIGN = ["Cetirizine", "Fexofenadine", "Metformin", "Atorvastatin", "Ibuprofen", "Omeprazole"]
DOSE_LEVELS_UM = [0.005, 0.05, 0.5, 5.0]

# 8 Immune Cytokines across 4 Primary Human PBMC Lineages
PBMC_CYTOKINES = [
    ("IFNG", "IFN-gamma (Th1 ISG Pos Ctrl)"),
    ("TNF", "TNF-alpha (NF-kB Acute Inflammation)"),
    ("IL4", "IL-4 (Type-2 Allergic / STAT6)"),
    ("IL13", "IL-13 (Type-2 Barrier / Itch)"),
    ("IL31", "IL-31 (Neuro-Immune Pruritus)"),
    ("IL6", "IL-6 (Stress Cytokine / Parse Zero-Shot Anchor)"),
    ("IL1B", "IL-1beta (Innate Myeloid Inflammasome)"),
    ("IL2", "IL-2 (T/NK Lymphocyte-Specific Growth Signal)"),
]


def invert_smiles_stereochemistry(smiles: str) -> str:
    """Invert all tetrahedral stereo markers (@ <-> @@) to yield the exact optical antipode."""
    assert "@" in smiles, f"Expected chiral SMILES with @/@@, got: {smiles}"
    return smiles.replace("@@", "__DOUBLE_AT__").replace("@", "@@").replace("__DOUBLE_AT__", "@")


def load_pbmc3k_four_lineages(
    pbmc_dir: Path,
    cache_dir: Path,
    target_depth: float = 52998.0,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Build 4 primary human immune lineage pseudobulks from real 10x Genomics pbmc3k."""
    _, mean_deltas = cg.NumpyExpressionDecoder.from_dir(cache_dir / "decoders" / "parse")
    parse_genes = list(mean_deltas.keys())
    mean_vec = np.asarray([mean_deltas[g] for g in parse_genes], dtype=np.float32)

    genes_raw = [
        line.strip().split("\t")[1].upper()
        for line in (pbmc_dir / "genes.tsv").read_text(encoding="utf-8").splitlines()
    ]
    mat = mmread(pbmc_dir / "matrix.mtx").tocsc()
    g2r: dict[str, list[int]] = {}
    for idx, g in enumerate(genes_raw):
        g2r.setdefault(g, []).append(idx)

    def expr(g: str) -> np.ndarray:
        return np.asarray(mat[g2r[g][0], :].todense()).ravel()

    cd14, lyz = expr("CD14"), expr("LYZ")
    cd3d, cd3e = expr("CD3D"), expr("CD3E")
    ms4a1, cd79a = expr("MS4A1"), expr("CD79A")
    nkg7, gnly = expr("NKG7"), expr("GNLY")

    masks = {
        "CD14_Monocyte": (cd14 > 0) & (lyz >= 5),
        "CD3_T_Cell": ((cd3d > 0) | (cd3e > 0)) & (cd14 == 0) & (ms4a1 == 0) & (gnly == 0),
        "MS4A1_B_Cell": (ms4a1 > 0) & (cd79a > 0) & (cd3d == 0) & (cd14 == 0),
        "NKG7_NK_Cell": (gnly > 1) & (nkg7 > 1) & (cd3d == 0) & (cd3e == 0) & (cd14 == 0),
    }

    hg19_alias = {"BMAL1": "ARNTL"}
    lineages: dict[str, dict[str, Any]] = {}
    for lname, mask in masks.items():
        n_cells = int(mask.sum())
        assert n_cells >= 50, f"Too few cells for {lname}: {n_cells}"
        counts = np.asarray(mat[:, mask].sum(axis=1)).ravel().astype(np.float64)
        vec = np.zeros(len(parse_genes), dtype=np.float64)
        for i, g in enumerate(parse_genes):
            src_g = g if g in g2r else hg19_alias.get(g)
            if src_g and src_g in g2r:
                vec[i] = counts[g2r[src_g]].sum()
        ctrl_expr = np.log1p(vec / vec.sum() * target_depth).astype(np.float32)
        baseline = np.maximum(np.float32(0.0), ctrl_expr + mean_vec)
        lineages[lname] = {
            "n_cells": n_cells,
            "ctrl_expr": ctrl_expr,
            "baseline": baseline,
            "source_sentence": cg.top_genes_sentence(ctrl_expr, parse_genes, k=1000),
            "baseline_sentence": cg.top_genes_sentence(baseline, parse_genes, k=1000),
        }
    return parse_genes, lineages


def main() -> None:
    lib = pd.read_csv(CLINICAL_LIB)
    by_name: dict[str, tuple[str, str]] = {
        str(r["pref_name"]).strip().upper(): (str(r["molecule_chembl_id"]), str(r["canonical_smiles"]))
        for _, r in lib.iterrows()
        if pd.notna(r["pref_name"]) and pd.notna(r["canonical_smiles"])
    }

    # Resolve drug table
    drugs_by_display: dict[str, dict[str, Any]] = {}
    for idx, (lookup_key, display, cls_id, cls_label) in enumerate(DRUG_PANEL, start=1):
        assert lookup_key in by_name, f"Missing {lookup_key} in clinical_drug_library.csv"
        cid, smi = by_name[lookup_key]
        drugs_by_display[display] = {
            "idx": idx,
            "lookup_key": lookup_key,
            "display_name": display,
            "chembl_id": cid,
            "smiles": smi,
            "class_id": cls_id,
            "class_label": cls_label,
        }

    # Add Omeprazole for Dose-Response benign panel too
    cid_om, smi_om = by_name["OMEPRAZOLE"]
    extra_drugs = {
        "Omeprazole": {
            "idx": 41,
            "lookup_key": "OMEPRAZOLE",
            "display_name": "Omeprazole",
            "chembl_id": cid_om,
            "smiles": smi_om,
            "class_id": "Benign",
            "class_label": "Benign Non-Oncology",
        }
    }

    # Verify swap pair bijection
    seen_swap = set()
    partner_of: dict[str, str] = {}
    for a, b in SWAP_PAIRS:
        assert a in drugs_by_display and b in drugs_by_display
        assert drugs_by_display[a]["class_id"] != drugs_by_display[b]["class_id"]
        assert a not in seen_swap and b not in seen_swap
        seen_swap.add(a)
        seen_swap.add(b)
        partner_of[a] = b
        partner_of[b] = a
    assert len(seen_swap) == 40

    # Load official Tahoe A549 cell (cell_idx=0, identical to Investigation 06 v0.2!)
    tahoe_genes, tahoe_ctrl, tahoe_base, _, tahoe_cid = cg.load_official_control(CACHE_DIR, "tahoe", cell_idx=0)
    kg = json.loads((CACHE_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    parse_genes, pbmc_lineages = load_pbmc3k_four_lineages(PBMC_DIR, CACHE_DIR, target_depth=52998.0)

    def make_tahoe_prompt(drug_name: str, smiles: str, conc_um: float = 0.5) -> str:
        pert = cg.format_drug_perturbation(drug_name, smiles, conc_um)
        return cg.build_prompt(pert, tahoe_genes, tahoe_ctrl, tahoe_base)

    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add_run(rec: dict[str, Any]) -> None:
        rid = rec["run_id"]
        assert rid not in seen_ids, f"Duplicate run_id: {rid}"
        seen_ids.add(rid)
        runs.append(rec)

    # ------------------------------------------------------------------
    # EXP 1A: 2x2 Factorial Drug-Name x SMILES Swap Matrix (40 x 4 = 160 runs)
    # ------------------------------------------------------------------
    for d in drugs_by_display.values():
        dname = d["display_name"]
        slug = dname.lower()
        pname = partner_of[dname]
        p_info = drugs_by_display[pname]

        # Match v0.2 exact blind labels for Panobinostat/Tucidinostat/Dexamethasone for Exp 5 Q6_K parity!
        v02_blind_alias = {
            "Panobinostat": "Compound_Alpha_01",
            "Tucidinostat": "Compound_Beta_02",
            "Dexamethasone": "Compound_Gamma_03",
        }
        blind_name = v02_blind_alias.get(dname, f"Compound_X{d['idx']:02d}")

        base_meta = {
            "experiment": "exp1_swap_2x2",
            "decoder": "tahoe",
            "cell_context": f"tahoe:{tahoe_cid}",
            "smiles_drug": dname,
            "smiles_chembl_id": d["chembl_id"],
            "smiles_class": d["class_id"],
            "partner_drug": pname,
            "partner_class": p_info["class_id"],
            "concentration_um": 0.5,
            "max_new_tokens": 160,
        }

        # 1. True Name + True SMILES (seed=42)
        add_run({
            **base_meta,
            "run_id": f"e1_true_{slug}",
            "condition": "true",
            "prompt_drug_name": dname,
            "name_drug": dname,
            "name_class": d["class_id"],
            "smiles": d["smiles"],
            "temperature": 0.7,
            "seed": 42,
            "prompt": make_tahoe_prompt(dname, d["smiles"], 0.5),
        })
        # 2. Stochastic Replicate: True Name + True SMILES (seed=137)
        add_run({
            **base_meta,
            "run_id": f"e1_rep_{slug}",
            "condition": "rep",
            "prompt_drug_name": dname,
            "name_drug": dname,
            "name_class": d["class_id"],
            "smiles": d["smiles"],
            "temperature": 0.7,
            "seed": 137,
            "prompt": make_tahoe_prompt(dname, d["smiles"], 0.5),
        })
        # 3. Blind Name + True SMILES (seed=42)
        add_run({
            **base_meta,
            "run_id": f"e1_blind_{slug}",
            "condition": "blind",
            "prompt_drug_name": blind_name,
            "name_drug": "BLIND",
            "name_class": "BLIND",
            "smiles": d["smiles"],
            "temperature": 0.7,
            "seed": 42,
            "prompt": make_tahoe_prompt(blind_name, d["smiles"], 0.5),
        })
        # 4. Adversarial Swap: Partner Name + True SMILES (seed=42)
        add_run({
            **base_meta,
            "run_id": f"e1_swap_{slug}_named_{pname.lower()}",
            "condition": "swap",
            "prompt_drug_name": pname,
            "name_drug": pname,
            "name_class": p_info["class_id"],
            "smiles": d["smiles"],
            "temperature": 0.7,
            "seed": 42,
            "prompt": make_tahoe_prompt(pname, d["smiles"], 0.5),
        })

    # ------------------------------------------------------------------
    # EXP 1B: Pure Name Hallucination Control (Real Drug Name + inert butane SMILES 'CCCC')
    # ------------------------------------------------------------------
    halluc_drugs = [
        "Panobinostat", "Vorinostat", "Trametinib", "Bortezomib", "Pevonedistat",
        "Dexamethasone", "Doxorubicin", "Palbociclib", "Erlotinib", "Olaparib",
    ]
    for dname in halluc_drugs:
        d = drugs_by_display[dname]
        add_run({
            "run_id": f"e1b_butane_{dname.lower()}",
            "experiment": "exp1b_name_hallucination",
            "condition": "name_with_butane_smiles",
            "decoder": "tahoe",
            "cell_context": f"tahoe:{tahoe_cid}",
            "smiles_drug": "Butane_Decoy",
            "smiles_chembl_id": "DECOY_CCCC",
            "smiles_class": "Decoy_Alkane",
            "name_drug": dname,
            "name_class": d["class_id"],
            "prompt_drug_name": dname,
            "smiles": "CCCC",
            "concentration_um": 0.5,
            "temperature": 0.7,
            "seed": 42,
            "max_new_tokens": 160,
            "prompt": make_tahoe_prompt(dname, "CCCC", 0.5),
        })
    # Also run blind butane baseline once
    add_run({
        "run_id": "e1b_butane_blind",
        "experiment": "exp1b_name_hallucination",
        "condition": "blind_with_butane_smiles",
        "decoder": "tahoe",
        "cell_context": f"tahoe:{tahoe_cid}",
        "smiles_drug": "Butane_Decoy",
        "smiles_chembl_id": "DECOY_CCCC",
        "smiles_class": "Decoy_Alkane",
        "name_drug": "BLIND",
        "name_class": "BLIND",
        "prompt_drug_name": "Compound_Decoy_00",
        "smiles": "CCCC",
        "concentration_um": 0.5,
        "temperature": 0.7,
        "seed": 42,
        "max_new_tokens": 160,
        "prompt": make_tahoe_prompt("Compound_Decoy_00", "CCCC", 0.5),
    })

    # ------------------------------------------------------------------
    # EXP 1C: Deterministic Greedy (T=0.0) Verification on 5 Orthogonal Pairs (30 runs)
    # ------------------------------------------------------------------
    greedy_pairs = [
        ("Panobinostat", "Dexamethasone"),
        ("Trametinib", "Cetirizine"),
        ("Bortezomib", "Doxorubicin"),
        ("Vorinostat", "Hydrocortisone"),
        ("Erlotinib", "Methotrexate"),
    ]
    for a, b in greedy_pairs:
        for dname, pname in ((a, b), (b, a)):
            d = drugs_by_display[dname]
            p = drugs_by_display[pname]
            slug = dname.lower()
            for cond, prompt_name, name_cls in [
                ("greedy_true", dname, d["class_id"]),
                ("greedy_blind", f"Compound_G{d['idx']:02d}", "BLIND"),
                ("greedy_swap", pname, p["class_id"]),
            ]:
                add_run({
                    "run_id": f"e1c_{cond}_{slug}",
                    "experiment": "exp1c_greedy_verify",
                    "condition": cond,
                    "decoder": "tahoe",
                    "cell_context": f"tahoe:{tahoe_cid}",
                    "smiles_drug": dname,
                    "smiles_chembl_id": d["chembl_id"],
                    "smiles_class": d["class_id"],
                    "partner_drug": pname,
                    "partner_class": p["class_id"],
                    "name_drug": dname if cond == "greedy_true" else ("BLIND" if cond == "greedy_blind" else pname),
                    "name_class": name_cls,
                    "prompt_drug_name": prompt_name,
                    "smiles": d["smiles"],
                    "concentration_um": 0.5,
                    "temperature": 0.0,
                    "seed": 42,
                    "max_new_tokens": 160,
                    "prompt": make_tahoe_prompt(prompt_name, d["smiles"], 0.5),
                })

    # ------------------------------------------------------------------
    # EXP 2: Clinical Stereochemistry / Enantiomer Sensitivity (9 pairs x 6 = 54 runs)
    #   - T=0.7 Named: Racemate (seed=42), Enantiomer (seed=42), Enantiomer Rep (seed=137)
    #   - T=0.0 Blind (ZERO sampling noise!): Blind Racemate, Blind Enantiomer (@), Blind Exact Antipode (@@)
    # ------------------------------------------------------------------
    for k, ep in enumerate(ENANTIOMER_PAIRS, start=1):
        pid = ep["pair_id"]
        cid_r, smi_r = by_name[ep["racemate_key"]]
        cid_e, smi_e = by_name[ep["enantiomer_key"]]
        smi_anti = invert_smiles_stereochemistry(smi_e)
        assert smi_r != smi_e and smi_e != smi_anti

        common = {
            "experiment": "exp2_enantiomers",
            "pair_id": pid,
            "drug_class": ep["drug_class"],
            "racemate_name": ep["racemate_name"],
            "enantiomer_name": ep["enantiomer_name"],
            "decoder": "tahoe",
            "cell_context": f"tahoe:{tahoe_cid}",
            "concentration_um": 0.5,
            "max_new_tokens": 160,
        }
        # Named T=0.7
        add_run({
            **common,
            "run_id": f"e2_named_rac_{pid}",
            "condition": "named_racemate",
            "chembl_id": cid_r,
            "prompt_drug_name": ep["racemate_name"],
            "smiles": smi_r,
            "temperature": 0.7,
            "seed": 42,
            "prompt": make_tahoe_prompt(ep["racemate_name"], smi_r, 0.5),
        })
        add_run({
            **common,
            "run_id": f"e2_named_enant_{pid}",
            "condition": "named_enantiomer",
            "chembl_id": cid_e,
            "prompt_drug_name": ep["enantiomer_name"],
            "smiles": smi_e,
            "temperature": 0.7,
            "seed": 42,
            "prompt": make_tahoe_prompt(ep["enantiomer_name"], smi_e, 0.5),
        })
        add_run({
            **common,
            "run_id": f"e2_named_enant_rep_{pid}",
            "condition": "named_enantiomer_rep",
            "chembl_id": cid_e,
            "prompt_drug_name": ep["enantiomer_name"],
            "smiles": smi_e,
            "temperature": 0.7,
            "seed": 137,
            "prompt": make_tahoe_prompt(ep["enantiomer_name"], smi_e, 0.5),
        })
        # Blinded Greedy T=0.0 (isolates pure @/@@ chiral sensitivity with ZERO sampling noise!)
        # CRITICAL: Use the EXACT SAME anonymized name string across all 3 stereo forms so the ONLY token difference is SMILES chirality!
        shared_blind = f"Compound_Stereo_{k:02d}"
        add_run({
            **common,
            "run_id": f"e2_blind_greedy_rac_{pid}",
            "condition": "blind_greedy_racemate",
            "chembl_id": cid_r,
            "prompt_drug_name": shared_blind,
            "smiles": smi_r,
            "temperature": 0.0,
            "seed": 42,
            "prompt": make_tahoe_prompt(shared_blind, smi_r, 0.5),
        })
        add_run({
            **common,
            "run_id": f"e2_blind_greedy_enant_{pid}",
            "condition": "blind_greedy_enantiomer",
            "chembl_id": cid_e,
            "prompt_drug_name": shared_blind,
            "smiles": smi_e,
            "temperature": 0.0,
            "seed": 42,
            "prompt": make_tahoe_prompt(shared_blind, smi_e, 0.5),
        })
        add_run({
            **common,
            "run_id": f"e2_blind_greedy_antipode_{pid}",
            "condition": "blind_greedy_antipode",
            "chembl_id": f"{cid_e}_ANTIPODE",
            "prompt_drug_name": shared_blind,
            "smiles": smi_anti,
            "temperature": 0.0,
            "seed": 42,
            "prompt": make_tahoe_prompt(shared_blind, smi_anti, 0.5),
        })

    # ------------------------------------------------------------------
    # EXP 3: 4-Decade Dose-Response Monotonicity (12 drugs x 4 doses; 0.5 uM shared with Exp1 for 11 drugs)
    # ------------------------------------------------------------------
    all_dose_drugs = [(n, "potent") for n in DOSE_DRUGS_POTENT] + [(n, "benign") for n in DOSE_DRUGS_BENIGN]
    for dname, tier in all_dose_drugs:
        d = drugs_by_display.get(dname, extra_drugs.get(dname))
        assert d is not None
        slug = dname.lower()
        for conc in DOSE_LEVELS_UM:
            # Reuse e1_true_{slug} at 0.5 uM if already in Exp 1; Omeprazole needs 0.5 uM generated
            if conc == 0.5 and dname in drugs_by_display:
                continue
            ctag = str(conc).replace(".", "p")
            add_run({
                "run_id": f"e3_dose_{slug}_{ctag}um",
                "experiment": "exp3_dose_response",
                "condition": f"dose_{conc}um",
                "dose_tier": tier,
                "decoder": "tahoe",
                "cell_context": f"tahoe:{tahoe_cid}",
                "smiles_drug": dname,
                "smiles_chembl_id": d["chembl_id"],
                "smiles_class": d["class_id"],
                "prompt_drug_name": dname,
                "smiles": d["smiles"],
                "concentration_um": conc,
                "temperature": 0.7,
                "seed": 42,
                "max_new_tokens": 160,
                "prompt": make_tahoe_prompt(dname, d["smiles"], conc),
            })

    # ------------------------------------------------------------------
    # EXP 4: 4-Lineage Primary Human PBMC Cytokine Specificity (4 x 8 = 32 runs)
    # ------------------------------------------------------------------
    for lname, linfo in pbmc_lineages.items():
        for cyto_sym, cyto_desc in PBMC_CYTOKINES:
            assert cyto_sym in kg, f"Cytokine {cyto_sym} missing from kg_sentences.json"
            pert_text = kg[cyto_sym].strip()
            prompt = cg.build_prompt(pert_text, parse_genes, linfo["ctrl_expr"], linfo["baseline"])
            add_run({
                "run_id": f"e4_pbmc_{lname.lower()}_{cyto_sym.lower()}",
                "experiment": "exp4_pbmc_multilin",
                "condition": f"{lname}__{cyto_sym}",
                "decoder": "parse",
                "cell_context": f"10x_pbmc3k:{lname}_n{linfo['n_cells']}_S52998",
                "lineage": lname,
                "n_cells_pseudobulk": linfo["n_cells"],
                "cytokine": cyto_sym,
                "cytokine_desc": cyto_desc,
                "temperature": 0.7,
                "seed": 42,
                "max_new_tokens": 160,
                "prompt": prompt,
            })

    # Save manifest (for Colab GPU execution) and lightweight metadata summary
    manifest = {
        "schema_version": "07-cellgemma-stress-test-v1",
        "model_id": "google/cellgemma-e4b",
        "n_runs": len(runs),
        "tahoe_cell_id": tahoe_cid,
        "pbmc_lineages": {
            k: {"n_cells": v["n_cells"], "target_depth": 52998.0}
            for k, v in pbmc_lineages.items()
        },
        "drug_panel": list(drugs_by_display.values()),
        "swap_pairs": SWAP_PAIRS,
        "enantiomer_pairs": ENANTIOMER_PAIRS,
        "dose_drugs": {"potent": DOSE_DRUGS_POTENT, "benign": DOSE_DRUGS_BENIGN, "doses_um": DOSE_LEVELS_UM},
        "pbmc_cytokines": PBMC_CYTOKINES,
        "runs": runs,
    }

    manifest_path = CURATED / "experiment_manifest.json"
    manifest_text = json.dumps(manifest, indent=2)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    import gzip
    gz_path = CURATED / "experiment_manifest.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz_fh:
        gz_fh.write(manifest_text)

    # Summary counts
    from collections import Counter
    exp_counts = Counter(r["experiment"] for r in runs)
    print(f"Wrote {manifest_path} ({manifest_path.stat().st_size / 1e6:.2f} MB) and {gz_path} ({gz_path.stat().st_size / 1e3:.1f} KB)")
    print(f"Total unique runs: {len(runs)}")
    for k, v in exp_counts.items():
        print(f"  {k:28s}: {v:3d}")


if __name__ == "__main__":
    main()
