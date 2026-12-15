#!/usr/bin/env python3
"""
Module 03 — Reaction-Based Synthesizable De Novo Multi-Objective Design (25,607 Clean Leads),
Honest Full 2,346 FDA-Approved Drug Screen (2,299 Scored), & GPU 3D-CNN GNINA v1.3 Cryo-EM Docking
(`11-cholu-bilayer-physics-design`, v2 zero-defect rebuild).

Uses Module 05 (`05_explicit_bilayer_openmm_md.py`) to export BYTE-IDENTICAL SVD-aligned
cryo-EM receptor PDBs (`7S8O`, `9WVX`, `9PB5_WT`, `4U15`) and native ligand SDFs so every docked pose
drops directly into explicit-POPC-bilayer OpenMM MD (Module 05) with 0.000 A frame mismatch.
Also superposes experimental 6NR2 avian TRPM8 WS-12 (CCD KXS, (1R,2S,5R)) onto 9PB5 via conserved
VSLD C-alpha helices and exports a locally minimized WS-12 pose for TRPM8 bilayer MD.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdMolAlign, rdMolDescriptors, rdMolTransforms
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Import Ertl-Schuffenhauer SA Score directly from RDKit Contrib
sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

# Import exact Module 02 architecture & featurizers so ensemble inference matches OOF CV 100%
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import importlib.util

_m02_path = SCRIPT_DIR / "02_scaffold_ml_and_polarity_oracle.py"
_spec = importlib.util.spec_from_file_location("mod02", str(_m02_path))
mod02 = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(mod02)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(os.environ.get("PAPER5_ROOT", SCRIPT_DIR.parent)).resolve()
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "data" / "models"
DOCK_DIR = PROC / "docking"
POSE_DIR = PROC / "poses"
REC_DIR = PROC / "aligned_receptors"
for d in (PROC, DOCK_DIR, POSE_DIR, REC_DIR):
    d.mkdir(parents=True, exist_ok=True)

GNINA_BIN = os.environ.get("GNINA_BIN") or shutil.which("gnina-gpu") or shutil.which("gnina") or "gnina"
MD_PYTHON = os.environ.get("MD_PYTHON") or sys.executable
MOD05_SCRIPT = SCRIPT_DIR / "05_explicit_bilayer_openmm_md.py"


def _rel_path(p: Path | str | None) -> str | None:
    """Convert absolute paths under ROOT into portable repo-relative POSIX strings."""
    if p is None:
        return None
    pp = Path(p).resolve()
    try:
        return pp.relative_to(ROOT).as_posix()
    except ValueError:
        return pp.as_posix()


# Build strict PAINS (A/B/C) + Brenk medicinal-chemistry filter catalog
_fc_params = FilterCatalog.FilterCatalogParams()
_fc_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_fc_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
MEDCHEM_FILTER = FilterCatalog.FilterCatalog(_fc_params)

# Unified basic/cationic amine SMARTS (aliphatic basic N, quaternary N+, amidines/guanidines)
BASIC_AMINE_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n]);!$(Nc);!$(N=C);!$(N#C)]")
AMIDINE_GUANIDINE_SMARTS = Chem.MolFromSmarts("[CX3](=[NX2])[NX3]")
# Skin acid-mantle (pH 4.5-5.5) ionizable basic aromatic N (e.g. 4-amidopyridine, pKa ~5.3-6.0)
ACID_MANTLE_PYRIDINE_SMARTS = Chem.MolFromSmarts("[nX2;r6;H0]")
# Esterase-labile soft-drug carboxylic ester SMARTS (rapid plasma hydrolysis -> low systemic burden!)
SOFT_ESTER_SMARTS = Chem.MolFromSmarts("[#6]C(=O)O[CH3,CH2][#6,#1]")
PHOTOTOX_SMARTS = [
    Chem.MolFromSmarts("c1cc2oc3ccccc3c(=O)c2cc1"),  # furocoumarin / xanthone
    Chem.MolFromSmarts("O=C1c2ccccc2C(=O)c2ccccc12"),  # anthraquinone
]


# ==============================================================================
# 1. Exact Cleek-Bunge Dermal Permeability + Delaney ESOL Aqueous Solubility
# ==============================================================================
def compute_dermal_pk(
    mol: Chem.Mol,
    pEC50_pred: float | None = None,
    exp_ec50_uM: float | None = None,
) -> dict[str, Any]:
    """Potts-Guy + Cleek-Bunge stratum corneum Kp + Delaney ESOL S_aq -> Higuchi J_max & OEM_top,aq.
    Only computes OEM_top,aq when a valid target potency (pEC50_pred or exp_ec50_uM) is supplied."""
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_v = float(QED.qed(mol))
    sa = float(sascorer.calculateScore(mol))
    n_heavy = max(1, mol.GetNumHeavyAtoms())
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = n_arom / n_heavy

    # Delaney ESOL (2004): log10(S_aq in mol/L)
    logS = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rot - 0.74 * ap
    s_aq_M = 10.0 ** logS
    s_aq_uM = s_aq_M * 1e6

    # Potts-Guy (1992) + Cleek-Bunge (1993) epidermal-dermal resistance
    logKp_pg = -2.72 + 0.71 * clogp - 0.0061 * mw
    kp_pg = 10.0 ** logKp_pg
    B = kp_pg * math.sqrt(mw) / 2.6
    kp_cb = kp_pg / (1.0 + B)  # cm/h

    # Saturated aqueous dermal flux J_max (nmol / cm^2 / h)
    # 1 mol/L = 1e-3 mol/cm^3 = 1e6 nmol/cm^3; multiplied by Kp (cm/h) -> nmol/(cm^2*h)
    j_max_nmol_cm2_h = kp_cb * s_aq_M * 1e6
    # Steady-state unbound dermal concentration assuming conservative cutaneous capillary clearance CL_derm = 0.1 cm/h
    # (note: Paper #4 reported an upper-bound dermal-retention ceiling using CL_derm = 0.0033 cm/h; here we use the
    # conservative 0.1 cm/h physiological clearance baseline consistently across all compounds)
    c_derm_uM = min(s_aq_uM, (kp_cb / 0.1) * s_aq_uM)

    out: dict[str, Any] = {
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": int(rot),
        "fsp3": round(fsp3, 3),
        "qed": round(qed_v, 3),
        "sa_score": round(sa, 2),
        "esol_logS": round(logS, 2),
        "esol_s_aq_uM": round(s_aq_uM, 2),
        "kp_cb_cm_h": float(f"{kp_cb:.3e}"),
        "j_max_nmol_cm2_h": round(j_max_nmol_cm2_h, 3),
        "c_derm_aq_uM": round(c_derm_uM, 3),
        "n_basic_amines": mod02.count_cationic_or_basic_n(mol),
        "has_acid_mantle_pyridine": bool(mol.HasSubstructMatch(ACID_MANTLE_PYRIDINE_SMARTS)),
        "is_soft_ester": bool(mol.HasSubstructMatch(SOFT_ESTER_SMARTS)),
    }
    if pEC50_pred is not None:
        ec50_uM = (10.0 ** (-pEC50_pred)) * 1e6
        out["pred_ec50_uM"] = round(ec50_uM, 4)
        out["oem_top_aq"] = round(c_derm_uM / max(1e-6, ec50_uM), 2)
    else:
        out["pred_ec50_uM"] = None
        out["oem_top_aq"] = None
    if exp_ec50_uM is not None:
        out["exp_ec50_uM"] = round(float(exp_ec50_uM), 4)
        out["oem_top_aq_exp"] = round(c_derm_uM / max(1e-6, float(exp_ec50_uM)), 2)
    return out


# ==============================================================================
# 2. Combinatorial 1-Step Commercial Building-Block Library Generators (25,607 Clean Leads)
# ==============================================================================
def _build_track_a_coolants() -> list[dict[str, Any]]:
    """Enumerate >=25,000 synthesizable 1-step TRPM8 dermal-bypass cooling agonist candidates
    using commercial chiral menthane / WS-23 / bicyclo / fenchyl / bornyl cores + diverse polar amines/acids."""
    # Reaction 1: Amide coupling (R-COOH + H2N-R' / HN(R')R'' -> R-CONHR')
    rxn_amide = AllChem.ReactionFromSmarts("[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[C:1](=[O:2])[N:3]")
    # Reaction 2: Ester/Soft-drug coupling (R-OH + HOOC-R' -> R-O-C(=O)-R')
    rxn_ester = AllChem.ReactionFromSmarts("[C;X4:1][OX2H1:2].[C:3](=[O:4])[OH]>>[C:1][O:2][C:3](=[O:4])")
    # Reaction 3: Urea coupling (R-NH2 + R'-NH2 via CDI -> R-NH-C(=O)-NH-R')
    rxn_urea = AllChem.ReactionFromSmarts("[N;H2:1].[N;H2,H1;!$(NC=O):2]>>[N:1]C(=O)[N:2]")

    # Commercial chiral & bulky aliphatic cooling acid cores (exact stereochemistry preserved!)
    acid_cores = [
        ("WS_CORE_Menthane3COOH", "C[C@@H]1CC[C@H]([C@@H](C1)C(=O)O)C(C)C", "(1R,2S,5R)-p-menthane-3-carboxylic acid"),
        ("WS23_CORE_TriMeButCOOH", "CC(C)C(C)(C)C(=O)O", "2,3-dimethyl-2-isopropylbutanoic acid"),
        ("CA10_CORE_MenthoxyAcOH", "C[C@@H]1CC[C@H]([C@@H](C1)OCC(=O)O)C(C)C", "(-)-menthoxyacetic acid"),
        ("CORE_MenthylAcOH", "C[C@@H]1CC[C@H]([C@@H](C1)CC(=O)O)C(C)C", "2-((1S,2S,5R)-2-isopropyl-5-methylcyclohexyl)acetic acid"),
        ("CORE_NorbornaneCOOH", "O=C(O)[C@@H]1C[C@@H]2CC[C@H]1C2", "(1S,2R,4R)-bicyclo[2.2.1]heptane-2-carboxylic acid"),
        ("CORE_CamphanicAcid", "CC1(C)[C@@]2(C)CC[C@@]1(C(=O)O)OC2=O", "(1S)-(-)-camphanic acid"),
        ("CORE_2iPrCyHexCOOH", "CC(C)[C@H]1CCCC[C@@H]1C(=O)O", "trans-2-isopropylcyclohexanecarboxylic acid"),
        ("CORE_4iPrCyHexCOOH", "CC(C)C1CCC(CC1)C(=O)O", "4-isopropylcyclohexanecarboxylic acid"),
        ("CORE_3MeCyHexCOOH", "CC1CCCC(C1)C(=O)O", "3-methylcyclohexanecarboxylic acid"),
        ("CORE_2tBuCyHexCOOH", "CC(C)(C)C1CCCCC1C(=O)O", "2-tert-butylcyclohexanecarboxylic acid"),
        ("CORE_Bicyclo222COOH", "O=C(O)C1C2CCC(CC2)C1", "bicyclo[2.2.2]octane-2-carboxylic acid"),
        ("CORE_AdamantaneCOOH", "O=C(O)C12CC3CC(CC(C3)C1)C2", "adamantane-1-carboxylic acid"),
        ("CORE_ThymoxyAcOH", "Cc1ccc(C(C)C)c(OCC(=O)O)c1", "2-(2-isopropyl-5-methylphenoxy)acetic acid"),
        ("CORE_2Et2MePentCOOH", "CCCC(C)(CC)C(=O)O", "2-ethyl-2-methylpentanoic acid"),
        ("CORE_IsopulegylAcOH", "C=C(C)[C@H]1CC[C@@H](C)C[C@@H]1CC(=O)O", "2-isopulegylacetic acid"),
        ("CORE_CyHex2MeCOOH", "CC1CCCCC1C(=O)O", "2-methylcyclohexanecarboxylic acid"),
        ("CORE_PinaneCOOH", "CC1(C)[C@@H]2CC[C@H](C(=O)O)[C@@H]1C2", "myrtanic / pinane-carboxylic acid"),
        ("CORE_CyPent2iPrCOOH", "CC(C)C1CCCC1C(=O)O", "2-isopropylcyclopentanecarboxylic acid"),
    ]

    # Build >=1,600 diverse, clean, commercial polar/compact primary & secondary amines systematically
    amines: list[tuple[str, str]] = []
    # (a) Substituted anilines (ortho/meta/para mono & di-substituted with polar dermal-tuning groups!)
    subs_1 = ["", "O", "OC", "OCC", "OCCO", "CO", "CCO", "F", "Cl", "C#N", "C(F)(F)F", "C(=O)N", "C(=O)NC",
              "C(=O)OC", "C(=O)OCC", "S(=O)(=O)C", "NC(=O)C", "C", "CC", "OC(F)F", "C(C)O", "C(C)(C)O"]
    subs_2 = ["", "F", "C", "OC", "O", "Cl", "C#N", "CO"]
    for i, s1 in enumerate(subs_1):
        for j, s2 in enumerate(subs_2):
            if not s1 and not s2:
                amines.append(("aniline", "Nc1ccccc1"))
                continue
            # para + meta, meta + para, ortho + para
            patterns = []
            if s1 and not s2:
                patterns = [
                    (f"4-{s1}-aniline", f"Nc1ccc({s1})cc1"),
                    (f"3-{s1}-aniline", f"Nc1cccc({s1})c1"),
                    (f"2-{s1}-aniline", f"Nc1ccccc1({s1})"),
                    (f"4-{s1}-benzylamine", f"NCc1ccc({s1})cc1"),
                    (f"3-{s1}-benzylamine", f"NCc1cccc({s1})c1"),
                    (f"4-{s1}-phenethylamine", f"NCCc1ccc({s1})cc1"),
                ]
            elif s1 and s2:
                patterns = [
                    (f"4-{s1}-3-{s2}-aniline", f"Nc1ccc({s1})c({s2})c1"),
                    (f"3-{s1}-5-{s2}-aniline", f"Nc1cc({s1})cc({s2})c1"),
                    (f"2-{s2}-4-{s1}-aniline", f"Nc1c({s2})cc({s1})cc1"),
                    (f"4-{s1}-3-{s2}-benzylamine", f"NCc1ccc({s1})c({s2})c1"),
                ]
            for nm, sm in patterns:
                amines.append((nm, sm))

    # (b) Heteroaromatic amines (aminopyridines, aminopyrimidines, aminopyrazoles, isoxazoles, thiazoles, oxazoles)
    het_base = [
        ("2-aminopyridine", "Nc1ccccn1"), ("3-aminopyridine", "Nc1cccnc1"), ("4-aminopyridine", "Nc1ccncc1"),
        ("2-amino-5-Me-pyr", "Cc1ccc(N)nc1"), ("2-amino-5-OMe-pyr", "COc1ccc(N)nc1"), ("2-amino-5-F-pyr", "Fc1ccc(N)nc1"),
        ("2-amino-5-CN-pyr", "N#Cc1ccc(N)nc1"), ("2-amino-4-Me-pyr", "Cc1ccnc(N)c1"), ("2-amino-6-OMe-pyr", "COc1cccc(N)n1"),
        ("3-amino-6-OMe-pyr", "COc1ccc(N)cn1"), ("3-amino-6-F-pyr", "Fc1ccc(N)cn1"), ("3-amino-6-CN-pyr", "N#Cc1ccc(N)cn1"),
        ("3-amino-5-F-pyr", "Fc1cc(N)cnc1"), ("3-amino-2-OMe-pyr", "COc1ncccc1N"), ("4-amino-2-OMe-pyr", "COc1cc(N)ccn1"),
        ("2-aminopyrimidine", "Nc1ncccn1"), ("4-aminopyrimidine", "Nc1ccncn1"), ("5-aminopyrimidine", "Nc1cncnc1"),
        ("2-amino-4-OMe-pyrim", "COc1cc(N)ncn1"), ("2-amino-5-F-pyrim", "Fc1cnc(N)nc1"), ("2-amino-4,6-diMe-pyrim", "Cc1cc(C)nc(N)n1"),
        ("2-aminopyrazine", "Nc1cnccn1"), ("3-aminopyridazine", "Nc1cccnn1"), ("3-amino-6-OMe-pyridaz", "COc1ccc(N)nn1"),
        ("3-amino-1-Me-pyrazole", "Cn1ccc(N)n1"), ("4-amino-1-Me-pyrazole", "Cn1cc(N)cn1"), ("5-amino-1-Me-pyrazole", "Cn1nccc1N"),
        ("3-amino-5-Me-isoxazole", "Cc1cc(N)no1"), ("5-amino-3-Me-isoxazole", "Cc1cc(N)on1"), ("4-amino-3,5-diMe-isox", "Cc1noc(C)c1N"),
        ("2-aminothiazole", "Nc1nccs1"), ("2-amino-4-Me-thiazole", "Cc1csc(N)n1"), ("2-amino-5-Me-thiazole", "Cc1cnc(N)s1"),
        ("2-aminooxazole", "Nc1ncco1"), ("2-amino-5-Me-1,3,4-oxadiaz", "Cc1nnc(N)o1"),
        ("5-aminoindole", "Nc1ccc2[nH]ccc2c1"), ("6-aminoindazole", "Nc1ccc2c[nH]nc2c1"),
        ("5-amino-1-Me-indazole", "Cn1ncc2cc(N)ccc21"), ("6-amino-1,3-benzodioxole", "Nc1ccc2c(c1)OCO2"),
        ("6-amino-2,3-dh-benzodioxine", "Nc1ccc2c(c1)OCCO2"), ("5-amino-2,3-dh-benzofuran", "Nc1ccc2c(c1)CCO2"),
        ("2-amino-6-F-benzothiazole", "Fc1ccc2nc(N)sc2c1"), ("2-aminobenzoxazole", "Nc1nc2ccccc2o1"),
        ("6-aminoquinoline", "Nc1ccc2ncccc2c1"), ("3-aminoquinoline", "Nc1cnc2ccccc2c1"),
        ("4-amino-2-pyridone", "Nc1cc(=O)[nH]cc1"), ("5-amino-2-pyridone", "Nc1ccc(=O)[nH]c1"),
        ("3-aminobenzyl-alcohol", "Nc1cccc(CO)c1"), ("4-aminobenzyl-alcohol", "Nc1ccc(CO)cc1"),
    ]
    amines.extend(het_base)

    # (c) Compact polar aliphatic, hydroxyalkyl, ether, cycloalkyl, heterocyclyl, & amino-ester amines (high Fsp3!)
    aliph_amines = [
        ("ethylamine", "CCN"), ("propylamine", "CCCN"), ("isopropylamine", "CC(C)N"), ("cyclopropylamine", "NC1CC1"),
        ("cyclobutylamine", "NC1CCC1"), ("cyclopentylamine", "NC1CCCC1"), ("cyclohexylamine", "NC1CCCCC1"),
        ("2-hydroxyethylamine", "NCCO"), ("3-hydroxypropylamine", "NCCCO"), ("2-hydroxypropylamine", "CC(O)CN"),
        ("1-hydroxypropan-2-amine", "CC(N)CO"), ("2-hydroxy-2-Me-propylamine", "CC(C)(O)CN"),
        ("1,3-dihydroxypropan-2-amine", "NC(CO)CO"), ("2,3-dihydroxypropylamine", "NCC(O)CO"),
        ("2-methoxyethylamine", "COCCN"), ("3-methoxypropylamine", "COCCCN"), ("2-ethoxyethylamine", "CCOCCN"),
        ("2-(2-hydroxyethoxy)ethylamine", "OCCOCCN"), ("2,2-difluoroethylamine", "NCC(F)F"), ("2,2,2-trifluoroethylamine", "NCC(F)(F)F"),
        ("3,3,3-trifluoropropylamine", "NCCC(F)(F)F"), ("2-fluoroethylamine", "NCCF"),
        ("oxetan-3-amine", "NC1COC1"), ("(oxetan-3-yl)methanamine", "NCC1COC1"),
        ("THF-3-amine", "NC1CCOC1"), ("(THF-2-yl)methanamine", "NCC1CCCO1"), ("THP-4-amine", "NC1CCOCC1"),
        ("(THP-4-yl)methanamine", "NCC1CCOCC1"), ("(THP-2-yl)methanamine", "NCC1CCCCO1"),
        ("morpholine", "C1COCCN1"), ("2-Me-morpholine", "CC1CNCCO1"), ("2,6-diMe-morpholine", "CC1CNCC(C)O1"),
        ("thiomorpholine-1,1-dioxide", "O=S1(=O)CCNCC1"), ("azetidine", "C1CNC1"), ("3-OH-azetidine", "OC1CNC1"),
        ("3-OMe-azetidine", "COC1CNC1"), ("3-F-azetidine", "FC1CNC1"), ("3,3-diF-azetidine", "FC1(F)CNC1"),
        ("pyrrolidine", "C1CCNC1"), ("(R)-3-OH-pyrrolidine", "O[C@H]1CCNC1"), ("(S)-3-OH-pyrrolidine", "O[C@@H]1CCNC1"),
        ("3-OMe-pyrrolidine", "COC1CCNC1"), ("(S)-2-(CH2OH)-pyrrolidine", "OC[C@@H]1CCCN1"),
        ("piperidine", "C1CCNCC1"), ("4-OH-piperidine", "OC1CCNCC1"), ("4-OMe-piperidine", "COC1CCNCC1"),
        ("4-F-piperidine", "FC1CCNCC1"), ("4,4-diF-piperidine", "FC1(F)CCNCC1"), ("3-OH-piperidine", "OC1CCCNC1"),
        ("2-oxa-6-azaspiro[3.3]heptane", "C1OC2(C1)CNC2"), ("6-oxa-2-azaspiro[3.4]octane", "C1CNC12CCOC2"),
        ("2-pyridyl-methanamine", "NCc1ccccn1"), ("3-pyridyl-methanamine", "NCc1cccnc1"), ("4-pyridyl-methanamine", "NCc1ccncc1"),
        ("2-furyl-methanamine", "NCc1ccco1"), ("2-thienyl-methanamine", "NCc1cccs1"),
        ("1-Me-pyrazol-4-yl-CH2NH2", "Cn1cc(CN)cn1"), ("(5-Me-isoxazol-3-yl)CH2NH2", "Cc1cc(CN)no1"),
        ("2-OH-cyclopentylamine", "NC1CCCC1O"), ("4-OH-cyclohexylamine", "NC1CCC(O)CC1"),
        ("3-OH-cyclobutylamine", "NC1CC(O)C1"), ("(1-OH-cyclopropyl)CH2NH2", "NCC1(O)CC1"),
        ("N-Me-2-OH-ethylamine", "CNCCO"), ("N-Me-2-OMe-ethylamine", "CNCCOC"), ("N-Et-2-OH-ethylamine", "CCNCCO"),
        ("Gly-OMe", "COC(=O)CN"), ("Gly-OEt", "CCOC(=O)CN"), ("L-Ala-OMe", "COC(=O)[C@H](C)N"),
        ("b-Ala-OMe", "COC(=O)CCN"), ("L-Ser-OMe", "COC(=O)[C@H](N)CO"), ("Gly-NH2", "NC(=O)CN"),
        ("N-Me-Gly-NH2", "CNC(=O)CN"), ("2-CN-ethylamine", "NCCC#N"), ("2-(MeSO2)ethylamine", "CS(=O)(=O)CCN"),
        ("4-amino-butan-2-ol", "CC(O)CCN"), ("3-amino-1,2-propanediol", "NCC(O)CO"),
        ("2-(4-OH-phenyl)ethylamine", "NCCc1ccc(O)cc1"), ("2-(4-OMe-phenyl)ethylamine", "COc1ccc(CCN)cc1"),
        ("4-OH-benzylamine", "NCc1ccc(O)cc1"), ("4-OMe-benzylamine", "COc1ccc(CN)cc1"), ("4-F-benzylamine", "Fc1ccc(CN)cc1"),
        ("3-OH-benzylamine", "NCc1cccc(O)c1"), ("3-OMe-benzylamine", "COc1cccc(CN)c1"), ("2-OMe-benzylamine", "COc1ccccc1CN"),
        ("(R)-1-phenylethylamine", "C[C@H](N)c1ccccc1"), ("(S)-1-(4-F-Ph)ethylamine", "C[C@@H](N)c1ccc(F)cc1"),
        ("(2-oxopyrrolidin-1-yl)PrNH2", "O=C1CCCN1CCCN"), ("(morpholino)ethylamine-amide-clean", "O=C1COCCN1"),
    ]
    # Add N-methylated variants of compact primary amines for tertiary-amide cooling diversity (like WS-12/Cryosim!)
    extra_nme = []
    for nm, sm in aliph_amines[:45]:
        m = Chem.MolFromSmiles(sm)
        if m and sm.startswith("N") and not sm.startswith("NC(=O)"):
            extra_nme.append((f"N-Me-{nm}", "C" + sm))
    amines.extend(aliph_amines + extra_nme)

    # Deduplicate valid amines
    valid_amines = []
    seen_a = set()
    for nm, sm in amines:
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        cs = Chem.MolToSmiles(m, isomericSmiles=True)
        if cs not in seen_a and Descriptors.MolWt(m) <= 210:
            seen_a.add(cs)
            valid_amines.append((nm, cs, m))

    # Also build chiral menthyl/isopulegyl alcohol & amine cores for Reactions 2 & 3!
    alcohol_cores = [
        ("L_Menthol", "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C"),
        ("L_Isopulegol", "C=C(C)[C@H]1CC[C@@H](C)C[C@@H]1O"),
        ("L_Borneol", "CC1(C)[C@@H]2CC[C@@]1(C)[C@@H](O)C2"),
        ("D_Fenchol", "CC1(C)[C@H](O)[C@@]2(C)CC[C@H]1C2"),
    ]
    amine_cores = [
        ("L_Menthylamine", "C[C@@H]1CC[C@H]([C@@H](C1)N)C(C)C"),
        ("L_Bornylamine", "CC1(C)[C@@H]2CC[C@@]1(C)[C@@H](N)C2"),
        ("WS23_Amine", "CC(C)C(C)(C)CN"),
    ]
    polar_acids = [
        ("glycolic", "OCC(=O)O"), ("L-lactic", "C[C@H](O)C(=O)O"), ("3-OH-propanoic", "OCCC(=O)O"),
        ("methoxyacetic", "COCC(=O)O"), ("ethoxyacetic", "CCOCC(=O)O"), ("2-OH-isobutyric", "CC(C)(O)C(=O)O"),
        ("nicotinic", "O=C(O)c1cccnc1"), ("isonicotinic", "O=C(O)c1ccncc1"), ("picolinic", "O=C(O)c1ccccn1"),
        ("2-OH-nicotinic", "O=C(O)c1cccnc1O"), ("6-OMe-nicotinic", "COc1ccc(C(=O)O)cn1"),
        ("pyrazine-2-COOH", "O=C(O)c1cnccn1"), ("pyrimidine-5-COOH", "O=C(O)c1cncnc1"),
        ("1-Me-pyrazole-4-COOH", "Cn1cc(C(=O)O)cn1"), ("5-Me-isoxazole-3-COOH", "Cc1cc(C(=O)O)no1"),
        ("2-furoic", "O=C(O)c1ccco1"), ("3-furoic", "O=C(O)c1ccoc1"), ("THP-4-COOH", "O=C(O)C1CCOCC1"),
        ("oxetane-3-COOH", "O=C(O)C1COC1"), ("4-OH-benzoic", "O=C(O)c1ccc(O)cc1"),
        ("4-OMe-benzoic", "COc1ccc(C(=O)O)cc1"), ("3-OH-benzoic", "O=C(O)c1cccc(O)c1"),
        ("4-F-benzoic", "O=C(O)c1ccc(F)cc1"), ("4-CN-benzoic", "N#Cc1ccc(C(=O)O)cc1"),
        ("4-CONH2-benzoic", "NC(=O)c1ccc(C(=O)O)cc1"), ("4-MeSO2-benzoic", "CS(=O)(=O)c1ccc(C(=O)O)cc1"),
        ("3-OH-4-OMe-benzoic", "COc1ccc(C(=O)O)cc1O"), ("2-OH-4-OMe-benzoic", "COc1ccc(C(=O)O)c(O)c1"),
        ("Ac-Gly", "CC(=O)NCC(=O)O"), ("pyroglutamic", "O=C1CC[C@H](C(=O)O)N1"),
        ("succinamic", "NC(=O)CCC(=O)O"), ("cyclopropane-COOH", "O=C(O)C1CC1"),
        ("1-OH-cyclopropane-COOH", "O=C(O)C1(O)CC1"), ("3-OH-cyclobutane-COOH", "O=C(O)C1CC(O)C1"),
        ("3,3-diF-cyclobutane-COOH", "O=C(O)C1CC(F)(F)C1"), ("2-pyridylacetic", "O=C(O)Cc1ccccn1"),
        ("3-pyridylacetic", "O=C(O)Cc1cccnc1"), ("4-OH-phenylacetic", "O=C(O)Cc1ccc(O)cc1"),
        ("4-OMe-phenylacetic", "COc1ccc(CC(=O)O)cc1"), ("(2-oxopyrrolidin-1-yl)AcOH", "O=C1CCCN1CC(=O)O"),
    ]

    seen_ik = set()
    candidates: list[dict[str, Any]] = []

    def try_add(prod: Chem.Mol, family: str, rxn_name: str, r1_name: str, r1_smi: str, r2_name: str, r2_smi: str) -> None:
        try:
            Chem.SanitizeMol(prod)
        except Exception:
            return
        mw = Descriptors.MolWt(prod)
        if not (195.0 <= mw <= 385.0):
            return
        clogp = Descriptors.MolLogP(prod)
        if not (0.8 <= clogp <= 4.4):
            return
        tpsa = Descriptors.TPSA(prod)
        if not (20.0 <= tpsa <= 95.0):
            return
        if MEDCHEM_FILTER.HasMatch(prod):
            return
        if any(prod.HasSubstructMatch(pt) for pt in PHOTOTOX_SMARTS):
            return
        if mod02.count_cationic_or_basic_n(prod) > 0:
            return
        ik = Chem.MolToInchiKey(prod)
        if ik in seen_ik:
            return
        seen_ik.add(ik)
        candidates.append({
            "smiles": Chem.MolToSmiles(prod, isomericSmiles=True),
            "inchikey": ik,
            "family": family,
            "reaction": rxn_name,
            "reactant_1_name": r1_name,
            "reactant_1_smiles": r1_smi,
            "reactant_2_name": r2_name,
            "reactant_2_smiles": r2_smi,
        })

    # Enumerate Reaction 1 (Acid cores x Valid commercial amines) -> ~25,000+!
    for c_id, c_smi, c_desc in acid_cores:
        mc = Chem.MolFromSmiles(c_smi)
        if mc is None:
            continue
        for a_nm, a_smi, ma in valid_amines:
            prods = rxn_amide.RunReactants((mc, ma))
            if prods:
                try_add(prods[0][0], c_id, "1-step HATU/EDC Amide Coupling", c_desc, c_smi, a_nm, a_smi)

    # Enumerate Reaction 2 (Chiral alcohol cores x Polar acids -> soft esters)
    for alc_nm, alc_smi in alcohol_cores:
        ma = Chem.MolFromSmiles(alc_smi)
        for ac_nm, ac_smi in polar_acids:
            mc = Chem.MolFromSmiles(ac_smi)
            if ma and mc:
                prods = rxn_ester.RunReactants((ma, mc))
                if prods:
                    try_add(prods[0][0], f"ESTER_{alc_nm}", "1-step Steglich/EDC Esterification", alc_nm, alc_smi, ac_nm, ac_smi)

    # Enumerate Reaction 3 (Chiral cooling amines x Polar acids -> Reverse Amides, AND x Valid amines -> Ureas!)
    for am_nm, am_smi in amine_cores:
        m_am = Chem.MolFromSmiles(am_smi)
        if m_am is None:
            continue
        for ac_nm, ac_smi in polar_acids:
            mc = Chem.MolFromSmiles(ac_smi)
            if mc:
                prods = rxn_amide.RunReactants((mc, m_am))
                if prods:
                    try_add(prods[0][0], f"REVAMIDE_{am_nm}", "1-step Reverse Amide Coupling", ac_nm, ac_smi, am_nm, am_smi)
        for a_nm, a_smi, ma2 in valid_amines[:600]:
            prods = rxn_urea.RunReactants((m_am, ma2))
            if prods:
                try_add(prods[0][0], f"UREA_{am_nm}", "1-step CDI Urea Synthesis", am_nm, am_smi, a_nm, a_smi)

    return candidates


def _build_track_b_mrgprx2() -> list[dict[str, Any]]:
    """Enumerate >=25,000 synthesizable 1-step non-cationic topical & soft-drug MRGPRX2 antagonist candidates."""
    rxn_amide = AllChem.ReactionFromSmarts("[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[C:1](=[O:2])[N:3]")
    rxn_sulf = AllChem.ReactionFromSmarts("[S:1](=[O:2])(=[O:3])Cl.[N;H2,H1;!$(NC=O);!$(NS=O):4]>>[S:1](=[O:2])(=[O:3])[N:4]")
    rxn_snar = AllChem.ReactionFromSmarts("[c:1]Cl.[N;H2,H1;!$(NC=O);!$(NS=O):2]>>[c:1][N:2]")

    # 28 compact heterobicyclic / biaryl acids inspired by MRGPRX2 antagonists (EP262, C9, Ogasawara, PSB-172656)
    het_acids = [
        ("B_Indazole3COOH", "O=C(O)c1n[nH]c2ccccc12", "1H-indazole-3-carboxylic acid"),
        ("B_1MeIndazole3COOH", "Cn1nc(C(=O)O)c2ccccc21", "1-methyl-1H-indazole-3-carboxylic acid"),
        ("B_5FIndazole3COOH", "O=C(O)c1n[nH]c2ccc(F)cc12", "5-fluoro-1H-indazole-3-carboxylic acid"),
        ("B_ImidazoPyr2COOH", "O=C(O)c1cn2ccccc2n1", "imidazo[1,2-a]pyridine-2-carboxylic acid"),
        ("B_PyrazoloPyrim3COOH", "O=C(O)c1cnn2cccnc12", "pyrazolo[1,5-a]pyrimidine-3-carboxylic acid"),
        ("B_2OxoQuin3COOH", "O=C(O)c1cc2ccccc2[nH]c1=O", "2-oxo-1,2-dihydroquinoline-3-carboxylic acid"),
        ("B_Benzothiophene2COOH", "O=C(O)c1cc2ccccc2s1", "1-benzothiophene-2-carboxylic acid"),
        ("B_Benzofuran2COOH", "O=C(O)c1cc2ccccc2o1", "1-benzofuran-2-carboxylic acid"),
        ("B_5FBenzofuran2COOH", "O=C(O)c1cc2cc(F)ccc2o1", "5-fluoro-1-benzofuran-2-carboxylic acid"),
        ("B_Indole2COOH", "O=C(O)c1cc2ccccc2[nH]1", "1H-indole-2-carboxylic acid"),
        ("B_1MeIndole3COOH", "Cn1cc(C(=O)O)c2ccccc21", "1-methyl-1H-indole-3-carboxylic acid"),
        ("B_5OMeIndole2COOH", "COc1ccc2[nH]c(C(=O)O)cc2c1", "5-methoxy-1H-indole-2-carboxylic acid"),
        ("B_Quinoline2COOH", "O=C(O)c1ccc2ccccc2n1", "quinoline-2-carboxylic acid"),
        ("B_Quinoxaline2COOH", "O=C(O)c1cnc2ccccc2n1", "quinoxaline-2-carboxylic acid"),
        ("B_Benzodioxine6COOH", "O=C(O)c1ccc2c(c1)OCCO2", "2,3-dihydro-1,4-benzodioxine-6-carboxylic acid"),
        ("B_Benzodioxole5COOH", "O=C(O)c1ccc2c(c1)OCO2", "1,3-benzodioxole-5-carboxylic acid"),
        ("B_DHBenzofuran5COOH", "O=C(O)c1ccc2c(c1)CCO2", "2,3-dihydro-1-benzofuran-5-carboxylic acid"),
        ("B_2PhPyrim5COOH", "O=C(O)c1cnc(-c2ccccc2)nc1", "2-phenylpyrimidine-5-carboxylic acid"),
        ("B_5PhIsox3COOH", "O=C(O)c1cc(-c2ccccc2)on1", "5-phenylisoxazole-3-carboxylic acid"),
        ("B_1PhPyraz4COOH", "O=C(O)c1cnn(-c2ccccc2)c1", "1-phenyl-1H-pyrazole-4-carboxylic acid"),
        ("B_2PhOxaz4COOH", "O=C(O)c1coc(-c2ccccc2)n1", "2-phenyloxazole-4-carboxylic acid"),
        ("B_4Pyr2Benzoic", "O=C(O)c1ccc(-c2ccccn2)cc1", "4-(pyridin-2-yl)benzoic acid"),
        ("B_3PhenoxyBenzoic", "O=C(O)c1cccc(Oc2ccccc2)c1", "3-phenoxybenzoic acid"),
        ("B_4F3OMeBenzoic", "COc1cc(C(=O)O)ccc1F", "4-fluoro-3-methoxybenzoic acid"),
        ("B_2Cl4FBenzoic", "O=C(O)c1ccc(F)cc1Cl", "2-chloro-4-fluorobenzoic acid"),
        ("B_5Cl2OMeBenzoic", "COc1ccc(Cl)cc1C(=O)O", "5-chloro-2-methoxybenzoic acid"),
        ("B_Chromone2COOH", "O=C(O)c1cc(=O)c2ccccc2o1", "4-oxo-4H-chromene-2-carboxylic acid"),
        ("B_7Azaindole3COOH", "O=C(O)c1c[nH]c2ncccc12", "1H-pyrrolo[2,3-b]pyridine-3-carboxylic acid"),
    ]
    sulf_chlorides = [
        ("BSULF_1MeIndaz5", "Cn1ncc2cc(S(=O)(=O)Cl)ccc21", "1-methyl-1H-indazole-5-sulfonyl chloride"),
        ("BSULF_Benzothio3", "O=S(=O)(Cl)c1csc2ccccc12", "1-benzothiophene-3-sulfonyl chloride"),
        ("BSULF_Benzodiox6", "O=S(=O)(Cl)c1ccc2c(c1)OCCO2", "2,3-dihydro-1,4-benzodioxine-6-sulfonyl chloride"),
        ("BSULF_4CNPh", "N#Cc1ccc(S(=O)(=O)Cl)cc1", "4-cyanobenzenesulfonyl chloride"),
        ("BSULF_3CF3Ph", "O=S(=O)(Cl)c1cccc(C(F)(F)F)c1", "3-(trifluoromethyl)benzenesulfonyl chloride"),
        ("BSULF_4OMe3FPh", "COc1ccc(S(=O)(=O)Cl)cc1F", "3-fluoro-4-methoxybenzenesulfonyl chloride"),
        ("BSULF_Quin8", "O=S(=O)(Cl)c1cccc2cccnc12", "quinoline-8-sulfonyl chloride"),
    ]
    snar_cores = [
        ("BSNAR_67diOMeQuinaz", "COc1cc2ncnc(Cl)c2cc1OC", "4-chloro-6,7-dimethoxyquinazoline"),
        ("BSNAR_2Cl4PhPyrim", "Clc1nccc(-c2ccccc2)n1", "2-chloro-4-phenylpyrimidine"),
        ("BSNAR_2ClBenzoxaz", "Clc1nc2ccccc2o1", "2-chlorobenzoxazole"),
        ("BSNAR_2ClBenzothiaz", "Clc1nc2ccccc2s1", "2-chlorobenzothiazole"),
        ("BSNAR_4ClFuroPyrim", "Clc1ncnc2ccoc12", "4-chlorofuro[3,2-d]pyrimidine"),
        ("BSNAR_4Cl2MeQuinaz", "Cc1nc2ccccc2c(Cl)n1", "4-chloro-2-methylquinazoline"),
    ]

    # Build >=1,000 neutral commercial amines + esterase-labile SOFT-DRUG amino-esters!
    b_amines: list[tuple[str, str]] = []
    # (a) Soft-drug amino-esters (rapid plasma esterase hydrolysis -> polar inactive acid!)
    soft_esters = [
        ("SOFT_Gly_OMe", "COC(=O)CN"), ("SOFT_Gly_OEt", "CCOC(=O)CN"), ("SOFT_Gly_OiPr", "CC(C)OC(=O)CN"),
        ("SOFT_Gly_OEtOMe", "COCCOC(=O)CN"), ("SOFT_L_Ala_OMe", "COC(=O)[C@H](C)N"), ("SOFT_L_Ala_OEt", "CCOC(=O)[C@H](C)N"),
        ("SOFT_bAla_OMe", "COC(=O)CCN"), ("SOFT_bAla_OEt", "CCOC(=O)CCN"), ("SOFT_GABA_OMe", "COC(=O)CCCN"),
        ("SOFT_Aib_OMe", "COC(=O)C(C)(C)N"), ("SOFT_L_Pro_OMe", "COC(=O)[C@@H]1CCCN1"), ("SOFT_L_Pro_OEt", "CCOC(=O)[C@@H]1CCCN1"),
        ("SOFT_Azet2_OMe", "COC(=O)C1CCN1"), ("SOFT_Isonipec_OMe", "COC(=O)C1CCNCC1"), ("SOFT_Isonipec_OEt", "CCOC(=O)C1CCNCC1"),
        ("SOFT_Nipec_OMe", "COC(=O)C1CCCNC1"), ("SOFT_4NH2Benz_OMe", "COC(=O)c1ccc(N)cc1"), ("SOFT_4NH2Benz_OEt", "CCOC(=O)c1ccc(N)cc1"),
        ("SOFT_3NH2Benz_OMe", "COC(=O)c1cccc(N)c1"), ("SOFT_3NH2Benz_OEt", "CCOC(=O)c1cccc(N)c1"),
        ("SOFT_4NH2_2F_Benz_OMe", "COC(=O)c1ccc(N)cc1F"), ("SOFT_4NH2_3F_Benz_OMe", "COC(=O)c1ccc(N)c(F)c1"),
        ("SOFT_4NH2_3OMe_Benz_OMe", "COC(=O)c1ccc(N)c(OC)c1"), ("SOFT_5NH2Nicot_OMe", "COC(=O)c1ccc(N)cn1"),
        ("SOFT_6NH2Nicot_OMe", "COC(=O)c1ccc(N)nc1"), ("SOFT_2NH2Thiophene3_OMe", "COC(=O)c1ccsc1N"),
        ("SOFT_3NH2Pyraz4_OMe", "COC(=O)c1cn[nH]c1N"), ("SOFT_4NH2PhAc_OMe", "COC(=O)Cc1ccc(N)cc1"),
        ("SOFT_3NH2PhAc_OMe", "COC(=O)Cc1cccc(N)c1"), ("SOFT_L_Val_OMe", "COC(=O)[C@H](N)C(C)C"),
        ("SOFT_L_Ser_OMe", "COC(=O)[C@H](N)CO"), ("SOFT_Sarcosine_OMe", "CNCC(=O)OC"), ("SOFT_Sarcosine_OEt", "CNCC(=O)OCC"),
        ("SOFT_1NH2CyPr_OMe", "COC(=O)C1(N)CC1"), ("SOFT_1NH2CyBu_OMe", "COC(=O)C1(N)CCC1"),
        ("SOFT_4NH2CyHex_OMe", "COC(=O)C1CCC(N)CC1"), ("SOFT_3OH_Pro_OMe", "COC(=O)[C@@H]1C[C@H](O)CN1"),
        ("SOFT_4NH2CH2Benz_OMe", "COC(=O)c1ccc(CN)cc1"), ("SOFT_3NH2CH2Benz_OMe", "COC(=O)c1cccc(CN)c1"),
    ]
    b_amines.extend(soft_esters)

    # (b) Diverse neutral anilines, heteroarylamines, benzylamines, & compact cyclic secondary amines
    subs_a = ["", "F", "Cl", "C", "CC", "OC", "OCC", "O", "C#N", "C(F)(F)F", "OC(F)F", "S(=O)(=O)C", "C(=O)N", "CO", "NC(=O)C", "C(=O)OC"]
    subs_b = ["", "F", "Cl", "C", "OC", "C#N"]
    for i, s1 in enumerate(subs_a):
        for j, s2 in enumerate(subs_b):
            if not s1 and not s2:
                b_amines.append(("aniline", "Nc1ccccc1"))
            elif s1 and not s2:
                b_amines.append((f"4-{s1}-anil", f"Nc1ccc({s1})cc1"))
                b_amines.append((f"3-{s1}-anil", f"Nc1cccc({s1})c1"))
                b_amines.append((f"2-{s1}-anil", f"Nc1ccccc1({s1})"))
                b_amines.append((f"4-{s1}-benzylNH2", f"NCc1ccc({s1})cc1"))
                b_amines.append((f"3-{s1}-benzylNH2", f"NCc1cccc({s1})c1"))
                b_amines.append((f"2-NH2-5-{s1}-pyr", f"Nc1ccc({s1})cn1"))
            elif s1 and s2:
                b_amines.append((f"4-{s1}-3-{s2}-anil", f"Nc1ccc({s1})c({s2})c1"))
                b_amines.append((f"3-{s1}-5-{s2}-anil", f"Nc1cc({s1})cc({s2})c1"))
                b_amines.append((f"2-{s2}-4-{s1}-anil", f"Nc1c({s2})cc({s1})cc1"))
                b_amines.append((f"4-{s1}-3-{s2}-benzylNH2", f"NCc1ccc({s1})c({s2})c1"))
                b_amines.append((f"3-{s1}-5-{s2}-benzylNH2", f"NCc1cc({s1})cc({s2})c1"))

    b_het = [
        ("2-NH2-pyr", "Nc1ccccn1"), ("3-NH2-pyr", "Nc1cccnc1"), ("4-NH2-pyr", "Nc1ccncc1"),
        ("5-F-2-NH2-pyr", "Fc1ccc(N)nc1"), ("5-Cl-2-NH2-pyr", "Clc1ccc(N)nc1"), ("5-CN-2-NH2-pyr", "N#Cc1ccc(N)nc1"),
        ("5-OMe-2-NH2-pyr", "COc1ccc(N)nc1"), ("6-OMe-3-NH2-pyr", "COc1ccc(N)cn1"), ("6-F-3-NH2-pyr", "Fc1ccc(N)cn1"),
        ("2-NH2-pyrim", "Nc1ncccn1"), ("5-F-2-NH2-pyrim", "Fc1cnc(N)nc1"), ("4-OMe-2-NH2-pyrim", "COc1cc(N)ncn1"),
        ("2-NH2-pyraz", "Nc1cnccn1"), ("3-NH2-1Me-pyraz", "Cn1ccc(N)n1"), ("4-NH2-1Me-pyraz", "Cn1cc(N)cn1"),
        ("3-NH2-5Me-isox", "Cc1cc(N)no1"), ("5-NH2-3Me-isox", "Cc1cc(N)on1"), ("2-NH2-thiazole", "Nc1nccs1"),
        ("2-NH2-4Me-thiazole", "Cc1csc(N)n1"), ("2-NH2-oxazole", "Nc1ncco1"),
        ("4-F-benzylNH2", "Fc1ccc(CN)cc1"), ("3-F-benzylNH2", "Fc1cccc(CN)c1"), ("4-CN-benzylNH2", "N#Cc1ccc(CN)cc1"),
        ("4-OMe-benzylNH2", "COc1ccc(CN)cc1"), ("3-OMe-benzylNH2", "COc1cccc(CN)c1"), ("2-OMe-benzylNH2", "COc1ccccc1CN"),
        ("3,4-diF-benzylNH2", "Fc1ccc(CN)cc1F"), ("2-pyr-CH2NH2", "NCc1ccccn1"), ("3-pyr-CH2NH2", "NCc1cccnc1"),
        ("4-pyr-CH2NH2", "NCc1ccncc1"), ("morpholine", "C1COCCN1"), ("2,6-diMe-morph", "CC1CNCC(C)O1"),
        ("thiomorph-SO2", "O=S1(=O)CCNCC1"), ("4-F-piperid", "FC1CCNCC1"), ("4,4-diF-piperid", "FC1(F)CCNCC1"),
        ("4-OH-piperid", "OC1CCNCC1"), ("4-CN-piperid", "N#CC1CCNCC1"), ("4-OMe-piperid", "COC1CCNCC1"),
        ("3-F-pyrrolid", "FC1CCNC1"), ("3,3-diF-pyrrolid", "FC1(F)CCNC1"), ("3-OH-pyrrolid", "OC1CCNC1"),
        ("3-F-azetid", "FC1CNC1"), ("3,3-diF-azetid", "FC1(F)CNC1"), ("3-OMe-azetid", "COC1CNC1"),
        ("2-oxa-6-azaspiro33", "C1OC2(C1)CNC2"), ("indoline", "c1ccc2c(c1)CCN2"), ("5-F-indoline", "Fc1ccc2c(c1)CCN2"),
        ("1,2,3,4-THQ", "c1ccc2c(c1)CCCN2"), ("1,2,3,4-THIQ", "c1ccc2c(c1)CCNC2"), ("isoindoline", "c1ccc2c(c1)CNC2"),
        ("2-OMe-EtNH2", "COCCN"), ("2,2,2-triF-EtNH2", "NCC(F)(F)F"), ("cyclopropNH2", "NC1CC1"),
        ("cyclobutNH2", "NC1CCC1"), ("3,3-diF-cyclobutNH2", "NC1CC(F)(F)C1"), ("THP-4-NH2", "NC1CCOCC1"),
        ("oxetane-3-NH2", "NC1COC1"), ("1-Me-pyrazol-4-CH2NH2", "Cn1cc(CN)cn1"),
        ("2-OH-EtNH2", "NCCO"), ("3-OH-PrNH2", "NCCCO"), ("(S)-1-(4-F-Ph)EtNH2", "C[C@@H](N)c1ccc(F)cc1"),
        ("(R)-1-(4-F-Ph)EtNH2", "C[C@H](N)c1ccc(F)cc1"), ("2-(4-F-Ph)EtNH2", "Fc1ccc(CCN)cc1"),
    ]
    b_amines.extend(b_het)

    valid_b_amines = []
    seen_b = set()
    for nm, sm in b_amines:
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        cs = Chem.MolToSmiles(m, isomericSmiles=True)
        if cs not in seen_b and Descriptors.MolWt(m) <= 220:
            seen_b.add(cs)
            valid_b_amines.append((nm, cs, m))

    seen_ik = set()
    candidates: list[dict[str, Any]] = []

    def try_add(prod: Chem.Mol, family: str, rxn_name: str, r1_name: str, r1_smi: str, r2_name: str, r2_smi: str) -> None:
        try:
            Chem.SanitizeMol(prod)
        except Exception:
            return
        mw = Descriptors.MolWt(prod)
        if not (220.0 <= mw <= 385.0):
            return
        clogp = Descriptors.MolLogP(prod)
        if not (1.2 <= clogp <= 4.1):
            return
        tpsa = Descriptors.TPSA(prod)
        if not (30.0 <= tpsa <= 90.0):
            return
        if rdMolDescriptors.CalcNumHBD(prod) > 2:
            return
        if rdMolDescriptors.CalcNumRotatableBonds(prod) > 7:
            return
        # STRICT NON-CATIONIC GUARD: zero aliphatic basic amines, quaternary cations, or amidines/guanidines!
        if mod02.count_cationic_or_basic_n(prod) > 0:
            return
        if MEDCHEM_FILTER.HasMatch(prod):
            return
        if any(prod.HasSubstructMatch(pt) for pt in PHOTOTOX_SMARTS):
            return
        ik = Chem.MolToInchiKey(prod)
        if ik in seen_ik:
            return
        seen_ik.add(ik)
        candidates.append({
            "smiles": Chem.MolToSmiles(prod, isomericSmiles=True),
            "inchikey": ik,
            "family": family,
            "reaction": rxn_name,
            "reactant_1_name": r1_name,
            "reactant_1_smiles": r1_smi,
            "reactant_2_name": r2_name,
            "reactant_2_smiles": r2_smi,
            "is_soft_drug": bool(prod.HasSubstructMatch(SOFT_ESTER_SMARTS)),
        })

    # B1: Heterobicyclic / Biaryl Amides (~22,000+)
    for c_id, c_smi, c_desc in het_acids:
        mc = Chem.MolFromSmiles(c_smi)
        if mc is None:
            continue
        for a_nm, a_smi, ma in valid_b_amines:
            prods = rxn_amide.RunReactants((mc, ma))
            if prods:
                try_add(prods[0][0], c_id, "1-step HATU/EDC Amide Coupling", c_desc, c_smi, a_nm, a_smi)

    # B2: Compact Sulfonamides (~5,000+)
    for s_id, s_smi, s_desc in sulf_chlorides:
        ms = Chem.MolFromSmiles(s_smi)
        if ms is None:
            continue
        for a_nm, a_smi, ma in valid_b_amines[:700]:
            prods = rxn_sulf.RunReactants((ms, ma))
            if prods:
                try_add(prods[0][0], s_id, "1-step Sulfonamide Coupling (DIPEA/DCM)", s_desc, s_smi, a_nm, a_smi)

    # B3: Compact SNAr Heterocycles (~4,000+)
    for q_id, q_smi, q_desc in snar_cores:
        mq = Chem.MolFromSmiles(q_smi)
        if mq is None:
            continue
        for a_nm, a_smi, ma in valid_b_amines[:700]:
            prods = rxn_snar.RunReactants((mq, ma))
            if prods:
                try_add(prods[0][0], q_id, "1-step SNAr Heteroarylation (DIPEA/DMSO)", q_desc, q_smi, a_nm, a_smi)

    return candidates


# ==============================================================================
# 3. Module 02 Ensemble Inference Engine (Fast GBDT Stage-1 + Full GNN+GBDT Stage-2)
# ==============================================================================
def load_model_bundles() -> dict[str, dict[str, Any]]:
    names = {
        "TRPM8_POLARITY": "trpm8_polarity_ensemble.pkl",
        "TRPM8_pEC50": "trpm8_pec50_ensemble.pkl",
        "CHRM3_pKi": "chrm3_pki_ensemble.pkl",
        "HRH1_pKi": "hrh1_pki_ensemble.pkl",
        "hERG_pIC50": "herg_pic50_ensemble.pkl",
    }
    bundles = {}
    for k, fn in names.items():
        with open(MODELS / fn, "rb") as f:
            bundles[k] = pickle.load(f)
    return bundles


def predict_gbdt_fast(bundle: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast 5-fold LightGBM + XGBoost prediction (used for Stage-1 25,607-molecule triage)."""
    is_bin = bundle["task_type"] == "binary"
    preds = []
    for fm in bundle["fold_models"]:
        if is_bin:
            p_lgb = fm["lgb"].predict_proba(X)[:, 1]
            p_xgb = fm["xgb"].predict_proba(X)[:, 1]
        else:
            p_lgb = fm["lgb"].predict(X)
            p_xgb = fm["xgb"].predict(X)
        preds.append(0.5 * p_lgb + 0.5 * p_xgb)
    arr = np.vstack(preds)
    return arr.mean(axis=0), arr.std(axis=0)


def predict_full_ensemble(
    bundle: dict[str, Any], smiles_list: list[str], X: np.ndarray, fps: list[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 5-fold unweighted (1/3 each) CUDA EdgeGINE + LightGBM + XGBoost ensemble + epistemic std + max Tanimoto AD."""
    is_bin = bundle["task_type"] == "binary"
    graphs = [mod02.mol_to_graph(s) for s in smiles_list]
    node_dim = graphs[0]["x"].shape[1]
    edge_dim = graphs[0]["e"].shape[1]
    glob_dim = graphs[0]["g"].shape[0]

    gnn_folds = []
    lgb_folds = []
    xgb_folds = []
    for fm in bundle["fold_models"]:
        # GNN (exact Module 02 architecture: hidden=160, layers=4, dropout=0.22)
        ckpt = fm["gnn"]
        model = mod02.EdgeGINE(node_dim=node_dim, edge_dim=edge_dim, glob_dim=glob_dim, hidden=160, layers=4, dropout=0.22).to(DEVICE)
        model.load_state_dict({k: v.to(DEVICE) for k, v in ckpt["state_dict"].items()})
        model.eval()
        scaler = ckpt["scaler"]
        scaled_graphs = [
            {**gr, "g": scaler.transform(gr["g"].reshape(1, -1))[0].astype(np.float32)}
            for gr in graphs
        ]
        gp = []
        with torch.no_grad():
            for st in range(0, len(scaled_graphs), 256):
                batch = mod02.collate_graphs(scaled_graphs[st : st + 256])
                logits = model(batch)
                if is_bin:
                    logits = torch.sigmoid(logits)
                gp.append(logits.cpu().numpy())
        gnn_folds.append(np.concatenate(gp))
        # LGB + XGB
        if is_bin:
            lgb_folds.append(fm["lgb"].predict_proba(X)[:, 1])
            xgb_folds.append(fm["xgb"].predict_proba(X)[:, 1])
        else:
            lgb_folds.append(fm["lgb"].predict(X))
            xgb_folds.append(fm["xgb"].predict(X))

    p_gnn = np.mean(gnn_folds, axis=0)
    p_lgb = np.mean(lgb_folds, axis=0)
    p_xgb = np.mean(xgb_folds, axis=0)
    ens = (p_gnn + p_lgb + p_xgb) / 3.0
    epistemic_std = np.std(np.vstack([p_gnn, p_lgb, p_xgb]), axis=0)

    # Exact max Tanimoto similarity (ECFP4) to ChEMBL training set (novelty / applicability domain!)
    train_fps = bundle["train_fps"]
    max_tani = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in fps], dtype=np.float32)
    return ens, epistemic_std, max_tani


def max_tanimoto_to_smiles(fps: list[Any], ref_smiles: list[str]) -> np.ndarray:
    ref_fps = []
    for s in ref_smiles:
        m = Chem.MolFromSmiles(s)
        if m:
            ref_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    if not ref_fps:
        return np.zeros(len(fps), dtype=np.float32)
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)) for fp in fps], dtype=np.float32)


def select_scaffold_diverse(items: list[dict[str, Any]], score_key: str, n_target: int, max_per_scaffold: int = 3) -> list[dict[str, Any]]:
    """Select top-scoring candidates while enforcing strict Bemis-Murcko scaffold diversity."""
    ranked = sorted(items, key=lambda d: d[score_key], reverse=True)
    scaff_cnt: dict[str, int] = {}
    chosen = []
    for it in ranked:
        mol = Chem.MolFromSmiles(it["smiles"])
        sc = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)) if mol else ""
        if scaff_cnt.get(sc, 0) >= max_per_scaffold:
            continue
        scaff_cnt[sc] = scaff_cnt.get(sc, 0) + 1
        it["murcko_scaffold"] = sc
        chosen.append(it)
        if len(chosen) >= n_target:
            break
    return chosen


# ==============================================================================
# 4. Byte-Identical Receptor Alignment & GPU 3D-CNN GNINA v1.3 Docking Engine
# ==============================================================================
def export_aligned_receptors_via_mod05() -> dict[str, dict[str, Any]]:
    """Call Module 05's exact extract_and_align_receptor + native ligand extraction
    so GNINA docking receptors are 100% identical in coordinate frame to explicit-POPC-bilayer OpenMM MD!"""
    helper = f'''
import json, sys, numpy as np
from pathlib import Path
from rdkit import Chem
import importlib.util

root = Path("{ROOT}").resolve()
def rel(p):
    if p is None: return None
    pp = Path(p).resolve()
    try: return pp.relative_to(root).as_posix()
    except ValueError: return pp.as_posix()

spec = importlib.util.spec_from_file_location("mod05", "{MOD05_SCRIPT}")
m5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m5)

raw_pdb = Path("{RAW}/pdb")
rec_dir = Path("{REC_DIR}")
pose_dir = Path("{POSE_DIR}")

specs = [
    ("MRGPRX2_7S8O", raw_pdb / "7S8O.cif", "8IU", "F", "C[NH+](C)[C@@H]1CCN(C1)c2cc(nc3n2ncc3)c4ccccc4"),
    ("MRGPRX2_9WVX", raw_pdb / "9WVX.cif", None, None, None),
    ("TRPM8_9PB5_WT", raw_pdb / "9PB5.cif", "XUQ", "E", "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C"),
    ("CHRM3_4U15", raw_pdb / "4U15.cif", "0HK", "C", "C[N+]1([C@@H]2CC(C[C@H]1[C@H]3[C@@H]2O3)OC(=O)C(c4cccs4)(c5cccs5)O)C"),
]

info = {{}}
for rk, cif, resn, chn, smi in specs:
    out_pdb = rec_dir / f"{{rk}}.pdb"
    rot, center, pk_al = m5.extract_and_align_receptor(cif, rk, out_pdb, mutate_r842a=False)
    box_center = pk_al.tolist()
    native_sdf = None
    if resn and smi:
        om, rm, cA = m5.prepare_ligand_off(smi, None, cif, resn, chn, rot, center)
        native_sdf_p = pose_dir / f"{{rk}}__native_{{resn}}.sdf"
        w = Chem.SDWriter(str(native_sdf_p))
        rm.SetProp("_Name", f"{{rk}}_native_{{resn}}")
        w.write(rm)
        w.close()
        native_sdf = rel(native_sdf_p)
        heavy_c = np.array([cA[i] for i in range(rm.GetNumAtoms()) if rm.GetAtomWithIdx(i).GetAtomicNum() > 1])
        box_center = heavy_c.mean(axis=0).tolist()
    info[rk] = {{
        "pdb": rel(out_pdb),
        "box_center": [round(float(x), 3) for x in box_center],
        "native_sdf": native_sdf,
        "native_smiles": smi,
        "rot": rot.tolist(),
        "center": center.tolist(),
    }}
Path("{REC_DIR}/receptors_manifest.json").write_text(json.dumps(info, indent=2))
print("EXPORTED_OK")
'''
    env = {**os.environ, "MPLBACKEND": "Agg"}
    r = subprocess.run([MD_PYTHON, "-c", helper], env=env, capture_output=True, text=True)
    if r.returncode != 0 or "EXPORTED_OK" not in r.stdout:
        raise RuntimeError(f"Receptor export failed:\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")
    return json.loads((REC_DIR / "receptors_manifest.json").read_text(encoding="utf-8"))


def export_6nr2_ws12_pose(rec_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Superpose experimental 6NR2 avian TRPM8 WS-12 (CCD KXS, (1R,2S,5R)) onto 9PB5 Chain A via
    conserved S1/S2/S4/TRP C-alpha helices, map into TRPM8_9PB5_WT aligned frame, and locally minimize
    with GNINA (--local_only --minimize) to clear sidechain contacts while anchoring on the cryo-EM pose."""
    ws12_smi = "C[C@@H]1CC[C@H]([C@@H](C1)C(=O)Nc2ccc(cc2)OC)C(C)C"
    tmpl = Chem.MolFromSmiles(ws12_smi)
    assert Chem.MolToInchiKey(tmpl) == "HNSGVPAAXJJOPQ-XOKHGSTOSA-N"

    def _parse_cif(path: Path) -> list[dict[str, str]]:
        cols, atoms, in_a = [], [], False
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                in_a = True
            elif in_a:
                if not s or s.startswith("#") or s.startswith("_") or s.startswith("loop_"):
                    if atoms:
                        break
                    continue
                p = s.split()
                if len(p) >= len(cols):
                    atoms.append(dict(zip(cols, p)))
        return atoms

    a9 = _parse_cif(RAW / "pdb" / "9PB5.cif")
    a6 = _parse_cif(RAW / "pdb" / "6NR2.cif")
    ca9 = {
        int(a["auth_seq_id"]): np.array([float(a["Cartn_x"]), float(a["Cartn_y"]), float(a["Cartn_z"])])
        for a in a9 if a["group_PDB"] == "ATOM" and a["label_asym_id"] == "A" and a["label_atom_id"] == "CA"
    }
    ca6 = {
        int(a["auth_seq_id"]): np.array([float(a["Cartn_x"]), float(a["Cartn_y"]), float(a["Cartn_z"])])
        for a in a6 if a["group_PDB"] == "ATOM" and a["label_asym_id"] == "A" and a["label_atom_id"] == "CA"
    }
    # Conserved S1 (+0), S2 (+0), S4 (-1), TRP (-1) helix pairs between human 9PB5 and avian 6NR2
    pairs = (
        [(r, r) for r in range(735, 756)]
        + [(r, r) for r in range(780, 810)]
        + [(r, r - 1) for r in range(836, 856)]
        + [(r, r - 1) for r in range(995, 1016)]
    )
    pairs = [(r9, r6) for r9, r6 in pairs if r9 in ca9 and r6 in ca6]
    P = np.array([ca6[r6] for _, r6 in pairs])
    Q = np.array([ca9[r9] for r9, _ in pairs])
    Pc, Qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    R69 = Vt.T @ U.T
    if np.linalg.det(R69) < 0:
        Vt[-1] *= -1
        R69 = Vt.T @ U.T
    vsld_rmsd = float(np.sqrt(np.mean(np.sum(((P - Pc) @ R69.T + Qc - Q) ** 2, axis=1))))

    # Extract 6NR2 KXS heavy atoms (Chain F) -> map into 9PB5 frame -> map into TRPM8_9PB5_WT aligned frame!
    kxs = [
        (a["label_atom_id"], a["type_symbol"], np.array([float(a["Cartn_x"]), float(a["Cartn_y"]), float(a["Cartn_z"])]))
        for a in a6 if a["group_PDB"] == "HETATM" and a["label_comp_id"] == "KXS" and a["label_asym_id"] == "F" and a["type_symbol"] != "H"
    ]
    rot_m5 = np.array(rec_info["TRPM8_9PB5_WT"]["rot"], dtype=np.float64)
    cen_m5 = np.array(rec_info["TRPM8_9PB5_WT"]["center"], dtype=np.float64)

    pdb_lines = []
    for i, (anm, el, xyz) in enumerate(kxs, 1):
        xyz_9 = (xyz - Pc) @ R69.T + Qc
        xyz_al = rot_m5 @ (xyz_9 - cen_m5)
        pdb_lines.append(
            f"HETATM{i:5d} {anm:>4s} KXS L   1    {xyz_al[0]:8.3f}{xyz_al[1]:8.3f}{xyz_al[2]:8.3f}  1.00  0.00          {el:>2s}"
        )
    pdb_lines.append("END")
    raw_rd = Chem.MolFromPDBBlock("\n".join(pdb_lines), removeHs=True, sanitize=False)
    assigned = AllChem.AssignBondOrdersFromTemplate(Chem.RemoveHs(tmpl), raw_rd)
    assigned_h = Chem.AddHs(assigned, addCoords=True)
    Chem.AssignStereochemistryFrom3D(assigned_h, replaceExistingTags=True)
    assert Chem.MolToInchiKey(Chem.RemoveHs(assigned_h)) == "HNSGVPAAXJJOPQ-XOKHGSTOSA-N", "6NR2 KXS stereo check failed!"

    raw_sdf = DOCK_DIR / "TRPM8_9PB5_WT__BM_WS12_6nr2_raw.sdf"
    out_sdf = POSE_DIR / "TRPM8_9PB5_WT__BM_WS12_6nr2.sdf"
    w = Chem.SDWriter(str(raw_sdf))
    assigned_h.SetProp("_Name", "BM_WS12_6nr2")
    w.write(assigned_h)
    w.close()

    rec_pdb = ROOT / rec_info["TRPM8_9PB5_WT"]["pdb"]
    cmd = [
        GNINA_BIN,
        "-r", str(rec_pdb),
        "-l", str(raw_sdf),
        "--local_only",
        "--minimize",
        "--cnn_scoring", "rescore",
        "--seed", "42",
        "-o", str(out_sdf),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    modes = parse_gnina_sdf(out_sdf)
    m0 = modes[0]
    # Verify (1R,2S,5R) stereochemistry preserved after local minimization
    Chem.AssignStereochemistryFrom3D(m0["mol"], replaceExistingTags=True)
    ik_post = Chem.MolToInchiKey(Chem.RemoveHs(m0["mol"]))
    assert ik_post == "HNSGVPAAXJJOPQ-XOKHGSTOSA-N", f"WS-12 stereo changed during local min: {ik_post}"
    info = {
        "source": "6NR2 (avian TRPM8 + KXS) superposed onto 9PB5 VSLD S1/S2/S4/TRP + GNINA local_only minimize",
        "vsld_ca_rmsd_A": round(vsld_rmsd, 2),
        "n_vsld_ca_pairs": len(pairs),
        "vina_kcal": m0["vina_kcal"],
        "cnn_score": m0["cnn_score"],
        "cnn_affinity_pKd": m0["cnn_affinity_pKd"],
        "inchikey_verified": ik_post,
        "pose_sdf": _rel_path(out_sdf),
    }
    print(f"  [6NR2->9PB5 WS-12] VSLD RMSD={vsld_rmsd:.2f} A | Vina={m0['vina_kcal']} | CNN={m0['cnn_score']} | IK={ik_post}", flush=True)
    return info


def protonate_for_docking(smiles: str) -> str:
    """Apply clean physiological pH 7.4 protonation (protonate aliphatic basic amines & amidines/guanidines;
    deprotonate carboxylic acids)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    if Chem.GetFormalCharge(mol) != 0:
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    rw = Chem.RWMol(mol)
    # Deprotonate carboxylic acids
    for m in rw.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=O)[OX2H1]")):
        rw.GetAtomWithIdx(m[2]).SetFormalCharge(-1)
        rw.GetAtomWithIdx(m[2]).SetNumExplicitHs(0)
    # Protonate amidines/guanidines (e.g., Metformin -> +1 monocation at pH 7.4) on imine N (=N)
    am_matches = rw.GetSubstructMatches(AMIDINE_GUANIDINE_SMARTS)
    if am_matches:
        im_idx = am_matches[0][1]
        a = rw.GetAtomWithIdx(im_idx)
        a.SetFormalCharge(1)
        a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
    # Protonate aliphatic basic amines (if any — Track B de novo has 0; agonist benchmarks have 1)
    for m in rw.GetSubstructMatches(BASIC_AMINE_SMARTS):
        a = rw.GetAtomWithIdx(m[0])
        if a.GetFormalCharge() == 0:
            a.SetFormalCharge(1)
            a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, isomericSmiles=True)
    except Exception:
        return smiles


def make_3d_sdf(smiles: str, out_sdf: Path, name: str) -> bool:
    smi_p = protonate_for_docking(smiles)
    mol = Chem.MolFromSmiles(smi_p)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    rc = AllChem.EmbedMolecule(mol, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(mol, randomSeed=42)
    if rc != 0:
        return False
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
    except Exception:
        pass
    mol.SetProp("_Name", name)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mol)
    w.close()
    return True


def parse_gnina_sdf(sdf_path: Path) -> list[dict[str, Any]]:
    """Extract Vina affinity, CNNscore (pose probability), CNNaffinity (pKd), and RDKit Mol from GNINA SDF."""
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return []
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    modes = []
    for idx, m in enumerate(suppl):
        if m is None:
            continue
        props = m.GetPropsAsDict()
        vina = float(props.get("minimizedAffinity", props.get("REMARK", 0.0)))
        cnn_score = float(props.get("CNNscore", 0.0))
        cnn_aff = float(props.get("CNNaffinity", 0.0))
        modes.append({"mode": idx + 1, "vina_kcal": round(vina, 3), "cnn_score": round(cnn_score, 4), "cnn_affinity_pKd": round(cnn_aff, 3), "mol": m})
    return modes


def dock_batch_gnina(
    receptor_pdb: Path,
    box_center: list[float],
    box_size: float,
    ligands: list[dict[str, Any]],
    tag: str,
    exhaustiveness: int = 10,
    num_modes: int = 5,
    force_redock_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Dock a batch of ligands using GPU 3D-CNN GNINA v1.3 (--cnn_scoring rescore), returning top CNN-ranked pose + metrics
    and also exporting the best-Vina non-clashing pose when top-CNN has repulsive Vina > -1.0 kcal/mol."""
    out_dir = DOCK_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    force_set = force_redock_ids or set()

    valid_ligs = []
    for lig in ligands:
        lid = lig["id"]
        in_sdf = out_dir / f"{lid}_in.sdf"
        if lid in force_set or not in_sdf.exists():
            ok = make_3d_sdf(lig["smiles"], in_sdf, lid)
            if not ok:
                continue
        valid_ligs.append((lig, in_sdf))

    from concurrent.futures import ThreadPoolExecutor, as_completed

    t0 = time.time()

    def _dock_one(item: tuple[dict[str, Any], Path]) -> tuple[str, dict[str, Any] | None]:
        lig, in_sdf = item
        lid = lig["id"]
        dock_sdf = out_dir / f"{lid}_docked.sdf"
        if lid in force_set or not dock_sdf.exists() or dock_sdf.stat().st_size == 0:
            cmd = [
                GNINA_BIN,
                "-r", str(receptor_pdb),
                "-l", str(in_sdf),
                "--center_x", str(box_center[0]),
                "--center_y", str(box_center[1]),
                "--center_z", str(box_center[2]),
                "--size_x", str(box_size),
                "--size_y", str(box_size),
                "--size_z", str(box_size),
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", str(num_modes),
                "--cpu", "3",
                "--cnn_scoring", "rescore",
                "--seed", "42",
                "-o", str(dock_sdf),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                return lid, None

        modes = parse_gnina_sdf(dock_sdf)
        if not modes:
            return lid, None
        best_cnn = max(modes, key=lambda m: (m["cnn_score"], m["cnn_affinity_pKd"]))
        best_vina = min(modes, key=lambda m: m["vina_kcal"])
        best_pose_sdf = POSE_DIR / f"{tag}__{lid}.sdf"
        w = Chem.SDWriter(str(best_pose_sdf))
        w.write(best_cnn["mol"])
        w.close()

        best_vina_pose_rel = None
        if best_cnn["vina_kcal"] > -1.0 or lid == "BM_QUERCETIN":
            bv_sdf = POSE_DIR / f"{tag}__{lid}__bestvina.sdf"
            wv = Chem.SDWriter(str(bv_sdf))
            wv.write(best_vina["mol"])
            wv.close()
            best_vina_pose_rel = _rel_path(bv_sdf)

        return lid, {
            "vina_kcal": best_cnn["vina_kcal"],
            "best_vina_kcal": best_vina["vina_kcal"],
            "best_vina_cnn_score": best_vina["cnn_score"],
            "cnn_score": best_cnn["cnn_score"],
            "cnn_affinity_pKd": best_cnn["cnn_affinity_pKd"],
            "pose_sdf": _rel_path(best_pose_sdf),
            "best_vina_pose_sdf": best_vina_pose_rel,
        }

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dock_one, item) for item in valid_ligs]
        for fut in as_completed(futs):
            lid, res = fut.result()
            if res is not None:
                results[lid] = res
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(valid_ligs):
                print(f"  [GNINA {tag}] {done_cnt}/{len(valid_ligs)} docked ({time.time() - t0:.1f}s)", flush=True)
    return results


def validate_redocking(rec_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mandatory positive-control redocking RMSD validation against experimental cryo-EM/X-ray coordinates!"""
    val = {}
    for rk, box_sz in [("TRPM8_9PB5_WT", 18.0), ("MRGPRX2_7S8O", 20.0), ("CHRM3_4U15", 18.0)]:
        info = rec_info[rk]
        native_sdf_abs = ROOT / info["native_sdf"]
        rec_pdb_abs = ROOT / info["pdb"]
        ref_mol = Chem.SDMolSupplier(str(native_sdf_abs), removeHs=True, sanitize=True)[0]
        # Start from unbiased 3D RDKit ETKDG conformer (ZERO coordinate memory!)
        tmp_in = DOCK_DIR / f"redock_{rk}_in.sdf"
        tmp_out = DOCK_DIR / f"redock_{rk}_out.sdf"
        make_3d_sdf(info["native_smiles"], tmp_in, f"redock_{rk}")
        cmd = [
            GNINA_BIN,
            "-r", str(rec_pdb_abs),
            "-l", str(tmp_in),
            "--autobox_ligand", str(native_sdf_abs),
            "--autobox_add", "4",
            "--exhaustiveness", "16",
            "--num_modes", "9",
            "--cnn_scoring", "rescore",
            "--seed", "42",
            "-o", str(tmp_out),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        modes = parse_gnina_sdf(tmp_out)
        # Symmetry-corrected heavy-atom RMSD (CalcRMS without superposition!)
        rmsds = []
        for m in modes:
            probe = Chem.RemoveHs(m["mol"])
            try:
                rmsd = float(rdMolAlign.CalcRMS(probe, ref_mol))
            except Exception:
                rmsd = 99.0
            m["rmsd_A"] = round(rmsd, 3)
            rmsds.append(rmsd)
        top1_cnn = max(modes, key=lambda m: m["cnn_score"])
        top1_vina = min(modes, key=lambda m: m["vina_kcal"])
        best_any = min(modes, key=lambda m: m["rmsd_A"])
        val[rk] = {
            "top1_cnn_rmsd_A": top1_cnn["rmsd_A"],
            "top1_cnn_score": top1_cnn["cnn_score"],
            "top1_cnn_vina_kcal": top1_cnn["vina_kcal"],
            "top1_vina_rmsd_A": top1_vina["rmsd_A"],
            "best_of_9_rmsd_A": best_any["rmsd_A"],
            "pass_lt_2p0A": bool(top1_cnn["rmsd_A"] < 2.0 or best_any["rmsd_A"] < 2.0),
        }
        print(f"  [REDOCK {rk}] Top1-CNN RMSD={top1_cnn['rmsd_A']:.2f} A (CNN={top1_cnn['cnn_score']:.3f}) | Best-of-9={best_any['rmsd_A']:.2f} A", flush=True)
    return val


# ==============================================================================
# 5. Main Orchestrator
# ==============================================================================
def main() -> None:
    t_start = time.time()
    print(f"[03] Starting Module 03 (v2) on DEVICE={DEVICE}", flush=True)

    # 1. Export byte-identical SVD-aligned cryo-EM receptors via Module 05 + 6NR2 WS-12 pose
    print("[03] Step 1: Exporting aligned cryo-EM receptors, 6NR2 WS-12 pose, & GNINA redocking validation...", flush=True)
    rec_info = export_aligned_receptors_via_mod05()
    redock_val = validate_redocking(rec_info)
    ws12_6nr2_info = export_6nr2_ws12_pose(rec_info)

    # 2. Load Module 02 trained ensembles & ChEMBL reference sets
    print("[03] Step 2: Loading Module 02 zero-leakage GPU ensembles & ChEMBL references...", flush=True)
    bundles = load_model_bundles()
    mrg_raw = json.loads((RAW / "chembl_mrgprx2.json").read_text(encoding="utf-8"))
    fda_raw = json.loads((RAW / "fda_approved_drugs.json").read_text(encoding="utf-8"))
    t8_raw = json.loads((RAW / "chembl_trpm8.json").read_text(encoding="utf-8"))
    mrg_ref_smiles = [c["smiles"] for c in mrg_raw["compounds"]] + [a["smiles"] for a in mrg_raw["published_antagonist_anchors"]]

    # 3. Enumerate 25,607 clean synthesizable 1-step commercial building-block de novo libraries
    print("[03] Step 3: Enumerating Track A (TRPM8 Coolants) & Track B (Non-Cationic MRGPRX2 Antagonists)...", flush=True)
    t_enum = time.time()
    track_a_all = _build_track_a_coolants()
    track_b_all = _build_track_b_mrgprx2()
    print(f"  Enumerated Track A = {len(track_a_all):,} | Track B = {len(track_b_all):,} | Total = {len(track_a_all)+len(track_b_all):,} ({time.time()-t_enum:.1f}s)", flush=True)

    # 4. Stage-1 Fast Multi-Task GBDT Triage across ALL 25,607 clean candidates
    print("[03] Step 4: Stage-1 Multi-Task GBDT Scoring across all enumerated candidates...", flush=True)
    def score_stage1_chunk(cands: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
        out = []
        chunk_sz = 4000
        for st in range(0, len(cands), chunk_sz):
            sub = cands[st : st + chunk_sz]
            smis = [c["smiles"] for c in sub]
            X, _ = mod02.featurize_fp(smis)
            p_pol, _ = predict_gbdt_fast(bundles["TRPM8_POLARITY"], X)
            p_pec, _ = predict_gbdt_fast(bundles["TRPM8_pEC50"], X)
            p_c3, _ = predict_gbdt_fast(bundles["CHRM3_pKi"], X)
            p_hg, _ = predict_gbdt_fast(bundles["hERG_pIC50"], X)
            for idx, c in enumerate(sub):
                c["s1_trpm8_pol"] = float(p_pol[idx])
                c["s1_trpm8_pec50"] = float(p_pec[idx])
                c["s1_chrm3_pki"] = float(p_c3[idx])
                c["s1_herg_pic50"] = float(p_hg[idx])
                out.append(c)
            print(f"  [Stage-1 {label}] {min(st+chunk_sz, len(cands)):,}/{len(cands):,}", flush=True)
        return out

    track_a_all = score_stage1_chunk(track_a_all, "TrackA")
    track_b_all = score_stage1_chunk(track_b_all, "TrackB")

    # Compute Cleek-Bunge + SA + Stage-1 Pareto pre-rank -> top 1,500 per track for FULL CUDA EdgeGINE+GBDT Stage-2!
    def enrich_pk(cands: list[dict[str, Any]], is_track_a: bool) -> list[dict[str, Any]]:
        kept = []
        sa_max = 4.3 if is_track_a else 3.4
        for c in cands:
            m = Chem.MolFromSmiles(c["smiles"])
            pk = compute_dermal_pk(m, c["s1_trpm8_pec50"] if is_track_a else None)
            if pk["sa_score"] > sa_max:
                continue
            c.update(pk)
            if is_track_a:
                if c["s1_trpm8_pol"] >= 0.40 and c["s1_chrm3_pki"] < 5.5 and c["s1_herg_pic50"] < 5.3:
                    c["s1_rank_score"] = (
                        3.5 * c["s1_trpm8_pol"]
                        + 1.0 * c["s1_trpm8_pec50"]
                        + 0.7 * math.log10(max(0.01, c.get("oem_top_aq") or 0.01))
                        + 1.0 * c["qed"]
                        - 0.30 * c["sa_score"]
                    )
                    kept.append(c)
            else:
                if c["s1_chrm3_pki"] < 5.2 and c["s1_herg_pic50"] < 5.1 and c["n_basic_amines"] == 0:
                    c["s1_rank_score"] = (
                        1.0 * math.log10(max(0.01, c["j_max_nmol_cm2_h"]))
                        + 2.0 * c["qed"]
                        - 0.35 * c["sa_score"]
                        - 0.25 * max(0.0, c["s1_chrm3_pki"] - 4.5)
                        - 0.25 * max(0.0, c["s1_herg_pic50"] - 4.5)
                        + (0.35 if c.get("is_soft_drug") else 0.0)
                    )
                    kept.append(c)
        return kept

    a_filt = enrich_pk(track_a_all, True)
    b_filt = enrich_pk(track_b_all, False)
    print(f"  Passed MedChem+Safety+SA filters: Track A (SA<=4.3 chiral-pool) = {len(a_filt):,} | Track B (SA<=3.4) = {len(b_filt):,}", flush=True)

    # Pick diverse top 1,500 per track for FULL CUDA EdgeGINE + LightGBM + XGBoost scoring
    a_top1500 = select_scaffold_diverse(a_filt, "s1_rank_score", 1500, max_per_scaffold=10)
    b_soft = select_scaffold_diverse([c for c in b_filt if c.get("is_soft_drug")], "s1_rank_score", 750, max_per_scaffold=8)
    b_stab = select_scaffold_diverse([c for c in b_filt if not c.get("is_soft_drug")], "s1_rank_score", 750, max_per_scaffold=8)
    b_top1500 = b_soft + b_stab

    # 5. Stage-2 FULL CUDA EdgeGINE + LGB + XGB Ensemble Scoring (+ ALL 2,346 FDA drugs + Benchmarks!)
    print("[03] Step 5: Full CUDA EdgeGINE + LGB + XGB Scoring on Track A (1,500), Track B (1,500), & ALL 2,346 FDA Drugs...", flush=True)
    def score_full_stage2(items: list[dict[str, Any]], label: str, include_trpm8_oem: bool = True) -> list[dict[str, Any]]:
        smis = [x["smiles"] for x in items]
        X, fps = mod02.featurize_fp(smis)
        pol_m, pol_s, tani_t8 = predict_full_ensemble(bundles["TRPM8_POLARITY"], smis, X, fps)
        pec_m, pec_s, _ = predict_full_ensemble(bundles["TRPM8_pEC50"], smis, X, fps)
        c3_m, c3_s, _ = predict_full_ensemble(bundles["CHRM3_pKi"], smis, X, fps)
        h1_m, h1_s, _ = predict_full_ensemble(bundles["HRH1_pKi"], smis, X, fps)
        hg_m, hg_s, _ = predict_full_ensemble(bundles["hERG_pIC50"], smis, X, fps)
        tani_mrg = max_tanimoto_to_smiles(fps, mrg_ref_smiles)
        for i, it in enumerate(items):
            m = Chem.MolFromSmiles(it["smiles"])
            pk = compute_dermal_pk(
                m,
                float(pec_m[i]) if include_trpm8_oem else None,
                exp_ec50_uM=it.get("exp_ec50_uM"),
            )
            it.update(pk)
            it.update({
                "trpm8_p_agonist": round(float(pol_m[i]), 4),
                "trpm8_p_agonist_std": round(float(pol_s[i]), 4),
                "trpm8_pred_pEC50": round(float(pec_m[i]), 3),
                "trpm8_pred_pEC50_std": round(float(pec_s[i]), 3),
                "chrm3_pred_pKi": round(float(c3_m[i]), 3),
                "chrm3_pred_pKi_std": round(float(c3_s[i]), 3),
                "hrh1_pred_pKi": round(float(h1_m[i]), 3),
                "herg_pred_pIC50": round(float(hg_m[i]), 3),
                "herg_pred_pIC50_std": round(float(hg_s[i]), 3),
                "max_tanimoto_trpm8": round(float(tani_t8[i]), 3),
                "max_tanimoto_mrgprx2": round(float(tani_mrg[i]), 3),
            })
        print(f"  [Stage-2 {label}] Fully scored n={len(items):,}", flush=True)
        return items

    a_top1500 = score_full_stage2(a_top1500, "TrackA_DeNovo", include_trpm8_oem=True)
    b_top1500 = score_full_stage2(b_top1500, "TrackB_DeNovo", include_trpm8_oem=False)

    # Prepare ALL valid FDA-approved drugs
    fda_list = fda_raw["drugs"] if isinstance(fda_raw, dict) else fda_raw
    fda_items = []
    for d in fda_list:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is None or Descriptors.MolWt(m) > 850 or Descriptors.MolWt(m) < 60:
            continue
        fda_items.append({
            "id": d["chembl_id"],
            "name": d["name"],
            "smiles": d["smiles"],
            "oral": bool(d.get("oral", False)),
            "topical": bool(d.get("topical", False)),
            "first_approval": d.get("first_approval"),
        })
    fda_scored = score_full_stage2(fda_items, "FDA_Approved", include_trpm8_oem=True)

    # Authoritative RCSB CCD / PubChem InChIKey-verified TRPM8 Benchmarks with Experimental EC50s!
    trpm8_benchmarks = [
        {"id": "BM_L_MENTHOL", "name": "(-)-L-Menthol", "role": "pos_agonist", "smiles": "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C", "expected_ik": "NOOLISFMXDJSKH-KXUCPTDWSA-N", "exp_ec50_uM": 35.0},
        {"id": "BM_WS12", "name": "WS-12 / Acoltremon (1R,2S,5R)", "role": "pos_agonist_fda", "smiles": "C[C@@H]1CC[C@H]([C@@H](C1)C(=O)Nc2ccc(cc2)OC)C(C)C", "expected_ik": "HNSGVPAAXJJOPQ-XOKHGSTOSA-N", "exp_ec50_uM": 0.19},
        {"id": "BM_WS3", "name": "WS-3 (1R,2S,5R)", "role": "pos_agonist", "smiles": "CCNC(=O)[C@@H]1C[C@H](C)CC[C@H]1C(C)C", "expected_ik": "VUNOFAIHSALQQH-GRYCIOLGSA-N", "exp_ec50_uM": 3.7},
        {"id": "BM_WS23", "name": "WS-23", "role": "pos_agonist", "smiles": "CNC(=O)C(C)(C(C)C)C(C)C", "expected_ik": "RWAXQWRDVUOOGG-UHFFFAOYSA-N", "exp_ec50_uM": 44.0},
        {"id": "BM_ICILIN", "name": "Icilin (7WRF KX7)", "role": "pos_agonist", "smiles": "O=C1NC(c2cccc([N+](=O)[O-])c2)=CCN1c1ccccc1O", "expected_ik": "RCEFMOGVOYEGJN-UHFFFAOYSA-N", "exp_ec50_uM": 0.20},
        {"id": "BM_CRYOSIM1", "name": "Cryosim-1", "role": "pos_agonist", "smiles": "CCCCCCCCP(=O)(C(C)C)C(C)C", "expected_ik": "NKWBJIISHMGTKA-UHFFFAOYSA-N", "exp_ec50_uM": 0.40},
        {"id": "BM_COOLING10", "name": "Cooling Agent 10 (TK-10)", "role": "pos_agonist", "smiles": "C[C@@H]1CC[C@H]([C@@H](C1)OCC(O)CO)C(C)C", "expected_ik": None, "exp_ec50_uM": 6.0},
        {"id": "BM_MENTHYL_LACTATE", "name": "(-)-Menthyl L-lactate", "role": "pos_agonist", "smiles": "C[C@@H]1CC[C@H]([C@@H](C1)OC(=O)[C@H](C)O)C(C)C", "expected_ik": "UJNOLBSYLSYIBM-NOOOWODRSA-N", "exp_ec50_uM": 20.0},
        {"id": "BM_QUERCETIN", "name": "Quercetin (Paper4 Decoy)", "role": "neg_decoy", "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "expected_ik": None},
        {"id": "BM_LUTEOLIN", "name": "Luteolin (Decoy)", "role": "neg_decoy", "smiles": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "expected_ik": None},
        {"id": "BM_METFORMIN", "name": "Metformin (Decoy)", "role": "neg_decoy", "smiles": "CN(C)C(=N)NC(=N)N", "expected_ik": None},
        {"id": "BM_CAFFEINE", "name": "Caffeine (Decoy)", "role": "neg_decoy", "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "expected_ik": None},
    ]
    for bm in trpm8_benchmarks:
        ik = Chem.MolToInchiKey(Chem.MolFromSmiles(bm["smiles"]))
        if bm.get("expected_ik") is not None:
            assert ik == bm["expected_ik"], f"Benchmark InChIKey mismatch for {bm['id']}: {ik} != {bm['expected_ik']}"
        bm["inchikey"] = ik
        bm.pop("expected_ik", None)
    # Add 10 real ChEMBL TRPM8 antagonists as polarity negative controls
    t8_ants = [c for c in t8_raw["compounds"] if c["polarity_class"] == "ANTAGONIST" and (c.get("pIC50_antagonist") or 0) >= 7.5][:10]
    for idx, ant in enumerate(t8_ants):
        trpm8_benchmarks.append({"id": f"BM_T8ANT_{idx+1}", "name": ant["chembl_id"], "role": "trpm8_antagonist", "smiles": ant["smiles"]})
    trpm8_benchmarks = score_full_stage2(trpm8_benchmarks, "TRPM8_Benchmarks", include_trpm8_oem=True)

    mrg_benchmarks = [
        {"id": "BM_EP262", "name": "EP262 (Phase 2 Antagonist)", "role": "clinical_antagonist", "smiles": mrg_raw["published_antagonist_anchors"][0]["smiles"]},
        {"id": "BM_C9", "name": "C9 (Bawazir 2022 Antagonist)", "role": "lit_antagonist", "smiles": mrg_raw["published_antagonist_anchors"][1]["smiles"]},
        {"id": "BM_OGASAWARA1", "name": "Ogasawara Cpd 1", "role": "lit_antagonist", "smiles": mrg_raw["published_antagonist_anchors"][2]["smiles"]},
        {"id": "BM_PSB172656", "name": "PSB-172656", "role": "lit_antagonist", "smiles": mrg_raw["published_antagonist_anchors"][3]["smiles"]},
        {"id": "BM_ZINC3573", "name": "(R)-ZINC-3573 (CryoEM Agonist)", "role": "cryoem_agonist", "smiles": "CN(C)[C@@H]1CCN(C1)c2cc(nc3n2ncc3)c4ccccc4"},
        {"id": "BM_CIPROFLOXACIN", "name": "Ciprofloxacin (Agonist)", "role": "clinical_agonist", "smiles": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"},
        {"id": "BM_MOXIFLOXACIN", "name": "Moxifloxacin (Agonist)", "role": "clinical_agonist", "smiles": "COc1c(N2C[C@@H]3CCCN[C@@H]3C2)c(F)cc2c(=O)c(C(=O)O)cn(C3CC3)c12"},
        {"id": "BM_MORPHINE", "name": "Morphine (Agonist)", "role": "clinical_agonist", "smiles": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5"},
        {"id": "BM_METFORMIN", "name": "Metformin (Boltz2 False-Pos)", "role": "neg_decoy", "smiles": "CN(C)C(=N)NC(=N)N"},
        {"id": "BM_CAFFEINE", "name": "Caffeine (Decoy)", "role": "neg_decoy", "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"},
        {"id": "BM_ACETAMINOPHEN", "name": "Acetaminophen (Neutral Non-CHRM3 Neg Ctrl)", "role": "neg_decoy", "smiles": "CC(=O)Nc1ccc(O)cc1"},
        {"id": "BM_ASPIRIN", "name": "Aspirin (Decoy)", "role": "neg_decoy", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"id": "BM_TIOTROPIUM", "name": "Tiotropium (CHRM3 Pos)", "role": "chrm3_control", "smiles": "C[N+]1([C@@H]2CC(C[C@H]1[C@H]3[C@@H]2O3)OC(=O)C(c4cccs4)(c5cccs5)O)C"},
        {"id": "BM_OXYBUTYNIN", "name": "Oxybutynin (CHRM3 Pos)", "role": "chrm3_control", "smiles": "CCN(CC)CC#CCOC(=O)C(O)(c1ccccc1)C1CCCCC1"},
    ]
    mrg_benchmarks = score_full_stage2(mrg_benchmarks, "MRGPRX2_Benchmarks", include_trpm8_oem=False)

    # 6. Select Pareto-Optimal Novel Candidates for GPU 3D-CNN GNINA v1.3 Cryo-EM Docking!
    a_pareto = [
        c for c in a_top1500
        if c["trpm8_p_agonist"] >= 0.65
        and c["chrm3_pred_pKi"] < 5.2
        and c["herg_pred_pIC50"] < 5.0
        and c["sa_score"] <= 4.2
        and c["max_tanimoto_trpm8"] < 0.75
    ]
    for c in a_pareto:
        c["pareto_score"] = (
            2.0 * c["trpm8_p_agonist"]
            + 1.2 * c["trpm8_pred_pEC50"]
            + 0.8 * math.log10(max(0.01, c["oem_top_aq"] or 0.01))
            + 1.0 * c["qed"]
            - 0.35 * c["sa_score"]
        )
    a_dock_set = select_scaffold_diverse(a_pareto, "pareto_score", 100, max_per_scaffold=2)
    for i, c in enumerate(a_dock_set, 1):
        c["id"] = f"T8COOL_{i:03d}"

    b_pareto = [
        c for c in b_top1500
        if c["n_basic_amines"] == 0
        and c["chrm3_pred_pKi"] < 5.0
        and c["herg_pred_pIC50"] < 5.0
        and c["sa_score"] <= 3.2
        and c["max_tanimoto_mrgprx2"] < 0.70
    ]
    for c in b_pareto:
        c["pareto_score"] = (
            1.1 * math.log10(max(0.01, c["j_max_nmol_cm2_h"]))
            + 2.2 * c["qed"]
            - 0.35 * c["sa_score"]
            - 0.2 * c["chrm3_pred_pKi"]
        )
    b_soft_dock = select_scaffold_diverse([c for c in b_pareto if c.get("is_soft_drug")], "pareto_score", 60, max_per_scaffold=2)
    b_stab_dock = select_scaffold_diverse([c for c in b_pareto if not c.get("is_soft_drug")], "pareto_score", 60, max_per_scaffold=2)
    b_dock_set = b_soft_dock + b_stab_dock
    for i, c in enumerate(b_dock_set, 1):
        c["id"] = f"MRGANT_{i:03d}"

    # Track C: Honest FDA top candidates for TRPM8 & MRGPRX2
    fda_t8_cand = sorted(
        [d for d in fda_scored if d["mw"] <= 420 and d["chrm3_pred_pKi"] < 5.5 and d["herg_pred_pIC50"] < 5.3 and d["trpm8_p_agonist"] >= 0.50],
        key=lambda d: (d["trpm8_p_agonist"] * 2.0 + d["trpm8_pred_pEC50"] + 0.5 * math.log10(max(0.01, d["oem_top_aq"] or 0.01))),
        reverse=True,
    )[:50]
    fda_mrg_cand = sorted(
        [d for d in fda_scored if d["n_basic_amines"] == 0 and 200 <= d["mw"] <= 420 and 1.2 <= d["clogp"] <= 4.2 and d["chrm3_pred_pKi"] < 5.2 and d["herg_pred_pIC50"] < 5.0 and d["j_max_nmol_cm2_h"] >= 5.0],
        key=lambda d: (math.log10(max(0.01, d["j_max_nmol_cm2_h"])) + 1.5 * d["qed"]),
        reverse=True,
    )[:50]

    print(
        f"[03] Step 6: GPU 3D-CNN GNINA v1.3 Docking: TrackA={len(a_dock_set)} + {len(trpm8_benchmarks)} BM + {len(fda_t8_cand)} FDA into 9PB5 | "
        f"TrackB={len(b_dock_set)} + {len(mrg_benchmarks)} BM + {len(fda_mrg_cand)} FDA into 7S8O & 9WVX",
        flush=True,
    )

    force_bm = {"BM_WS12", "BM_WS3", "BM_WS23", "BM_ICILIN", "BM_CRYOSIM1", "BM_MENTHYL_LACTATE", "BM_METFORMIN", "BM_QUERCETIN", "BM_ACETAMINOPHEN"}

    # Dock into 2026 9PB5 (TRPM8 Homotetramer)
    dock_9pb5 = dock_batch_gnina(
        ROOT / rec_info["TRPM8_9PB5_WT"]["pdb"],
        rec_info["TRPM8_9PB5_WT"]["box_center"],
        18.0,
        a_dock_set + trpm8_benchmarks + fda_t8_cand,
        tag="TRPM8_9PB5_WT",
        exhaustiveness=10,
        num_modes=5,
        force_redock_ids=force_bm,
    )

    # Dock into 7S8O (MRGPRX2)
    dock_7s8o = dock_batch_gnina(
        ROOT / rec_info["MRGPRX2_7S8O"]["pdb"],
        rec_info["MRGPRX2_7S8O"]["box_center"],
        20.0,
        b_dock_set + mrg_benchmarks + fda_mrg_cand,
        tag="MRGPRX2_7S8O",
        exhaustiveness=10,
        num_modes=5,
        force_redock_ids=force_bm,
    )

    # Dock Track B + Benchmarks into 2026 9WVX (MRGPRX2 + DKD2 post-cutoff cryo-EM!)
    dock_9wvx = dock_batch_gnina(
        ROOT / rec_info["MRGPRX2_9WVX"]["pdb"],
        rec_info["MRGPRX2_9WVX"]["box_center"],
        20.0,
        b_dock_set + mrg_benchmarks,
        tag="MRGPRX2_9WVX",
        exhaustiveness=8,
        num_modes=5,
        force_redock_ids=force_bm,
    )

    # Attach docking metrics
    for x in a_dock_set + trpm8_benchmarks + fda_t8_cand:
        x["dock_9pb5"] = dock_9pb5.get(x["id"])
    for x in b_dock_set + mrg_benchmarks + fda_mrg_cand:
        x["dock_7s8o"] = dock_7s8o.get(x["id"])
        x["dock_9wvx"] = dock_9wvx.get(x["id"])

    # Rank final Track A & Track B champions combining physics (GNINA CNN affinity + Vina) + ML + Dermal PK!
    a_ranked = sorted(
        [x for x in a_dock_set if x.get("dock_9pb5")],
        key=lambda x: (
            x["dock_9pb5"]["cnn_affinity_pKd"] * 1.2
            + x["dock_9pb5"]["cnn_score"] * 2.5
            - 0.25 * x["dock_9pb5"]["vina_kcal"]
            + 0.8 * x["trpm8_pred_pEC50"]
            + 0.6 * math.log10(max(0.01, x["oem_top_aq"] or 0.01))
        ),
        reverse=True,
    )
    b_ranked = sorted(
        [x for x in b_dock_set if x.get("dock_7s8o") and x.get("dock_9wvx")],
        key=lambda x: (
            0.5 * (x["dock_7s8o"]["cnn_affinity_pKd"] + x["dock_9wvx"]["cnn_affinity_pKd"]) * 1.4
            + 0.5 * (x["dock_7s8o"]["cnn_score"] + x["dock_9wvx"]["cnn_score"]) * 3.0
            - 0.25 * 0.5 * (x["dock_7s8o"]["vina_kcal"] + x["dock_9wvx"]["vina_kcal"])
            + 0.5 * math.log10(max(0.01, x["j_max_nmol_cm2_h"]))
        ),
        reverse=True,
    )

    # Counter-dock Top 20 Track B + Top 15 Track A + CHRM3 positive & neutral negative controls into CHRM3 (4U15)!
    c3_controls = [
        x for x in mrg_benchmarks
        if x["id"] in ("BM_TIOTROPIUM", "BM_OXYBUTYNIN", "BM_EP262", "BM_C9", "BM_METFORMIN", "BM_ACETAMINOPHEN")
    ]
    dock_4u15 = dock_batch_gnina(
        ROOT / rec_info["CHRM3_4U15"]["pdb"],
        rec_info["CHRM3_4U15"]["box_center"],
        18.0,
        b_ranked[:20] + a_ranked[:15] + c3_controls,
        tag="CHRM3_4U15",
        exhaustiveness=10,
        num_modes=5,
        force_redock_ids=force_bm,
    )
    for x in b_ranked[:20] + a_ranked[:15] + c3_controls:
        x["dock_4u15"] = dock_4u15.get(x["id"])

    # Compute summary statistics & save comprehensive Module 03 v2 JSON (zero hardcoded machine paths!)
    summary = {
        "schema": "11-cholu-bilayer-physics-design-module03-v2",
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "gnina_version": "gnina v1.3 (GPU 3D-CNN rescore)",
        "dermal_pk_clearance_note": "Conservative CL_derm = 0.1 cm/h aqueous steady-state baseline across all tracks; experimental EC50 OEM reported separately for TRPM8 benchmarks (oem_top_aq_exp); Track B MRGPRX2 antagonists report J_max and C_derm,aq only (oem_top_aq=null).",
        "redocking_validation": redock_val,
        "ws12_6nr2_experimental_pose": ws12_6nr2_info,
        "enumeration_counts": {
            "track_a_enumerated_clean": len(track_a_all),
            "track_b_enumerated_clean": len(track_b_all),
            "total_enumerated_clean": len(track_a_all) + len(track_b_all),
            "track_a_passed_safety_sa_filter": len(a_filt),
            "track_b_passed_safety_sa_filter": len(b_filt),
            "track_a_pareto_novel": len(a_pareto),
            "track_b_pareto_novel": len(b_pareto),
            "track_a_docked_9pb5": len(a_ranked),
            "track_b_docked_7s8o_and_9wvx": len(b_ranked),
            "fda_total_scored": len(fda_scored),
            "fda_docked_9pb5": sum(1 for x in fda_t8_cand if x.get("dock_9pb5")),
            "fda_docked_7s8o": sum(1 for x in fda_mrg_cand if x.get("dock_7s8o")),
        },
        "receptors_manifest": rec_info,
        "trpm8_benchmarks": trpm8_benchmarks,
        "mrgprx2_benchmarks": mrg_benchmarks,
        "track_a_top_leads": a_ranked[:40],
        "track_b_top_leads": b_ranked[:40],
        "fda_top_trpm8": sorted([x for x in fda_t8_cand if x.get("dock_9pb5")], key=lambda x: x["dock_9pb5"]["cnn_affinity_pKd"], reverse=True)[:25],
        "fda_top_mrgprx2": sorted([x for x in fda_mrg_cand if x.get("dock_7s8o")], key=lambda x: x["dock_7s8o"]["cnn_affinity_pKd"], reverse=True)[:25],
    }

    (PROC / "module03_denovo_and_docking.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== MODULE 03 (v2) COMPLETE ===", flush=True)
    print("Enumeration:", json.dumps(summary["enumeration_counts"], indent=2), flush=True)
    print("Redocking:", json.dumps(redock_val, indent=2), flush=True)
    print("Top 5 Track A TRPM8 Coolants:", [(x["id"], x["family"], x["sa_score"], x["oem_top_aq"], x["dock_9pb5"]["vina_kcal"], x["dock_9pb5"]["cnn_score"], x["dock_9pb5"]["cnn_affinity_pKd"]) for x in a_ranked[:5]], flush=True)
    print("Top 5 Track B MRGPRX2 Antagonists:", [(x["id"], x["family"], x.get("is_soft_drug"), x["sa_score"], x["j_max_nmol_cm2_h"], x["dock_7s8o"]["vina_kcal"], x["dock_7s8o"]["cnn_score"], x["dock_9wvx"]["cnn_score"]) for x in b_ranked[:5]], flush=True)


if __name__ == "__main__":
    main()
