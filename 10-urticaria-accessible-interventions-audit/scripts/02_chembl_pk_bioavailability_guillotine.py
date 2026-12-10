#!/usr/bin/env python3
"""
Module 02 — Live ChEMBL Bioactivity + Oral Bioavailability Guillotine + Cleek–Bunge/Higuchi Topical Bypass
(`10-urticaria-accessible-interventions-audit`, v2).

1. Queries live EMBL-EBI ChEMBL REST API for exact canonical isomeric SMILES and experimental
   human bioactivities across 9 urticaria-relevant human targets:
     - MRGPRX2 (CHEMBL5849), HRH1 (CHEMBL231), CHRM3 (CHEMBL245), F2RL1/PAR2 (CHEMBL5963),
     - TRPM8 (CHEMBL1075319), TRPV1 (CHEMBL4794), HRH2 (CHEMBL1941), CYSLTR1 (CHEMBL1798),
     - VDR (CHEMBL1977).
   Uses strict binding-Ki priority (matching Modules 03 and 04a identically), falling back to
   IC50/EC50/Kd only when Ki records are unavailable.
2. Computes RDKit physicochemical descriptors, PAINS/Brenk alerts, Delaney ESOL (2004) aqueous
   solubility S_aq, and Cleek–Bunge (1993, PMID:8483831) series skin permeability:
     - Stratum corneum lipophilic pathway: Potts–Guy Kp_sc_lip = 10^(-2.72 + 0.71*cLogP - 0.0061*MW) * f_neut(pH 5.5)
     - Polar/appendageal shunt pathway (Kasting/Mitragotri): Kp_sc_pol = 1.5e-4 / sqrt(MW) [cm/h]
     - Viable epidermis aqueous resistance (Cleek–Bunge 1993): Kp_ve = 2.6 / sqrt(MW) [cm/h]
     - Series total permeability: Kp_eff = 1 / (1 / (Kp_sc_lip + Kp_sc_pol) + 1 / Kp_ve) [cm/h]
   Neutral fraction f_neut is computed strictly via Henderson–Hasselbalch at skin-surface pH 5.5
   (with 2-log zwitterion LogD_5.5 penalty for zwitterionic 2nd-generation H1 antihistamines).
3. Computes exact Oral Unbound Target-Engagement Margin (OEM_oral = Cmax_unbound / Ki_or_IC50)
   using verified primary human PK citations / FDA labels (exact additive fractional occupancy
   for rupatadine + active metabolite desloratadine via live ChEMBL CHEMBL1201; pure systemic
   free calcitriol without bypassing fu, alongside an explicit intracrine CYP27B1 note).
4. Computes Fickian steady-state dermal unbound exposure against papillary-dermis capillary
   clearance (CL_cap = 1.08 cm/h = 3e-4 cm/s) under:
     (a) Primary Higuchi thermodynamic equilibrium (C_donor = min(1% w/v, S_aq_ESOL), activity <= 1),
     (b) Dermal interstitial albumin sensitivity (fu_dermis at 50% plasma albumin), and
     (c) Cosolvent/hydroalcoholic enhancer upper bound (capped at sol_vehicle_mM_cap).
"""
from __future__ import annotations

import csv
import json
import math
import socket
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, QED, rdMolDescriptors

# Force IPv4 in IPv4-only Linux containers to avoid IPv6 connect stalls.
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # type: ignore[no-untyped-def]
    return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "estevecastells-science-open-research/1.0"
SKIN_PH = 5.5
CL_CAP_CM_H = 1.08  # 3.0e-4 cm/s papillary-dermis capillary clearance

TARGETS: dict[str, str] = {
    "MRGPRX2": "CHEMBL5849",
    "HRH1": "CHEMBL231",
    "CHRM3": "CHEMBL245",
    "F2RL1": "CHEMBL5963",
    "TRPM8": "CHEMBL1075319",
    "TRPV1": "CHEMBL4794",
    "HRH2": "CHEMBL1941",
    "CYSLTR1": "CHEMBL1798",
    "VDR": "CHEMBL1977",
}

# Verified human oral PK, Henderson-Hasselbalch ionization (pKa at skin surface pH 5.5),
# and primary cellular/receptor potency anchors (all concentrations in uM).
COMPOUND_PANEL: list[dict[str, Any]] = [
    # --- Dietary Phytochemicals & Herbal Bioactives ---
    {
        "id": "quercetin", "name": "Quercetin", "chembl_id": "CHEMBL50",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 45.5, "lit_ic50_source": "Kimata et al. Clin Exp Allergy 2000 (human mast cells IC50=45.5 uM); Ding et al. PMID:30471617 (MRGPRX2 10-50 uM)",
        "oral_dose_mg": 500.0, "oral_dose_display": "500 mg PO",
        "cmax_parent_total_uM": 0.020, "cmax_total_conj_uM": 1.00, "fu": 0.02,
        "pk_source": "Manach et al. PMID:9600261; Day et al. PMID:11547016; Graefe et al. PMID:12177223 (unconjugated aglycone <20 nM; total conjugates ~0.4-1.0 uM; >98% albumin bound)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 2.0,
    },
    {
        "id": "luteolin", "name": "Luteolin", "chembl_id": "CHEMBL151",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 12.5, "lit_ic50_source": "Kimata et al. Clin Exp Allergy 2000 (human cultured mast cells IC50=12.5 uM); Seelinger et al. PMID:18979385",
        "oral_dose_mg": 100.0, "oral_dose_display": "100 mg PO",
        "cmax_parent_total_uM": 0.020, "cmax_total_conj_uM": 0.20, "fu": 0.03,
        "pk_source": "Seelinger et al. Planta Med 2008 PMID:18979385 (parent undetectable/trace <20 nM; phase-II conjugates Cmax ~0.2 uM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 1.5,
    },
    {
        "id": "apigenin", "name": "Apigenin", "chembl_id": "CHEMBL28",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 25.0, "lit_ic50_source": "Kimata et al. Clin Exp Allergy 2000 & Hirano et al. (human mast-cell/basophil inhibition 15-30 uM)",
        "oral_dose_mg": 50.0, "oral_dose_display": "50 mg PO",
        "cmax_parent_total_uM": 0.030, "cmax_total_conj_uM": 0.40, "fu": 0.04,
        "pk_source": "Meyer et al. J Nutr 2006 PMID:16988122 (human parsley bolus ~17 mg -> total ~0.13-1.27 uM conjugates; unconjugated parent trace <30 nM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 1.0,
    },
    {
        "id": "kaempferol", "name": "Kaempferol", "chembl_id": "CHEMBL150",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 30.0, "lit_ic50_source": "Preclinical human LAD2/mast-cell inhibition (20-50 uM)",
        "oral_dose_mg": 50.0, "oral_dose_display": "50 mg PO",
        "cmax_parent_total_uM": 0.015, "cmax_total_conj_uM": 0.15, "fu": 0.03,
        "pk_source": "DuPont et al. Eur J Clin Nutr 2004 PMID:15162135 (human plasma mainly kaempferol-3-glucuronide ~0.1 uM; parent trace <15 nM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 1.5,
    },
    {
        "id": "egcg", "name": "EGCG (Green Tea)", "chembl_id": "CHEMBL297453",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 30.0, "lit_ic50_source": "In vitro human mast-cell/MRGPRX2 suppression (20-50 uM)",
        "oral_dose_mg": 400.0, "oral_dose_display": "400 mg PO",
        "cmax_parent_total_uM": 0.65, "cmax_total_conj_uM": 1.10, "fu": 0.15,
        "pk_source": "PMC9284555 (2022) & Ullmann et al. PMID:10749596 (135 mg tea: free EGCG 233.5 nM; 400 mg supplement ~0.65 uM free parent)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 20.0,
    },
    {
        "id": "osthole", "name": "Osthole (Cnidium)", "chembl_id": "CHEMBL52229",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 72.0, "lit_ic50_source": "Callahan et al. Front Immunol 2020 PMID:32391014 (human LAD2/skin mast cells significant inhibition at 72-144 uM)",
        "oral_dose_mg": 100.0, "oral_dose_display": "100 mg PO (scaled)",
        "cmax_parent_total_uM": 0.30, "cmax_total_conj_uM": 0.60, "fu": 0.10,
        "pk_source": "Preclinical oral PK scaling (extensive hepatic CYP first-pass; F ~10-20%, no formal human oral PK trial)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 10.0,
    },
    {
        "id": "paeoniflorin", "name": "Paeoniflorin", "chembl_id": "CHEMBL4303209",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 50.0, "lit_ic50_source": "Preclinical MRGPRX2/LAD2 mast-cell inhibition (50-100 uM)",
        "oral_dose_mg": 600.0, "oral_dose_display": "600 mg PO (TGP)",
        "cmax_parent_total_uM": 0.23, "cmax_total_conj_uM": 0.30, "fu": 0.80,
        "pk_source": "Human TGP PK studies (oral bioavailability ~3-4%, Cmax ~60-112 ng/mL = 0.12-0.23 uM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 20.0,
    },
    {
        "id": "paeonol", "name": "Paeonol", "chembl_id": "CHEMBL1079227",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 50.0, "lit_ic50_source": "Preclinical mast-cell / MRGPRX2 inhibition (30-100 uM)",
        "oral_dose_mg": 300.0, "oral_dose_display": "300 mg PO (scaled)",
        "cmax_parent_total_uM": 1.80, "cmax_total_conj_uM": 3.00, "fu": 0.35,
        "pk_source": "Preclinical PK scaling (rapid absorption & short t1/2 ~0.9 h, parent Cmax ~300 ng/mL = 1.8 uM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 25.0,
    },
    {
        "id": "shikonin", "name": "Shikonin", "chembl_id": "CHEMBL9470",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 5.0, "lit_ic50_source": "Wang et al. 2020 (LAD2/MRGPRX2 inhibition ~2-10 uM; cytotoxic quinone PAINS alert)",
        "oral_dose_mg": 50.0, "oral_dose_display": "50 mg (preclinical)",
        "cmax_parent_total_uM": 0.05, "cmax_total_conj_uM": 0.10, "fu": 0.10,
        "pk_source": "Preclinical PK only (severe first-pass clearance & reactive naphthoquinone toxicity precludes oral dosing)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 3.0,
    },
    {
        "id": "rosmarinic_acid", "name": "Rosmarinic Acid", "chembl_id": "CHEMBL324842",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 40.0, "lit_ic50_source": "In vitro mast-cell/allergic mediator inhibition (25-50 uM)",
        "oral_dose_mg": 500.0, "oral_dose_display": "500 mg extract PO",
        "cmax_parent_total_uM": 0.04, "cmax_total_conj_uM": 0.45, "fu": 0.15,
        "pk_source": "Noguchi-Shinohara et al. PLoS One 2015 PMID:25978652 (500 mg Melissa extract human serum total ~162 nM, unconjugated ~14-40 nM)",
        "ion_type": "acid", "pka": 2.9, "sol_vehicle_mM_cap": 15.0,
    },
    {
        "id": "curcumin", "name": "Curcumin (Turmeric)", "chembl_id": "CHEMBL140",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 10.0, "lit_ic50_source": "In vitro mast-cell/SYK inhibition (~10 uM; classic PAINS/IMP benchmark)",
        "oral_dose_mg": 2400.0, "oral_dose_display": "2,400 mg PO",
        "cmax_parent_total_uM": 0.002, "cmax_total_conj_uM": 0.15, "fu": 0.05,
        "pk_source": "Human oral PK trials (2,400 mg + piperine unconjugated curcumin <2 nM LOQ; micellar formulations ~15 nM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 1.0,
    },
    {
        "id": "resveratrol", "name": "Resveratrol", "chembl_id": "CHEMBL165",
        "class": "Dietary Phytochemical", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 25.0, "lit_ic50_source": "In vitro human mast-cell/SYK/MRGPRX2 inhibition (10-50 uM)",
        "oral_dose_mg": 500.0, "oral_dose_display": "500 mg PO",
        "cmax_parent_total_uM": 0.10, "cmax_total_conj_uM": 2.50, "fu": 0.02,
        "pk_source": "Walle et al. 2004 PMID:15333514; Boocock et al. 2007 PMID:17548692 (oral F <1%; 500 mg -> parent ~73-100 nM, conjugates ~2.5 uM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 5.0,
    },
    {
        "id": "baicalein", "name": "Baicalein", "chembl_id": "CHEMBL8260",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 20.0, "lit_ic50_source": "In vitro mast-cell inhibition (~20 uM); CAUTION: human glucuronide metabolite baicalin activates MrgprB2/MRGPRX2 at high IV/in vitro doses (PMID:32707128, PMID:41677650)",
        "oral_dose_mg": 400.0, "oral_dose_display": "400 mg PO",
        "cmax_parent_total_uM": 0.05, "cmax_total_conj_uM": 1.20, "fu": 0.05,
        "pk_source": "Human baicalein PK (parent rapidly glucuronidated to baicalin ~1.2 uM total, ~60 nM unbound — far below high-uM/mM IV baicalin MrgprB2 activation doses; parent Cmax ~30-60 nM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 2.0,
    },
    {
        "id": "imperatorin", "name": "Imperatorin", "chembl_id": "CHEMBL453805",
        "class": "Herbal Bioactive", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 15.0, "lit_ic50_source": "Preclinical MRGPRX2 inhibition (~10-20 uM); furanocoumarin phototoxicity & CYP inhibition disqualification flag",
        "oral_dose_mg": 50.0, "oral_dose_display": "50 mg (preclinical)",
        "cmax_parent_total_uM": 0.15, "cmax_total_conj_uM": 0.30, "fu": 0.10,
        "pk_source": "Preclinical rodent PK scaling (no human clinical PK trials)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 5.0,
    },
    # --- Micronutrients / Endogenous Metabolites ---
    {
        "id": "calcitriol", "name": "Vit D3 -> Calcitriol (Cholecalciferol Prodrug)", "chembl_id": "CHEMBL846",
        "class": "Micronutrient / Hormone", "primary_target": "VDR",
        "lit_ic50_uM": 0.00010, "lit_ic50_source": "Nuclear VDR Ki/IC50 (live ChEMBL CHEMBL1977 used when available)",
        "oral_dose_mg": 0.05, "oral_dose_display": "50 ug (2,000 IU) cholecalciferol prodrug [Rx calcitriol is 0.25-0.5 ug]",
        "cmax_parent_total_uM": 0.00010, "cmax_total_conj_uM": 0.00010, "fu": 0.004,
        "pk_source": "Human serum calcitriol 38-134 pM (mean 100 pM, fu=0.004 -> 0.4 pM unbound systemic; NOTE: oral cholecalciferol 2,000 IU acts via intracrine CYP27B1 conversion of 75-125 nM 25(OH)D inside immune/mast cells — distinct from Rx oral calcitriol 0.25-0.5 ug)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 0.01,
    },
    {
        "id": "ascorbic_acid", "name": "Vitamin C (Ascorbate)", "chembl_id": "CHEMBL196",
        "class": "Micronutrient / Hormone", "primary_target": "Plasma_Histamine",
        "lit_ic50_uM": 500.0, "lit_ic50_source": "Non-receptor antioxidant / plasma histamine modulation (~50-500 uM physiological range; no direct MRGPRX2 Ki)",
        "oral_dose_mg": 1000.0, "oral_dose_display": "1,000 mg PO",
        "cmax_parent_total_uM": 80.0, "cmax_total_conj_uM": 80.0, "fu": 1.00,
        "pk_source": "Levine et al. PNAS 1996 PMID:8623000 (human steady-state plasma saturation 70-85 uM at 1 g/day)",
        "ion_type": "acid", "pka": 4.17, "sol_vehicle_mM_cap": 50.0,
    },
    {
        "id": "butyric_acid", "name": "Butyrate (SCFA / Microbiome)", "chembl_id": "CHEMBL14227",
        "class": "Micronutrient / Hormone", "primary_target": "HDAC_MastCell",
        "lit_ic50_uM": 500.0, "lit_ic50_source": "Folkerts et al. Allergy 2020 PMID:32112426 (human mast-cell HDAC inhibition at 0.5-1.0 mM)",
        "oral_dose_mg": 1000.0, "oral_dose_display": "1,000 mg PO",
        "cmax_parent_total_uM": 10.0, "cmax_total_conj_uM": 10.0, "fu": 1.00,
        "pk_source": "Cummings et al. Gut 1987 (human peripheral venous butyrate ~1-10 uM vs colonic lumen 10-20 mM; rapid hepatic extraction)",
        "ion_type": "acid", "pka": 4.82, "sol_vehicle_mM_cap": 50.0,
    },
    # --- Existing OTC / Pharmacy Drugs & Benchmarks ---
    {
        "id": "bilastine", "name": "Bilastine (20 mg PO)", "chembl_id": "CHEMBL1742423",
        "class": "Existing Drug (2nd-gen H1)", "primary_target": "HRH1",
        "lit_ic50_uM": 0.044, "lit_ic50_source": "Corcostegui et al. 2005 (human HRH1 Ki=44-64 nM; ChEMBL CHEMBL231)",
        "oral_dose_mg": 20.0, "oral_dose_display": "20 mg PO",
        "cmax_parent_total_uM": 0.475, "cmax_total_conj_uM": 0.475, "fu": 0.13,
        "pk_source": "Bilastine Product Monograph & Jauregizar et al. (20 mg PO Cmax=220 ng/mL=475 nM; PPB 84-90%, fu=0.13; linear up to 80 mg/day)",
        "ion_type": "zwitterion", "pka": None, "sol_vehicle_mM_cap": 10.0,
    },
    {
        "id": "cetirizine", "name": "Cetirizine (10 mg PO)", "chembl_id": "CHEMBL1000",
        "class": "Existing Drug (2nd-gen H1)", "primary_target": "HRH1",
        "lit_ic50_uM": 0.006, "lit_ic50_source": "Gillard et al. Mol Pharmacol 2002 (human HRH1 Ki=6 nM; ChEMBL CHEMBL231)",
        "oral_dose_mg": 10.0, "oral_dose_display": "10 mg PO",
        "cmax_parent_total_uM": 0.800, "cmax_total_conj_uM": 0.800, "fu": 0.07,
        "pk_source": "FDA Zyrtec/Quzyttir Label NDA 022578/211415 (10 mg PO Cmax=311 ng/mL=800 nM; PPB 93%, fu=0.07)",
        "ion_type": "zwitterion", "pka": None, "sol_vehicle_mM_cap": 20.0,
    },
    {
        "id": "fexofenadine", "name": "Fexofenadine (180 mg PO)", "chembl_id": "CHEMBL914",
        "class": "Existing Drug (2nd-gen H1)", "primary_target": "HRH1",
        "lit_ic50_uM": 0.010, "lit_ic50_source": "Human HRH1 Ki (live ChEMBL CHEMBL231 Ki-priority median)",
        "oral_dose_mg": 180.0, "oral_dose_display": "180 mg PO",
        "cmax_parent_total_uM": 0.985, "cmax_total_conj_uM": 0.985, "fu": 0.35,
        "pk_source": "FDA Allegra Label (180 mg PO Cmax ~494 ng/mL=985 nM; PPB 60-70%, fu=0.35)",
        "ion_type": "zwitterion", "pka": None, "sol_vehicle_mM_cap": 10.0,
    },
    {
        "id": "rupatadine", "name": "Rupatadine (10 mg PO)", "chembl_id": "CHEMBL91397",
        "class": "Existing Drug (2nd-gen H1)", "primary_target": "HRH1",
        "lit_ic50_uM": 0.0016, "lit_ic50_source": "Merlos et al. (human HRH1 Ki + active metabolite desloratadine live ChEMBL CHEMBL1201 Ki)",
        "oral_dose_mg": 10.0, "oral_dose_display": "10 mg PO",
        "cmax_parent_total_uM": 0.00625, "cmax_total_conj_uM": 0.016, "fu": 0.0125,
        "pk_source": "Human rupatadine PK (10 mg PO parent Cmax=2.6 ng/mL=6.25 nM, fu=0.0125; active metabolite desloratadine unbound ~1.5 nM summed via exact fractional HRH1 occupancy)",
        "ion_type": "base", "pka": 7.8, "sol_vehicle_mM_cap": 10.0,
        "active_metabolite_chembl_id": "CHEMBL1201",
        "active_metabolite_name": "desloratadine",
        "active_metabolite_unbound_uM": 0.0015,
    },
    {
        "id": "ketotifen", "name": "Ketotifen (1 mg PO)", "chembl_id": "CHEMBL534",
        "class": "Existing Drug (H1+MC / Sedating)", "primary_target": "HRH1",
        "lit_ic50_uM": 0.0005, "lit_ic50_source": "Human HRH1 Ki (live ChEMBL CHEMBL231); mast-cell stabilization requires 10-100 uM",
        "oral_dose_mg": 1.0, "oral_dose_display": "1 mg PO",
        "cmax_parent_total_uM": 0.006, "cmax_total_conj_uM": 0.006, "fu": 0.25,
        "pk_source": "Ketotifen human PK (1 mg PO Cmax ~1.5-2.0 ng/mL = 5-6 nM; PPB 75%, fu=0.25)",
        "ion_type": "base", "pka": 8.4, "sol_vehicle_mM_cap": 10.0,
    },
    {
        "id": "cromolyn", "name": "Cromolyn (200 mg PO)", "chembl_id": "CHEMBL428880",
        "class": "Existing Drug (MC Stabilizer)", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 50.0, "lit_ic50_source": "Human skin/mast-cell stabilization ~10-100 uM (GPR35/Cl- channel; classic PK negative benchmark)",
        "oral_dose_mg": 200.0, "oral_dose_display": "200 mg PO",
        "cmax_parent_total_uM": 0.019, "cmax_total_conj_uM": 0.019, "fu": 0.35,
        "pk_source": "FDA Gastrocrom Label (<1% oral bioavailability; 200 mg PO Cmax ~8.9 ng/mL = 19 nM, fu ~0.35)",
        "ion_type": "acid", "pka": 2.0, "sol_vehicle_mM_cap": 20.0,
    },
    {
        "id": "famotidine", "name": "Famotidine (20 mg PO)", "chembl_id": "CHEMBL902",
        "class": "Existing Drug (Adjunct H2/LTRA)", "primary_target": "HRH2",
        "lit_ic50_uM": 0.018, "lit_ic50_source": "Human HRH2 Ki ~14-20 nM (live ChEMBL CHEMBL1941)",
        "oral_dose_mg": 20.0, "oral_dose_display": "20 mg PO",
        "cmax_parent_total_uM": 0.222, "cmax_total_conj_uM": 0.222, "fu": 0.82,
        "pk_source": "FDA Pepcid Label (20 mg PO Cmax ~75 ng/mL = 222 nM; PPB 15-20%, fu=0.82)",
        "ion_type": "base", "pka": 6.8, "sol_vehicle_mM_cap": 10.0,
    },
    {
        "id": "montelukast", "name": "Montelukast (10 mg PO)", "chembl_id": "CHEMBL787",
        "class": "Existing Drug (Adjunct H2/LTRA)", "primary_target": "CYSLTR1",
        "lit_ic50_uM": 0.001, "lit_ic50_source": "Human CYSLTR1 Ki ~0.5-1.5 nM (live ChEMBL CHEMBL1798)",
        "oral_dose_mg": 10.0, "oral_dose_display": "10 mg PO",
        "cmax_parent_total_uM": 0.657, "cmax_total_conj_uM": 0.657, "fu": 0.01,
        "pk_source": "FDA Singulair Label (10 mg PO adult Cmax ~385 ng/mL = 657 nM; PPB >99%, fu=0.01)",
        "ion_type": "acid", "pka": 4.4, "sol_vehicle_mM_cap": 5.0,
    },
    {
        "id": "menthol", "name": "Menthol (1% Topical)", "chembl_id": "CHEMBL470670",
        "class": "Topical OTC Antipruritic", "primary_target": "TRPM8",
        "lit_ic50_uM": 15.0, "lit_ic50_source": "Human TRPM8 EC50 ~10-35 uM (live ChEMBL CHEMBL1075319)",
        "oral_dose_mg": 100.0, "oral_dose_display": "100 mg PO / 1% Top",
        "cmax_parent_total_uM": 0.15, "cmax_total_conj_uM": 3.0, "fu": 0.30,
        "pk_source": "Gelal et al. Clin Pharmacol Ther 1999 (oral menthol rapidly glucuronidated; 1% topical crosses stratum corneum via small neutral MW 156 Da)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 20.0,
    },
    {
        "id": "pramoxine", "name": "Pramoxine (1% Topical)", "chembl_id": "CHEMBL1198",
        "class": "Topical OTC Antipruritic", "primary_target": "SCN9A_Nav",
        "lit_ic50_uM": 10.0, "lit_ic50_source": "Cutaneous Nav1.7/1.8 superficial epidermal C-fiber block (~5-20 uM; acts at intraepidermal nerve endings above papillary capillary sink)",
        "oral_dose_mg": 0.0, "oral_dose_display": "Topical-only (1% OTC)",
        "cmax_parent_total_uM": 0.0, "cmax_total_conj_uM": 0.0, "fu": 0.25,
        "pk_source": "Topical-only OTC local anesthetic (1% lotion/cream buffered pH ~6; targets superficial epidermal free nerve endings rather than deep dermal mast cells)",
        "ion_type": "base", "pka": 8.1, "sol_vehicle_mM_cap": 25.0,
    },
    {
        "id": "doxepin", "name": "Doxepin (25 mg PO / 5% Top)", "chembl_id": "CHEMBL1628227",
        "class": "Sedating / CHRM3 Flag", "primary_target": "HRH1",
        "lit_ic50_uM": 0.00024, "lit_ic50_source": "Human HRH1 Ki (live ChEMBL CHEMBL231); ALSO potent CHRM3 Ki = 15 nM (CHEMBL245)",
        "oral_dose_mg": 25.0, "oral_dose_display": "25 mg PO / 5% Top",
        "cmax_parent_total_uM": 0.031, "cmax_total_conj_uM": 0.031, "fu": 0.24,
        "pk_source": "FDA Doxepin Label (75 mg -> 26.1 ng/mL; scaled 25 mg -> 8.7 ng/mL = 31 nM, PPB 76%, fu=0.24)",
        "ion_type": "base", "pka": 9.0, "sol_vehicle_mM_cap": 25.0,
    },
    {
        "id": "diphenhydramine", "name": "Diphenhydramine (50 mg PO)", "chembl_id": "CHEMBL657",
        "class": "Sedating / CHRM3 Flag", "primary_target": "HRH1",
        "lit_ic50_uM": 0.017, "lit_ic50_source": "Human HRH1 Ki (live ChEMBL CHEMBL231); ALSO potent CHRM3 antimuscarinic Ki = 137 nM (CHEMBL245)",
        "oral_dose_mg": 50.0, "oral_dose_display": "50 mg PO",
        "cmax_parent_total_uM": 0.258, "cmax_total_conj_uM": 0.258, "fu": 0.18,
        "pk_source": "Blyden/Greenblatt human PK (50 mg PO Cmax=66 ng/mL=258 nM; PPB 80-85%, fu=0.18)",
        "ion_type": "base", "pka": 9.0, "sol_vehicle_mM_cap": 25.0,
    },
    {
        "id": "capsaicin", "name": "Capsaicin (Topical vs Oral)", "chembl_id": "CHEMBL294199",
        "class": "Dual-Edge Benchmark", "primary_target": "TRPV1",
        "lit_ic50_uM": 0.050, "lit_ic50_source": "Human TRPV1 Ki-priority live ChEMBL CHEMBL4794 ([3H]-RTX radioligand Ki=1.105 uM vs functional Ca2+ EC50 ~35 nM due to receptor reserve; oral triggers flares, repeated topical desensitizes)",
        "oral_dose_mg": 5.0, "oral_dose_display": "5 mg PO / 0.075% Top",
        "cmax_parent_total_uM": 0.008, "cmax_total_conj_uM": 0.008, "fu": 0.10,
        "pk_source": "Chaiyasit et al. 2009 (5 g chili ~26.6 mg capsaicin -> Cmax ~2.5 ng/mL = 8 nM; OTC 0.075% cream = 2.45 mM)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 2.45,
    },
    {
        "id": "ep262", "name": "EP262 (Clinical MRGPRX2 Anchor)", "chembl_id": None,
        "smiles_override": "O=C(N[C@@H]1CCC[C@H](Nc2cc(C(F)(F)F)nc3ccc(Cl)cc23)C1)c1cn(CC(F)(F)F)nc1Cl",
        "class": "Clinical Anchor (Rx Pipeline)", "primary_target": "MRGPRX2",
        "lit_ic50_uM": 0.005, "lit_ic50_source": "Escient/Incyte clinical MRGPRX2 antagonist potency benchmark (~1-10 nM)",
        "oral_dose_mg": 30.0, "oral_dose_display": "30 mg PO (Phase 1/2)",
        "cmax_parent_total_uM": 0.30, "cmax_total_conj_uM": 0.30, "fu": 0.05,
        "pk_source": "Phase 1/2 clinical reference anchor (unbound plasma >> nM MRGPRX2 IC50)",
        "ion_type": "neutral", "pka": None, "sol_vehicle_mM_cap": 2.0,
    },
]


def http_get_json(url: str, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (2 ** a))
    raise RuntimeError(f"GET failed {url}: {last_err}")


def fetch_chembl_mol_and_activities(chembl_id: str) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Fetch canonical isomeric SMILES and live human target bioactivities from ChEMBL.
    Strictly prioritizes binding Ki over IC50/EC50/Kd (identical to Modules 03 and 04a)
    so every receptor potency is 100% consistent across the entire pipeline."""
    mol_data = http_get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json")
    smi = (mol_data.get("molecule_structures") or {}).get("canonical_smiles")
    hier = mol_data.get("molecule_hierarchy") or {}
    parent_id = hier.get("parent_chembl_id") or chembl_id
    id_set = sorted({chembl_id, parent_id})
    target_ids = ",".join(TARGETS.values())
    act_url = (
        f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
        f"molecule_chembl_id__in={','.join(id_set)}&target_chembl_id__in={target_ids}"
        f"&standard_type__in=Ki,IC50,EC50,Kd&standard_units=nM&limit=500"
    )
    act_data = http_get_json(act_url)
    ki_by_tid: dict[str, list[float]] = {}
    other_by_tid: dict[str, list[float]] = {}
    other_types: dict[str, set[str]] = {}
    for row in act_data.get("activities", []):
        if row.get("standard_relation") not in ("=", "~", None):
            continue
        val = row.get("standard_value")
        if val is None:
            continue
        try:
            v_nm = float(val)
        except ValueError:
            continue
        if v_nm <= 0 or v_nm > 1e8:
            continue
        tid = row["target_chembl_id"]
        stype = str(row.get("standard_type", ""))
        if stype == "Ki":
            ki_by_tid.setdefault(tid, []).append(v_nm)
        else:
            other_by_tid.setdefault(tid, []).append(v_nm)
            other_types.setdefault(tid, set()).add(stype)

    summary: dict[str, dict[str, Any]] = {}
    for sym, tid in TARGETS.items():
        if ki_by_tid.get(tid):
            vals = ki_by_tid[tid]
            used_types = ["Ki"]
        elif other_by_tid.get(tid):
            vals = other_by_tid[tid]
            used_types = sorted(other_types[tid])
        else:
            continue
        med_nm = statistics.median(vals)
        summary[sym] = {
            "n": len(vals),
            "median_nM": round(med_nm, 3),
            "median_uM": round(med_nm / 1000.0, 6),
            "pActivity": round(9.0 - math.log10(med_nm), 3),
            "types": used_types,
        }
    return smi, summary


def neutral_fraction_ph55(ion_type: str, pka: float | None) -> float:
    """Exact Henderson-Hasselbalch neutral fraction at skin surface pH 5.5
    (with 2-log zwitterion LogD_5.5 permeation penalty = 0.01 for zwitterions)."""
    if ion_type == "neutral" or pka is None:
        return 0.01 if ion_type == "zwitterion" else 1.0
    if ion_type == "acid":
        return 1.0 / (1.0 + 10.0 ** (SKIN_PH - pka))
    if ion_type == "base":
        return 1.0 / (1.0 + 10.0 ** (pka - SKIN_PH))
    return 1.0


def rdkit_profile(smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    qed_v = float(QED.qed(mol))
    arom_prop = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(1, mol.GetNumHeavyAtoms())

    # Potts-Guy (1992): log10(Kp_sc_neutral [cm/h]) = -2.72 + 0.71*cLogP - 0.0061*MW
    log_kp_neutral = -2.72 + 0.71 * clogp - 0.0061 * mw
    # Delaney ESOL (2004): log10(S_aq [mol/L]) = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RB - 0.74*AP
    log_s_esol = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rot - 0.74 * arom_prop
    esol_aq_mM = (10.0 ** log_s_esol) * 1000.0

    # PAINS + Brenk alerts
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)
    pains_hits = [m.GetDescription() for m in pains_cat.GetMatches(mol)]

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    brenk_hits = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]

    return {
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "qed": round(qed_v, 3),
        "log_kp_neutral_cm_h": round(log_kp_neutral, 3),
        "esol_aq_sol_mM": round(esol_aq_mM, 5),
        "pains_alerts": pains_hits,
        "brenk_alerts": brenk_hits[:4],
        "has_pains": len(pains_hits) > 0,
    }


def main() -> None:
    print(
        f"[02] Auditing {len(COMPOUND_PANEL)} compounds against live ChEMBL (Ki-priority, 9 targets) "
        "+ Oral Guillotine + Cleek–Bunge/Higuchi Topical Bypass...",
        flush=True,
    )

    # Fetch live ChEMBL HRH1 Ki for active metabolite desloratadine (CHEMBL1201) for rupatadine occupancy math
    _, deslor_acts = fetch_chembl_mol_and_activities("CHEMBL1201")
    deslor_hrh1_uM = deslor_acts["HRH1"]["median_uM"] if "HRH1" in deslor_acts else 0.0004
    print(f"  Live ChEMBL active metabolite desloratadine (CHEMBL1201) HRH1 Ki = {deslor_hrh1_uM*1000:.3f} nM", flush=True)

    records: list[dict[str, Any]] = []
    for idx, c in enumerate(COMPOUND_PANEL, 1):
        chembl_id = c["chembl_id"]
        if chembl_id:
            smi, acts = fetch_chembl_mol_and_activities(chembl_id)
            time.sleep(0.12)
        else:
            smi, acts = c["smiles_override"], {}

        assert smi, f"No SMILES for {c['id']}"
        physchem = rdkit_profile(smi)
        mw = physchem["mw"]
        fu = float(c["fu"])
        # Interstitial dermal albumin (~50% of plasma albumin) sensitivity bound
        fu_dermis_interstitial = 1.0 / (1.0 + 0.5 * (1.0 / fu - 1.0)) if fu < 1.0 else 1.0

        # Primary potency (live ChEMBL Ki-priority when available for primary target)
        pt = c["primary_target"]
        if pt in acts:
            primary_ic50_uM = acts[pt]["median_uM"]
            ic50_origin = f"ChEMBL live ({pt}, n={acts[pt]['n']}, {'/'.join(acts[pt]['types'])})"
        else:
            primary_ic50_uM = float(c["lit_ic50_uM"])
            ic50_origin = f"Literature ({c['lit_ic50_source']})"

        # Exact Oral Unbound Exposure & Fractional Occupancy
        cmax_u_parent = float(c["cmax_parent_total_uM"]) * fu
        cmax_u_conj = float(c["cmax_total_conj_uM"]) * fu
        met_oem = 0.0
        cmax_u_met = 0.0
        if "active_metabolite_unbound_uM" in c:
            cmax_u_met = float(c["active_metabolite_unbound_uM"])
            met_oem = cmax_u_met / deslor_hrh1_uM

        cmax_u_oral = cmax_u_parent + cmax_u_met
        oem_oral = ((cmax_u_parent / primary_ic50_uM) if (primary_ic50_uM > 0 and cmax_u_parent > 0) else 0.0) + met_oem
        oem_oral_conj_ceil = max(
            oem_oral,
            ((cmax_u_conj / primary_ic50_uM) if (primary_ic50_uM > 0 and cmax_u_conj > 0) else 0.0) + met_oem,
        )

        # Cleek-Bunge (1993) series skin permeability + Henderson-Hasselbalch (pH 5.5) + Kasting polar shunt
        f_neut = neutral_fraction_ph55(c["ion_type"], c["pka"])
        kp_sc_lip = (10.0 ** physchem["log_kp_neutral_cm_h"]) * f_neut
        kp_sc_pol = 1.5e-4 / math.sqrt(mw)
        kp_sc = kp_sc_lip + kp_sc_pol
        kp_ve = 2.6 / math.sqrt(mw)
        kp_eff_cm_h = 1.0 / (1.0 / kp_sc + 1.0 / kp_ve)

        # (a) Primary Higuchi Thermodynamic Aqueous Equilibrium (activity <= 1; capped at Delaney ESOL S_aq)
        c_1pct_mM = 10000.0 / mw
        c_donor_aq_mM = min(c_1pct_mM, physchem["esol_aq_sol_mM"])
        sat_pct_aq = round((physchem["esol_aq_sol_mM"] * mw) / 10000.0, 5)
        c_derm_u_aq_uM = (c_donor_aq_mM * 1000.0) * (kp_eff_cm_h / (kp_eff_cm_h + CL_CAP_CM_H)) * fu
        oem_topical_aq = (c_derm_u_aq_uM / primary_ic50_uM) if primary_ic50_uM > 0 else 0.0

        # (b) Interstitial albumin sensitivity (50% plasma albumin) under thermodynamic equilibrium
        c_derm_u_int_uM = (c_donor_aq_mM * 1000.0) * (kp_eff_cm_h / (kp_eff_cm_h + CL_CAP_CM_H)) * fu_dermis_interstitial
        oem_topical_interstitial_aq = (c_derm_u_int_uM / primary_ic50_uM) if primary_ic50_uM > 0 else 0.0

        # (c) Cosolvent/penetration-enhancer formulation ceiling (never below pure aqueous ESOL saturation)
        sol_cap_mM = max(float(c["sol_vehicle_mM_cap"]), physchem["esol_aq_sol_mM"])
        c_donor_enh_mM = min(c_1pct_mM, sol_cap_mM)
        sat_pct_enh = round((sol_cap_mM * mw) / 10000.0, 4)
        c_derm_u_enh_uM = (c_donor_enh_mM * 1000.0) * (kp_eff_cm_h / (kp_eff_cm_h + CL_CAP_CM_H)) * fu
        oem_topical_enhancer = (c_derm_u_enh_uM / primary_ic50_uM) if primary_ic50_uM > 0 else 0.0

        # Primary topical metric = strict Higuchi aqueous thermodynamic equilibrium!
        oem_topical = oem_topical_aq

        # Classify Guillotine Quadrant using exact primary oral & thermodynamic topical OEMs
        if oem_oral >= 1.0:
            pk_verdict = "ORAL_VIABLE"
        elif oem_oral >= 0.1:
            pk_verdict = "ORAL_BORDERLINE"
        elif oem_topical >= 1.0:
            pk_verdict = "ORAL_GUILLOTINED__TOPICAL_VIABLE"
        elif oem_topical >= 0.1:
            pk_verdict = "ORAL_GUILLOTINED__TOPICAL_BORDERLINE"
        else:
            pk_verdict = "DUAL_ROUTE_BARRIER"

        # Sweat-sparing CHRM3 check using BOTH live ChEMBL Ki AND clinical unbound occupancy (Cmax,u / Ki_CHRM3)
        chrm3_ki_nM = acts["CHRM3"]["median_nM"] if "CHRM3" in acts else None
        hrh1_ki_nM = acts["HRH1"]["median_nM"] if "HRH1" in acts else None
        chrm3_occ_ratio = round((cmax_u_parent * 1000.0) / chrm3_ki_nM, 4) if (chrm3_ki_nM and cmax_u_parent > 0) else None
        # Pharmacologically relevant M3 blockade: Ki < 200 nM AND unbound plasma occupancy ratio >= 0.05 (~>=5% M3 occupancy)
        chrm3_flag = bool(chrm3_ki_nM is not None and chrm3_ki_nM < 200.0 and chrm3_occ_ratio is not None and chrm3_occ_ratio >= 0.05)

        rec = {
            "id": c["id"],
            "name": c["name"],
            "chembl_id": chembl_id or "CUSTOM_ISO",
            "class": c["class"],
            "primary_target": pt,
            **physchem,
            "ion_type": c["ion_type"],
            "pka": c["pka"],
            "f_neutral_ph55": round(f_neut, 5),
            "primary_ic50_uM": round(primary_ic50_uM, 6),
            "ic50_origin": ic50_origin,
            "oral_dose_mg": c["oral_dose_mg"],
            "oral_dose_display": c["oral_dose_display"],
            "cmax_parent_total_uM": c["cmax_parent_total_uM"],
            "cmax_total_conj_uM": c["cmax_total_conj_uM"],
            "fu": fu,
            "fu_dermis_interstitial": round(fu_dermis_interstitial, 4),
            "cmax_unbound_oral_uM": round(cmax_u_oral, 7),
            "oem_oral": round(oem_oral, 6),
            "oem_oral_conj_ceil": round(oem_oral_conj_ceil, 6),
            "kp_sc_cm_h": round(kp_sc, 6),
            "kp_ve_cm_h": round(kp_ve, 6),
            "kp_eff_cm_h": round(kp_eff_cm_h, 6),
            "c_donor_mM": round(c_donor_aq_mM, 5),
            "sol_aq_sat_pct_wv": sat_pct_aq,
            "sol_vehicle_mM_cap": sol_cap_mM,
            "sol_enhancer_sat_pct_wv": sat_pct_enh,
            "c_donor_enhancer_mM": round(c_donor_enh_mM, 3),
            "c_dermis_unbound_uM": round(c_derm_u_aq_uM, 5),
            "oem_topical": round(oem_topical_aq, 5),
            "oem_topical_interstitial_aq": round(oem_topical_interstitial_aq, 5),
            "oem_topical_enhancer": round(oem_topical_enhancer, 5),
            "pk_verdict": pk_verdict,
            "chembl_hrh1_nM": hrh1_ki_nM,
            "chembl_chrm3_nM": chrm3_ki_nM,
            "chrm3_unbound_occupancy_ratio": chrm3_occ_ratio,
            "chrm3_sweat_suppression_flag": chrm3_flag,
            "chembl_activities": acts,
            "pk_source": c["pk_source"],
            "lit_ic50_source": c["lit_ic50_source"],
        }
        records.append(rec)
        print(
            f"  [{idx:02d}/{len(COMPOUND_PANEL)}] {c['name']:36s} | {pt:7s} Ki/IC50={primary_ic50_uM:8.4f}uM | "
            f"OEM_oral={oem_oral:8.4f} | OEM_top(aq)={oem_topical_aq:7.4f} (enh={oem_topical_enhancer:7.3f}) | "
            f"CHRM3={str(chrm3_ki_nM):>7s}nM (occ={str(chrm3_occ_ratio):>6s}) | {pk_verdict}",
            flush=True,
        )

    out = {
        "schema": "10-urticaria-accessible-interventions-audit-m02-v2",
        "model_constants": {
            "potts_guy_sc": "Kp_sc_lip = 10^(-2.72 + 0.71*cLogP - 0.0061*MW) * f_neutral(pH 5.5)",
            "polar_shunt_sc": "Kp_sc_pol = 1.5e-4 / sqrt(MW) [cm/h]",
            "cleek_bunge_ve": "Kp_ve = 2.6 / sqrt(MW) [cm/h] (PMID:8483831)",
            "series_kp_eff": "Kp_eff = 1 / (1/(Kp_sc_lip + Kp_sc_pol) + 1/Kp_ve)",
            "higuchi_aq_cap": "C_donor_aq = min(pct*10000/MW, S_aq_ESOL [Delaney 2004])",
            "dermal_capillary_clearance_cm_h": CL_CAP_CM_H,
            "skin_surface_pH": SKIN_PH,
            "donor_vehicle_pct_wv": 1.0,
            "desloratadine_chembl1201_hrh1_uM": round(deslor_hrh1_uM, 6),
        },
        "n_compounds": len(records),
        "compounds": records,
    }
    (PROC_DIR / "chembl_pk_guillotine.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    csv_cols = [
        "id", "name", "chembl_id", "class", "primary_target", "mw", "clogp", "tpsa", "qed",
        "has_pains", "esol_aq_sol_mM", "f_neutral_ph55", "kp_eff_cm_h", "primary_ic50_uM",
        "cmax_unbound_oral_uM", "oem_oral", "oem_oral_conj_ceil", "c_dermis_unbound_uM",
        "oem_topical", "oem_topical_interstitial_aq", "oem_topical_enhancer",
        "chembl_hrh1_nM", "chembl_chrm3_nM", "chrm3_unbound_occupancy_ratio",
        "chrm3_sweat_suppression_flag", "pk_verdict",
    ]
    with open(PROC_DIR / "chembl_pk_guillotine.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in csv_cols})

    phytos = [r for r in records if r["class"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    oral_pass_phyto = sum(1 for r in phytos if r["oem_oral"] >= 0.1)
    top_pass_phyto_aq = sum(1 for r in phytos if r["oem_topical"] >= 0.1)
    top_pass_phyto_enh = sum(1 for r in phytos if r["oem_topical_enhancer"] >= 0.1)
    pains_phyto = sum(1 for r in phytos if r["has_pains"])
    print("\n=== MODULE 02 v2 ORAL GUILLOTINE & HIGUCHI/CLEEK-BUNGE SUMMARY ===")
    print(
        f"Phytochemicals/Herbals (n={len(phytos)}): Oral >=0.1 = {oral_pass_phyto}/{len(phytos)} | "
        f"Topical Aq >=0.1 = {top_pass_phyto_aq}/{len(phytos)} | "
        f"Topical Enhancer >=0.1 = {top_pass_phyto_enh}/{len(phytos)} | "
        f"PAINS = {pains_phyto}/{len(phytos)}"
    )
    print(f"Saved: {PROC_DIR / 'chembl_pk_guillotine.json'} & .csv")


if __name__ == "__main__":
    main()
