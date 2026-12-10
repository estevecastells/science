#!/usr/bin/env python3
"""
Module 01 — Live Systematic Human Evidence & Clinical Trial Audit (`10-urticaria-accessible-interventions-audit`).

Queries live public biomedical databases (NCBI PubMed E-utilities + ClinicalTrials.gov REST API v2)
for 41 interventions spanning:
  - Non-pharmacological protocols (sweat desensitization, barrier/keratolytic pore care, cooling/TRPM8,
    low-pseudoallergen diet, low-histamine diet)
  - Micronutrients, fatty acids & microbiome supplements (Vitamin D3, Vitamin C, Omega-3, Probiotics/Butyrate,
    DAO enzyme, Magnesium/L-theanine/Zinc)
  - Dietary phytochemicals & herbal bioactives (Quercetin, Luteolin, Apigenin, Kaempferol, EGCG, Osthole,
    Paeoniflorin, Paeonol, Shikonin, Rosmarinic acid, Curcumin, Resveratrol, Baicalein, Imperatorin)
  - Existing OTC/pharmacy drugs & specialist reference anchors (Bilastine, Cetirizine, Fexofenadine,
    Rupatadine, Ketotifen, Sodium cromoglicate, Famotidine, Montelukast, Topical Menthol, Topical Pramoxine,
    Topical Doxepin, Topical Capsaicin, Diphenhydramine, Omalizumab, Dupilumab, Remibrutinib)

Strictly separates Cholinergic Urticaria (CholU) vs Chronic Spontaneous Urticaria (CSU) human evidence
so CSU trials are never conflated with CholU evidence, and programmatically adjudicates ClinicalTrials.gov
interventional trials so biologic trials or rescue-medication mentions are never miscredited.
"""
from __future__ import annotations

import csv
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Force IPv4 when running in IPv4-only Linux containers to avoid IPv6 connect timeouts.
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # type: ignore[no-untyped-def]
    return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "estevecastells-science-open-research/1.0 (https://github.com/estevecastells/science)"

# Landmark & methodological PMIDs cited directly in MANUSCRIPT.md, verified live via NCBI esummary
MANDATORY_MANUSCRIPT_PMIDS: list[str] = [
    "9414116", "15333514", "25517090", "28288109", "24507460", "25155458",
    "1608900", "25981032", "41115533", "27584969", "32345077", "3905713",
    "39236849", "30085322", "7604646", "8993958", "8623000", "32112426",
    "19796222", "21364312", "8483831", "2650586", "2420246", "24798647",
    "32707128", "41677650", "36107396", "15154768", "34536239", "27584968",
    "10718847", "20131845",
]

INTERVENTIONS: list[dict[str, Any]] = [
    # --- Category 1: Non-pharmacological protocols ---
    {
        "id": "sweat_therapy",
        "name": "Controlled Sweat Therapy / Desensitization",
        "category": "Non-Pharmacological",
        "route": "Behavioral / Specialist Protocol",
        "primary_mechanism": "Behavioral daily sweating (hypohidrotic CholU pore clearance) vs specialist subcutaneous autologous-sweat desensitization (sweat-allergic CholU)",
        "pubmed_term": '("sweat therapy"[tiab] OR "sweating therapy"[tiab] OR "sweat desensitization"[tiab] OR "autologous sweat"[tiab] OR "desensitization with sweat"[tiab] OR ("daily bathing"[tiab] AND "sweat"[tiab]))',
        "ctgov_term": "sweat therapy OR sweat desensitization OR autologous sweat OR bathing therapy",
        "ctgov_match_regex": r"sweat\s*(therapy|desensiti|training|bath)|autologous\s*sweat|bathing\s*therapy|exercise\s*desensiti",
        "landmark_query": '"cholinergic urticaria"[tiab] AND ("sweat therapy"[tiab] OR "sweating therapy"[tiab] OR "autologous sweat"[tiab] OR "desensitization"[tiab])',
        "curated_evidence_note": "Strictly distinguishes TWO protocols: (1) behavioral daily controlled sweating/bathing cohorts in hypohidrotic CholU (Kobayashi/Fukunaga/Tokura; observational/case series only, 0 registered interventional CT.gov RCTs) vs (2) specialist subcutaneous autologous-sweat rapid desensitization (Kozaru et al. Allergol Int 2011 PMID:21364312) for sweat-allergic CholU, where uncontrolled thermal sweating risks anaphylaxis.",
    },
    {
        "id": "barrier_keratolytic",
        "name": "Barrier & Keratolytic Pore Care (Urea/Salicylic)",
        "category": "Non-Pharmacological",
        "route": "Topical Dermocosmetic",
        "primary_mechanism": "Stratum corneum hydration & keratolysis of follicular/acrosyringial keratin plugs",
        "pubmed_term": '("keratolytic"[tiab] OR "topical urea"[tiab] OR "urea cream"[tiab] OR "salicylic acid"[tiab] OR "emollient"[tiab] OR "moisturizer"[tiab] OR "skin barrier"[tiab])',
        "ctgov_term": "emollient OR moisturizer OR keratolytic OR urea",
        "ctgov_match_regex": r"emollient|moisturi|keratolytic|\burea\b|salicylic",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND ("keratolytic"[tiab] OR "keratin plug"[tiab] OR "acrosyringium"[tiab] OR "moisturizer"[tiab] OR "emollient"[tiab])',
        "curated_evidence_note": "Mechanistically grounded for follicular/porokeratotic hypohidrotic CholU (keratin plugging of eccrine ducts documented histologically); human evidence is observational/histological with no dedicated CholU RCT.",
    },
    {
        "id": "cooling_trpm8",
        "name": "Local Cooling / Cold Application",
        "category": "Non-Pharmacological",
        "route": "Physical (Non-Chemical)",
        "primary_mechanism": "TRPM8 cold-fiber activation inhibiting spinal pruriceptive & TRPV1/MRGPRX2 itch transmission; stops core/skin thermal drive",
        "pubmed_term": '(("cooling"[tiab] OR "cold pack"[tiab] OR "cold compress"[tiab] OR "TRPM8"[tiab]) NOT "cold urticaria"[tiab] NOT "ice cube test"[tiab] NOT "allergic rhinitis"[tiab] NOT "forced-air"[tiab])',
        "ctgov_term": "cooling OR cold compress OR TRPM8",
        "ctgov_match_regex": r"cooling|cold\s*(pack|compress|application)|trpm8",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "urticaria"[tiab]) AND ("cooling"[tiab] OR "TRPM8"[tiab]) AND ("itch"[tiab] OR "pruritus"[tiab] OR "mast cell"[tiab]) NOT "cold urticaria"[tiab] NOT "allergic rhinitis"[tiab] NOT "forced-air"[tiab]',
        "curated_evidence_note": "Rapid acute physical symptom mitigation in CholU (reversing thermal stimulus + TRPM8 spinal itch gating); avoid only if comorbid cold urticaria is present; zero formal CholU RCTs.",
    },
    {
        "id": "low_pseudoallergen_diet",
        "name": "Low-Pseudoallergen Diet (Charite Protocol)",
        "category": "Non-Pharmacological",
        "route": "Dietary",
        "primary_mechanism": "Removal of dietary salicylates, aromatic compounds, food additives & biogenic triggers that prime non-IgE mast-cell activation",
        "pubmed_term": '("pseudoallergen"[tiab] OR "pseudoallergen-free"[tiab] OR "pseudoallergic diet"[tiab])',
        "ctgov_term": "pseudoallergen",
        "ctgov_match_regex": r"pseudoallergen",
        "landmark_query": '"chronic urticaria"[tiab] AND "pseudoallergen"[tiab]',
        "curated_evidence_note": "Controlled prospective human trials (Magerl et al. Allergy 2010 PMID:19796222; review Yeung et al. JAAD 2015 PMID:25981032) showed ~30-50% responder rates in CSU after 3-4 weeks; ZERO dedicated CholU RCTs.",
    },
    {
        "id": "low_histamine_diet",
        "name": "Low-Histamine Diet",
        "category": "Non-Pharmacological",
        "route": "Dietary",
        "primary_mechanism": "Reduction of exogenous dietary histamine load (aged cheese, fermented foods, alcohol, cured meats)",
        "pubmed_term": '("low-histamine"[tiab] OR "histamine-free"[tiab] OR "histamine diet"[tiab])',
        "ctgov_term": "low histamine diet",
        "ctgov_match_regex": r"histamine.*diet|low.?histamine",
        "landmark_query": '"urticaria"[tiab] AND ("low-histamine"[tiab] OR "histamine-free"[tiab])',
        "curated_evidence_note": "Small open/prospective CSU studies show modest UAS7 reduction in a subset; systematic reviews (PMID:30085322, PMID:39236849) grade certainty as low/subset-only; ZERO CholU RCTs.",
    },
    # --- Category 2: Micronutrients, fatty acids & microbiome ---
    {
        "id": "vitamin_d3",
        "name": "Vitamin D3 (Cholecalciferol)",
        "category": "Micronutrient / Supplement",
        "route": "Oral",
        "primary_mechanism": "Nuclear VDR signaling (calcitriol ~0.1 nM) downregulating FcεRI/Th2 cytokines and stabilizing mast-cell maturation",
        "pubmed_term": '("vitamin D"[tiab] OR "cholecalciferol"[tiab] OR "25-hydroxyvitamin D"[tiab])',
        "ctgov_term": "vitamin D",
        "landmark_query": '("chronic urticaria"[tiab] OR "chronic spontaneous urticaria"[tiab]) AND "vitamin D"[tiab] AND ("randomized"[tiab] OR "meta-analysis"[tiab])',
        "curated_evidence_note": "Strongest supplement evidence in CSU: multiple RCTs & meta-analyses show significant UAS7 reduction as add-on therapy specifically in Vitamin D-deficient patients; no CholU-specific RCT yet.",
    },
    {
        "id": "vitamin_c",
        "name": "Vitamin C (Ascorbic Acid)",
        "category": "Micronutrient / Supplement",
        "route": "Oral",
        "primary_mechanism": "Antioxidant cofactor associated with faster plasma histamine degradation in small human PK studies",
        "pubmed_term": '("vitamin C"[tiab] OR "ascorbic acid"[tiab] OR "ascorbate"[tiab])',
        "ctgov_term": "vitamin C OR ascorbic acid",
        "landmark_query": '("urticaria"[tiab] OR "histamine"[tiab]) AND ("ascorbic acid"[tiab] OR "vitamin C"[tiab]) AND ("trial"[tiab] OR "human"[tiab])',
        "curated_evidence_note": "Small human studies show reduced blood histamine with 1-2 g/day ascorbate, but virtually NO blinded RCTs in CSU or CholU.",
    },
    {
        "id": "omega3",
        "name": "Omega-3 Fatty Acids (EPA/DHA)",
        "category": "Micronutrient / Supplement",
        "route": "Oral",
        "primary_mechanism": "Shifts eicosanoid synthesis away from arachidonic-derived PGD2/LTC4 toward resolvins/protectins",
        "pubmed_term": '("omega-3"[tiab] OR "fish oil"[tiab] OR "eicosapentaenoic"[tiab] OR "docosahexaenoic"[tiab])',
        "ctgov_term": "omega-3 OR fish oil",
        "landmark_query": '("urticaria"[tiab] OR "mast cell"[tiab]) AND ("omega-3"[tiab] OR "eicosapentaenoic"[tiab] OR "fish oil"[tiab])',
        "curated_evidence_note": "Mechanistically plausible lipid-mediator modulation, but human clinical evidence in CSU/CholU is minimal (isolated small studies, no confirmatory RCTs).",
    },
    {
        "id": "probiotics_butyrate",
        "name": "Probiotics / Prebiotics (Butyrate Axis)",
        "category": "Micronutrient / Supplement",
        "route": "Oral",
        "primary_mechanism": "Gut-skin axis & SCFA butyrate HDAC inhibition suppressing mast-cell KIT/FcεRI signaling (ex vivo/murine)",
        "pubmed_term": '("probiotic"[tiab] OR "probiotics"[tiab] OR "butyrate"[tiab] OR "short-chain fatty acid"[tiab])',
        "ctgov_term": "probiotic OR synbiotic",
        "landmark_query": '("chronic urticaria"[tiab] OR "chronic spontaneous urticaria"[tiab]) AND ("probiotic"[tiab] OR "probiotics"[tiab] OR "synbiotic"[tiab])',
        "curated_evidence_note": "Emerging small RCTs in CSU (adjunct Lactobacillus/Bifidobacterium synbiotics) show modest/mixed UAS7 signals; butyrate mast-cell HDAC inhibition is strong ex vivo/murine; ZERO CholU RCTs.",
    },
    {
        "id": "dao_enzyme",
        "name": "Diamine Oxidase (DAO) Supplement",
        "category": "Micronutrient / Supplement",
        "route": "Oral (Gut Lumen)",
        "primary_mechanism": "Intraluminal degradation of dietary histamine prior to absorption (does NOT act systemically on dermal mast cells)",
        "pubmed_term": '("diamine oxidase"[tiab] AND ("supplement"[tiab] OR "supplementation"[tiab] OR "oral"[tiab] OR "capsules"[tiab]))',
        "ctgov_term": "diamine oxidase",
        "landmark_query": '"urticaria"[tiab] AND "diamine oxidase"[tiab]',
        "curated_evidence_note": "Small open/pilot CSU studies in patients with low baseline serum DAO; acts only on dietary histamine in the gut lumen, NOT on endogenous dermal mast-cell degranulation during CholU flares.",
    },
    {
        "id": "zinc_magnesium_theanine",
        "name": "Magnesium / L-Theanine / Zinc",
        "category": "Micronutrient / Supplement",
        "route": "Oral",
        "primary_mechanism": "Putative autonomic stress dampening (L-theanine/Mg) or zinc mast-cell granule stabilization",
        "pubmed_term": '("L-theanine"[tiab] OR ("magnesium"[tiab] AND "supplementation"[tiab]) OR ("zinc"[tiab] AND "supplementation"[tiab]))',
        "ctgov_term": "magnesium OR theanine OR zinc",
        "landmark_query": '"chronic urticaria"[tiab] AND ("zinc"[tiab] OR "magnesium"[tiab] OR "theanine"[tiab])',
        "curated_evidence_note": "Observational serum zinc deficiency associations exist in CSU, but essentially ZERO rigorous human RCTs in CSU or CholU; commonly overclaimed online.",
    },
    # --- Category 3: Dietary phytochemicals & herbal bioactives ---
    {
        "id": "quercetin",
        "name": "Quercetin",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "In vitro mast-cell degranulation & MRGPRX2/NF-kB inhibition (onion, capers, apple peel)",
        "pubmed_term": '"quercetin"[tiab]',
        "ctgov_term": "quercetin",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "quercetin"[tiab]',
        "curated_evidence_note": "Robust in vitro inhibition of human mast cells (IC50 ~10-50 uM), yet heavily conjugated (>95% glucuronide/sulfate) upon oral dosing so unbound plasma aglycone is nanomolar; NO confirmed CSU/CholU RCT.",
    },
    {
        "id": "luteolin",
        "name": "Luteolin",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "In vitro human mast-cell & MRGPRX2 inhibition (celery, parsley, chamomile; Theoharides studies)",
        "pubmed_term": '"luteolin"[tiab]',
        "ctgov_term": "luteolin",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "luteolin"[tiab]',
        "curated_evidence_note": "Potent in vitro inhibitor of human LAD2/primary mast cells (IC50 ~5-20 uM), but severe oral first-pass glucuronidation limits free plasma levels; ZERO urticaria RCTs.",
    },
    {
        "id": "apigenin",
        "name": "Apigenin",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "Flavone suppressing basophil/mast-cell IL-4/histamine release in vitro (chamomile, parsley)",
        "pubmed_term": '"apigenin"[tiab]',
        "ctgov_term": "apigenin",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "apigenin"[tiab]',
        "curated_evidence_note": "Preclinical mast-cell activity only; very low oral solubility and free plasma exposure; ZERO human urticaria trials.",
    },
    {
        "id": "kaempferol",
        "name": "Kaempferol",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "Flavonol inhibiting FcεRI/MRGPRX2 mast-cell activation in vitro (kale, tea, broccoli)",
        "pubmed_term": '"kaempferol"[tiab]',
        "ctgov_term": "kaempferol",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "kaempferol"[tiab]',
        "curated_evidence_note": "Preclinical/in vitro mast-cell studies only; extensive oral conjugation; ZERO human urticaria trials.",
    },
    {
        "id": "egcg",
        "name": "EGCG (Green Tea Catechin)",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "Polyphenol inhibiting mast-cell FcεRI/MRGPRX2 signaling in vitro (green tea)",
        "pubmed_term": '("epigallocatechin gallate"[tiab] OR "EGCG"[tiab])',
        "ctgov_term": "EGCG OR epigallocatechin",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND ("EGCG"[tiab] OR "epigallocatechin"[tiab])',
        "curated_evidence_note": "High MW (458 Da) & polar TPSA (197 A^2) restrict BOTH oral absorption and skin permeation; catechol PAINS alert; ZERO human urticaria RCTs.",
    },
    {
        "id": "osthole",
        "name": "Osthole (Cnidium monnieri)",
        "category": "Herbal Bioactive",
        "route": "Topical / Preclinical Lead",
        "primary_mechanism": "Published allosteric/competitive MRGPRX2 antagonist in human LAD2/primary mast cells (Callahan et al. 2020)",
        "pubmed_term": '"osthole"[tiab]',
        "ctgov_term": "osthole",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "osthole"[tiab]',
        "curated_evidence_note": "Direct peer-reviewed human MRGPRX2 antagonism (~10-20 uM) & excellent topical physicochemical profile (MW 244, LogP 3.6, TPSA 39 A^2), but NO human clinical trials or safety clearance yet.",
    },
    {
        "id": "paeoniflorin",
        "name": "Paeoniflorin (Paeonia lactiflora)",
        "category": "Herbal Bioactive",
        "route": "Oral (Herbal Extract)",
        "primary_mechanism": "Monoterpene glycoside inhibiting MRGPRX2/pseudoallergy in vitro & murine models",
        "pubmed_term": '"paeoniflorin"[tiab]',
        "ctgov_term": "paeoniflorin",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "paeoniflorin"[tiab]',
        "curated_evidence_note": "Preclinical MRGPRX2 signal (and total glucosides of paeony small open CSU studies in China), but extremely poor oral bioavailability (~3-4%) and polar MW 480 / TPSA 164 A^2 block dermal entry.",
    },
    {
        "id": "paeonol",
        "name": "Paeonol (Paeonia suffruticosa)",
        "category": "Herbal Bioactive",
        "route": "Topical / Oral",
        "primary_mechanism": "Small phenolic acetophenone inhibiting mast-cell/MRGPRX2 degranulation in preclinical studies",
        "pubmed_term": '"paeonol"[tiab]',
        "ctgov_term": "paeonol",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "paeonol"[tiab]',
        "curated_evidence_note": "Rapid oral metabolism/clearance limits systemic dosing, but tiny lipophilic scaffold (MW 166, LogP 1.9, TPSA 46 A^2) has high Potts-Guy skin permeability; ZERO western human urticaria RCTs.",
    },
    {
        "id": "shikonin",
        "name": "Shikonin (Lithospermum)",
        "category": "Herbal Bioactive",
        "route": "Preclinical Only (Toxicity Flag)",
        "primary_mechanism": "Naphthoquinone reported as MRGPRX2 inhibitor in vitro (Wang et al. 2020)",
        "pubmed_term": '"shikonin"[tiab]',
        "ctgov_term": "shikonin",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "shikonin"[tiab]',
        "curated_evidence_note": "Active against MRGPRX2 in vitro (~2-10 uM), BUT reactive quinone PAINS/cytotoxicity alert and zero human urticaria trials — classic red-flag preclinical hit.",
    },
    {
        "id": "rosmarinic_acid",
        "name": "Rosmarinic Acid (Perilla/Rosemary)",
        "category": "Dietary Phytochemical",
        "route": "Oral / Topical",
        "primary_mechanism": "Polyphenolic ester inhibiting mast-cell mediators & allergic inflammation (allergic rhinitis RCTs exist)",
        "pubmed_term": '"rosmarinic acid"[tiab]',
        "ctgov_term": "rosmarinic acid",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "rosmarinic acid"[tiab]',
        "curated_evidence_note": "Small human RCTs exist in seasonal allergic rhinoconjunctivitis, NOT in CSU/CholU; low oral unbound Cmax (~0.1-0.5 uM) and catechol PAINS alert.",
    },
    {
        "id": "curcumin",
        "name": "Curcumin (Turmeric)",
        "category": "Dietary Phytochemical",
        "route": "Oral (Negative PK Benchmark)",
        "primary_mechanism": "Broad in vitro SYK/mast-cell inhibition; classic PAINS/IMP & extreme oral bioavailability failure benchmark",
        "pubmed_term": '"curcumin"[tiab]',
        "ctgov_term": "curcumin",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "curcumin"[tiab]',
        "curated_evidence_note": "Textbook negative control: potent in Petri dishes (~5-20 uM) but near-zero free unconjugated plasma Cmax (<0.05 uM even at multi-gram doses) + PAINS alert; ZERO CSU/CholU RCTs.",
    },
    {
        "id": "resveratrol",
        "name": "Resveratrol",
        "category": "Dietary Phytochemical",
        "route": "Oral (Diet/Supplement)",
        "primary_mechanism": "Stilbene inhibiting mast-cell/MRGPRX2/SYK in vitro (grapes, peanuts)",
        "pubmed_term": '"resveratrol"[tiab]',
        "ctgov_term": "resveratrol",
        "landmark_query": '("urticaria"[tiab] OR "MRGPRX2"[tiab] OR "mast cell"[tiab]) AND "resveratrol"[tiab]',
        "curated_evidence_note": "Strong in vitro mast-cell inhibition (~10-50 uM), yet >98% first-pass glucuronidation/sulfation keeps unbound parent Cmax <0.1 uM; ZERO CSU/CholU RCTs.",
    },
    {
        "id": "baicalein",
        "name": "Baicalein (Scutellaria baicalensis)",
        "category": "Herbal Bioactive",
        "route": "Oral / Topical",
        "primary_mechanism": "Flavone reported to inhibit MRGPRX2/mast-cell degranulation in vitro",
        "pubmed_term": '"baicalein"[tiab]',
        "ctgov_term": "baicalein",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "baicalein"[tiab]',
        "curated_evidence_note": "Preclinical MRGPRX2/mast-cell activity; pyrogallol PAINS alert & heavy oral glucuronidation; ZERO human urticaria RCTs.",
    },
    {
        "id": "imperatorin",
        "name": "Imperatorin (Angelica dahurica)",
        "category": "Herbal Bioactive",
        "route": "Topical / Preclinical",
        "primary_mechanism": "Furanocoumarin reported to inhibit MRGPRX2 in vitro (phototoxicity caution!)",
        "pubmed_term": '"imperatorin"[tiab]',
        "ctgov_term": "imperatorin",
        "landmark_query": '("MRGPRX2"[tiab] OR "mast cell"[tiab] OR "urticaria"[tiab]) AND "imperatorin"[tiab]',
        "curated_evidence_note": "Published MRGPRX2 in vitro antagonist, BUT furanocoumarin phototoxicity risk precludes casual topical sun-exposed use; ZERO human urticaria trials.",
    },
    # --- Category 4: Existing OTC / Pharmacy Drugs & Clinical Benchmarks ---
    {
        "id": "bilastine",
        "name": "Bilastine (2nd-gen H1)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Selective peripheral HRH1 inverse agonist; minimal brain penetration & zero CHRM3 anticholinergic load",
        "pubmed_term": '"bilastine"[tiab]',
        "ctgov_term": "bilastine",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "bilastine"[tiab] AND ("randomized"[tiab] OR "trial"[tiab])',
        "curated_evidence_note": "Guideline first-line H1 antihistamine (1x-4x updosing); strong CSU RCTs and sweat-sparing CHRM3 profile.",
    },
    {
        "id": "cetirizine",
        "name": "Cetirizine (2nd-gen H1)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Selective HRH1 inverse agonist with validated CholU RCT data (Zuberbier et al. 1995)",
        "pubmed_term": '"cetirizine"[tiab]',
        "ctgov_term": "cetirizine",
        "landmark_query": '"cholinergic urticaria"[tiab] AND "cetirizine"[tiab]',
        "curated_evidence_note": "Direct double-blind RCT evidence in CholU (Zuberbier et al. 1995) and CSU; minimal CHRM3 affinity.",
    },
    {
        "id": "fexofenadine",
        "name": "Fexofenadine (2nd-gen H1)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Ultra-selective non-sedating HRH1 inverse agonist; P-gp excluded; zero CHRM3 sweat suppression",
        "pubmed_term": '"fexofenadine"[tiab]',
        "ctgov_term": "fexofenadine",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "fexofenadine"[tiab] AND ("randomized"[tiab] OR "trial"[tiab])',
        "curated_evidence_note": "Guideline first-line 2nd-gen H1 in CSU/CIndU; non-sedating and sweat-sparing.",
    },
    {
        "id": "rupatadine",
        "name": "Rupatadine (Dual H1 + PAF)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Dual HRH1 + platelet-activating factor (PAF) receptor antagonist",
        "pubmed_term": '"rupatadine"[tiab]',
        "ctgov_term": "rupatadine",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "rupatadine"[tiab]',
        "curated_evidence_note": "Strong CSU RCTs + specific prospective clinical data in inducible urticarias including CholU/cold urticaria.",
    },
    {
        "id": "ketotifen",
        "name": "Ketotifen (H1 + Mast-Cell Stabilizer)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Potent HRH1 antagonist + mast-cell stabilization; check sedation & CHRM3 anticholinergic liability!",
        "pubmed_term": '"ketotifen"[tiab]',
        "ctgov_term": "ketotifen",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "ketotifen"[tiab]',
        "curated_evidence_note": "Historical CholU & CSU clinical trials exist (often used in refractory cases), but carries sedation and moderate muscarinic/anticholinergic weight-gain profile.",
    },
    {
        "id": "cromolyn",
        "name": "Sodium Cromoglicate (Cromolyn)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral / Topical",
        "primary_mechanism": "Classic mast-cell stabilizer (GPR35/chloride channel); <1% oral absorption & poor intact skin permeation",
        "pubmed_term": '("cromolyn"[tiab] OR "cromoglicate"[tiab] OR "cromoglycate"[tiab])',
        "ctgov_term": "cromolyn OR cromoglicate",
        "landmark_query": '("urticaria"[tiab] OR "cholinergic urticaria"[tiab]) AND ("cromolyn"[tiab] OR "cromoglicate"[tiab] OR "cromoglycate"[tiab])',
        "curated_evidence_note": "Classic PK lesson: despite mast-cell stabilization, <1% oral bioavailability and polar diacid structure (MW 468, TPSA 159 A^2) resulted in poor/inconsistent efficacy in chronic urticaria trials.",
    },
    {
        "id": "famotidine",
        "name": "Famotidine (H2 Antagonist)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Selective dermal vascular HRH2 antagonist (adjunct to H1; 15% of cutaneous histamine receptors are H2)",
        "pubmed_term": '"famotidine"[tiab]',
        "ctgov_term": "famotidine",
        "landmark_query": '("urticaria"[tiab] OR "cholinergic urticaria"[tiab]) AND "famotidine"[tiab]',
        "curated_evidence_note": "Modest vascular/erythema add-on benefit in older CSU/H2 studies (including ranitidine/cimetidine class trials), though downgraded in recent EAACI guidelines due to limited incremental efficacy over 4x H1.",
    },
    {
        "id": "montelukast",
        "name": "Montelukast (CysLT1 Antagonist)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral",
        "primary_mechanism": "Selective CYSLTR1 leukotriene receptor antagonist (blocks LTC4/LTD4 mast-cell lipid mediators)",
        "pubmed_term": '"montelukast"[tiab]',
        "ctgov_term": "montelukast",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "montelukast"[tiab] AND ("randomized"[tiab] OR "meta-analysis"[tiab])',
        "curated_evidence_note": "Multiple CSU add-on RCTs (especially helpful in NSAID-exacerbated CSU), limited CholU data; FDA boxed neuropsychiatric warning requires specialist risk-benefit weighing.",
    },
    {
        "id": "menthol_topical",
        "name": "Topical Menthol (1-2% OTC)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Topical",
        "primary_mechanism": "Direct TRPM8 cooling-channel agonist activating spinal B5-I itch-inhibitory interneurons",
        "pubmed_term": '"menthol"[tiab]',
        "ctgov_term": "menthol",
        "landmark_query": '("urticaria"[tiab] OR "pruritus"[tiab]) AND "menthol"[tiab] AND ("TRPM8"[tiab] OR "trial"[tiab] OR "histamine"[tiab])',
        "curated_evidence_note": "Human experimental histamine/pruritus trials confirm rapid antipruritic TRPM8 gating; tiny lipophilic terpene (MW 156) easily crosses stratum corneum; zero CholU-specific RCT yet.",
    },
    {
        "id": "pramoxine_topical",
        "name": "Topical Pramoxine (1% OTC)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Topical",
        "primary_mechanism": "Cutaneous sensory Nav-channel local anesthetic blocking C-fiber pruriceptor firing without CHRM3/sedation",
        "pubmed_term": '("pramoxine"[tiab] OR "pramocaine"[tiab])',
        "ctgov_term": "pramoxine",
        "landmark_query": '("pruritus"[tiab] OR "urticaria"[tiab]) AND ("pramoxine"[tiab] OR "pramocaine"[tiab])',
        "curated_evidence_note": "Human RCTs confirm rapid symptomatic itch reduction in pruritic dermatoses (uremic/histamine-induced itch) with non-anticholinergic safety; symptomatic relief only (does not prevent wheals).",
    },
    {
        "id": "doxepin_topical",
        "name": "Doxepin (Topical / Oral H1+H2)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Topical / Oral (CHRM3 Flag)",
        "primary_mechanism": "Ultra-potent HRH1 (Ki ~0.2 nM) + HRH2 antagonist, BUT nanomolar CHRM3 anticholinergic & sedative liability",
        "pubmed_term": '"doxepin"[tiab]',
        "ctgov_term": "doxepin",
        "landmark_query": '("urticaria"[tiab] OR "pruritus"[tiab]) AND "doxepin"[tiab] AND ("randomized"[tiab] OR "trial"[tiab])',
        "curated_evidence_note": "Proven antipruritic/CSU efficacy, BUT severe systemic sedation, contact sensitization, and potent CHRM3 blockade (sweat suppression) create a major paradox for hypohidrotic CholU.",
    },
    {
        "id": "capsaicin_topical",
        "name": "Capsaicin (Topical TRPV1 vs Oral Trigger)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Topical (Dual-Edge Benchmark)",
        "primary_mechanism": "TRPV1 agonist: ORAL ingestion triggers CholU flares via heat/TRPV1; repeated TOPICAL dosing desensitizes C-fibers",
        "pubmed_term": '"capsaicin"[tiab]',
        "ctgov_term": "capsaicin",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "urticaria"[tiab] OR "pruritus"[tiab]) AND "capsaicin"[tiab]',
        "curated_evidence_note": "Bidirectional benchmark: spicy food (oral capsaicin) is a classic CholU trigger, whereas controlled topical capsaicin desensitizes TRPV1+ pruriceptors in chronic pruritus (burning side effect limits adherence).",
    },
    {
        "id": "diphenhydramine",
        "name": "Diphenhydramine (1st-gen H1 Control)",
        "category": "Existing Drug (OTC/Rx)",
        "route": "Oral (Aggravator/Sedation Control)",
        "primary_mechanism": "1st-gen HRH1 antagonist with strong CNS sedation and potent CHRM3 antimuscarinic sweat suppression",
        "pubmed_term": '"diphenhydramine"[tiab]',
        "ctgov_term": "diphenhydramine",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic urticaria"[tiab]) AND "diphenhydramine"[tiab]',
        "curated_evidence_note": "Negative/aggravator benchmark: guidelines discourage 1st-gen sedating H1s due to CNS impairment AND potent CHRM3 blockade that suppresses eccrine sweating.",
    },
    # --- Specialist Clinical Anchors (Reference Scale Only) ---
    {
        "id": "omalizumab",
        "name": "Omalizumab (Specialist Anti-IgE Anchor)",
        "category": "Specialist Reference Anchor",
        "route": "Subcutaneous Biologic (Rx)",
        "primary_mechanism": "Anti-IgE mAb downregulating FcεRI density on mast cells/basophils",
        "pubmed_term": '"omalizumab"[tiab]',
        "ctgov_term": "omalizumab",
        "landmark_query": '"cholinergic urticaria"[tiab] AND "omalizumab"[tiab]',
        "curated_evidence_note": "Gold-standard specialist 2nd-line therapy for antihistamine-refractory CSU (Phase III) with strong clinical cohort & trial support in refractory CholU.",
    },
    {
        "id": "dupilumab",
        "name": "Dupilumab (Specialist Anti-IL-4Ra Anchor)",
        "category": "Specialist Reference Anchor",
        "route": "Subcutaneous Biologic (Rx)",
        "primary_mechanism": "Anti-IL-4Ra mAb blocking IL-4/IL-13 type-2 inflammation & sensory itch sensitization",
        "pubmed_term": '"dupilumab"[tiab]',
        "ctgov_term": "dupilumab",
        "landmark_query": '("cholinergic urticaria"[tiab] OR "chronic spontaneous urticaria"[tiab]) AND "dupilumab"[tiab]',
        "curated_evidence_note": "Positive Phase III CSU trials (LIBERTY-CSU CUPID) + active clinical evaluation in cholinergic urticaria (CUPID-CholU / case series).",
    },
    {
        "id": "remibrutinib",
        "name": "Remibrutinib (Specialist Oral BTKi Anchor)",
        "category": "Specialist Reference Anchor",
        "route": "Oral Small Molecule (Rx)",
        "primary_mechanism": "Selective covalent BTK inhibitor blocking FcεRI-mediated mast-cell/basophil degranulation",
        "pubmed_term": '"remibrutinib"[tiab]',
        "ctgov_term": "remibrutinib",
        "landmark_query": '("urticaria"[tiab] OR "cholinergic urticaria"[tiab]) AND "remibrutinib"[tiab]',
        "curated_evidence_note": "Positive Phase III CSU trials (REMIX-1 / REMIX-2) and active Phase III evaluation in CIndU including CholU.",
    },
]


def http_get_json(url: str, retries: int = 3, sleep_s: float = 0.4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(sleep_s * (2 ** attempt))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def pubmed_count_and_pmids(term: str, retmax: int = 5) -> tuple[int, list[str]]:
    qs = urllib.parse.urlencode({
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": str(retmax),
        "sort": "relevance",
    })
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{qs}"
    data = http_get_json(url)
    res = data.get("esearchresult", {})
    return int(res.get("count", 0)), list(res.get("idlist", []))


def pubmed_summaries(pmids: list[str]) -> dict[str, dict[str, str]]:
    if not pmids:
        return {}
    out: dict[str, dict[str, str]] = {}
    # Batch 50 PMIDs per call
    for i in range(0, len(pmids), 50):
        chunk = pmids[i:i + 50]
        qs = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(chunk), "retmode": "json"})
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{qs}"
        data = http_get_json(url).get("result", {})
        for pid in chunk:
            rec = data.get(pid, {})
            if isinstance(rec, dict):
                out[pid] = {
                    "pmid": pid,
                    "title": rec.get("title", "").strip(),
                    "journal": rec.get("fulljournalname") or rec.get("source", ""),
                    "pubdate": rec.get("pubdate", ""),
                    "first_author": (rec.get("authors", [{}])[0].get("name", "") if rec.get("authors") else ""),
                }
        time.sleep(0.35)
    return out


def _default_ctgov_regex(ctgov_term: str) -> str:
    parts = [p.strip() for p in re.split(r"\s+OR\s+", ctgov_term, flags=re.I) if p.strip()]
    escaped = [r"\b" + re.escape(p) for p in parts]
    return "|".join(escaped)


def ctgov_query(cond: str, intr: str, match_regex: str | None = None, page_size: int = 100) -> tuple[int, int, list[dict[str, Any]]]:
    """Query ClinicalTrials.gov v2 and programmatically adjudicate INTERVENTIONAL trials
    whose briefTitle or primary arm intervention names actually test the target intervention
    (preventing biologic trials or rescue-medication mentions from being miscredited)."""
    qs = urllib.parse.urlencode({
        "query.cond": cond,
        "query.intr": intr,
        "pageSize": str(page_size),
        "countTotal": "true",
    })
    url = f"https://clinicaltrials.gov/api/v2/studies?{qs}"
    data = http_get_json(url)
    raw_total = int(data.get("totalCount", len(data.get("studies", []))))
    pat = re.compile(match_regex or _default_ctgov_regex(intr), re.I)

    adjudicated: list[dict[str, Any]] = []
    for st in data.get("studies", []):
        ps = st.get("protocolSection", {})
        idm = ps.get("identificationModule", {})
        sm = ps.get("statusModule", {})
        dm = ps.get("designModule", {})
        aim = ps.get("armsInterventionsModule", {})

        # Require interventional study (exclude pure observational/diagnostic biomarker studies)
        if dm.get("studyType") != "INTERVENTIONAL":
            continue

        title = idm.get("briefTitle", "") or ""
        iv_list = aim.get("interventions", []) or []
        iv_names = [iv.get("name", "") or "" for iv in iv_list]
        arm_labels = [a.get("label", "") or "" for a in (aim.get("armGroups", []) or [])]

        # Check title or non-rescue intervention names
        non_rescue_ivs = [
            nm for nm in iv_names
            if not re.search(r"rescue|escape|background|standard\s+of\s+care", nm, re.I)
        ]
        matched_in_title = bool(pat.search(title))
        matched_in_iv = any(pat.search(nm) for nm in non_rescue_ivs)
        # Reject trials where another biologic (omalizumab/dupilumab/remibrutinib) is the sole title drug
        # and our accessible drug is only an incidental background/rescue arm
        is_biologic_title = bool(re.search(r"\b(omalizumab|xolair|dupilumab|remibrutinib|ligelizumab|barzolvolimab|benralizumab)\b", title, re.I))
        if is_biologic_title and not matched_in_title:
            continue
        if not (matched_in_title or matched_in_iv):
            continue

        adjudicated.append({
            "nct_id": idm.get("nctId", ""),
            "title": title,
            "status": sm.get("overallStatus", ""),
            "phases": dm.get("phases", []),
            "enrollment": dm.get("enrollmentInfo", {}).get("count"),
            "interventions": iv_names[:6],
        })
    return len(adjudicated), raw_total, adjudicated[:5]


def assign_evidence_tier(
    n_rct: int, n_total: int, n_trials: int, n_mech: int, is_cholu: bool = False
) -> tuple[int, str]:
    if n_rct >= 5 or (n_rct >= 2 and n_trials >= 3):
        return 1, "Tier 1: Multi-RCT / Meta-Analysis"
    if n_rct >= 1 or n_trials >= 1:
        return 2, "Tier 2: Limited Human RCT / Registered Trial"
    if n_total >= 3:
        return 3, "Tier 3: Observational / Case Series Only"
    if n_mech >= 10:
        return 4, "Tier 4: Preclinical / Mast-Cell In Vitro Only"
    return 5, "Tier 5: Minimal / Theoretical Only"


def main() -> None:
    print(f"[01] Auditing {len(INTERVENTIONS)} interventions across live PubMed + ClinicalTrials.gov v2 (adjudicated)...", flush=True)
    rows: list[dict[str, Any]] = []
    all_landmark_pmids: list[str] = list(MANDATORY_MANUSCRIPT_PMIDS)

    for idx, item in enumerate(INTERVENTIONS, 1):
        term = item["pubmed_term"]
        q_cholu = f'("cholinergic urticaria"[tiab] OR "cholinergic urticaria"[mh]) AND {term}'
        q_cholu_rct = f'{q_cholu} AND ("randomized controlled trial"[pt] OR "controlled clinical trial"[pt] OR "clinical trial"[pt] OR randomized[tiab])'
        q_csu = f'("chronic urticaria"[tiab] OR "chronic spontaneous urticaria"[tiab] OR "chronic idiopathic urticaria"[tiab]) AND {term}'
        q_csu_rct = f'{q_csu} AND ("randomized controlled trial"[pt] OR "controlled clinical trial"[pt] OR "meta-analysis"[pt] OR "systematic review"[pt])'
        q_mech = f'("mast cells"[mh] OR "mast cell"[tiab] OR "MRGPRX2"[tiab]) AND {term}'

        n_cholu, pmids_cholu = pubmed_count_and_pmids(q_cholu, retmax=3)
        time.sleep(0.35)
        n_cholu_rct, pmids_cholu_rct = pubmed_count_and_pmids(q_cholu_rct, retmax=3)
        time.sleep(0.35)
        n_csu, pmids_csu = pubmed_count_and_pmids(q_csu, retmax=3)
        time.sleep(0.35)
        n_csu_rct, pmids_csu_rct = pubmed_count_and_pmids(q_csu_rct, retmax=3)
        time.sleep(0.35)
        n_mech, _ = pubmed_count_and_pmids(q_mech, retmax=2)
        time.sleep(0.35)
        _, pmids_land = pubmed_count_and_pmids(item["landmark_query"], retmax=3)
        time.sleep(0.35)

        m_rx = item.get("ctgov_match_regex")
        ct_cholu_n, ct_cholu_raw, ct_cholu_list = ctgov_query("cholinergic urticaria", item["ctgov_term"], match_regex=m_rx)
        ct_csu_n, ct_csu_raw, ct_csu_list = ctgov_query("chronic urticaria", item["ctgov_term"], match_regex=m_rx)

        t_csu_num, t_csu_lbl = assign_evidence_tier(n_csu_rct, n_csu, ct_csu_n, n_mech, is_cholu=False)
        t_cholu_num, t_cholu_lbl = assign_evidence_tier(n_cholu_rct, n_cholu, ct_cholu_n, n_mech, is_cholu=True)

        # Keep top unique verified PMIDs
        top_pmids = list(dict.fromkeys(pmids_cholu_rct + pmids_csu_rct + pmids_land + pmids_cholu + pmids_csu))[:4]
        all_landmark_pmids.extend(top_pmids)

        rec = {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "route": item["route"],
            "primary_mechanism": item["primary_mechanism"],
            "pubmed_cholu_total": n_cholu,
            "pubmed_cholu_rct": n_cholu_rct,
            "pubmed_csu_total": n_csu,
            "pubmed_csu_rct_ma": n_csu_rct,
            "pubmed_mastcell_mrgprx2": n_mech,
            "ctgov_cholu_trials": ct_cholu_n,
            "ctgov_cholu_raw_hits": ct_cholu_raw,
            "ctgov_csu_trials": ct_csu_n,
            "ctgov_csu_raw_hits": ct_csu_raw,
            "ctgov_cholu_ncts": [t["nct_id"] for t in ct_cholu_list],
            "ctgov_csu_ncts": [t["nct_id"] for t in ct_csu_list],
            "ctgov_samples": (ct_cholu_list[:2] + ct_csu_list[:2]),
            "tier_csu_num": t_csu_num,
            "tier_csu_label": t_csu_lbl,
            "tier_cholu_num": t_cholu_num,
            "tier_cholu_label": t_cholu_lbl,
            "top_pmids": top_pmids,
            "curated_evidence_note": item["curated_evidence_note"],
        }
        rows.append(rec)
        print(
            f"  [{idx:02d}/{len(INTERVENTIONS)}] {item['name']:44s} | "
            f"CholU={n_cholu:3d} (RCT={n_cholu_rct:2d}, CT={ct_cholu_n:2d}/{ct_cholu_raw:2d}) | "
            f"CSU={n_csu:4d} (RCT/MA={n_csu_rct:3d}, CT={ct_csu_n:3d}/{ct_csu_raw:3d}) | Mech={n_mech:4d} | "
            f"T_CSU={t_csu_num} T_CholU={t_cholu_num}",
            flush=True,
        )

    # Fetch verified bibliographic metadata for all collected PMIDs
    uniq_pmids = list(dict.fromkeys(all_landmark_pmids))
    print(f"[01] Fetching PubMed esummary metadata for {len(uniq_pmids)} unique verified PMIDs...", flush=True)
    pmid_meta = pubmed_summaries(uniq_pmids)
    for rec in rows:
        rec["verified_citations"] = [pmid_meta[p] for p in rec["top_pmids"] if p in pmid_meta]

    # Save full JSON + clean CSV
    out_json = {
        "schema": "10-urticaria-accessible-interventions-audit-m01-v2",
        "sources": {
            "pubmed": "NCBI E-utilities esearch + esummary (live)",
            "clinicaltrials": "ClinicalTrials.gov REST API v2 (live, programmatically adjudicated INTERVENTIONAL trials)",
        },
        "n_interventions": len(rows),
        "n_verified_pmids": len(pmid_meta),
        "interventions": rows,
    }
    (PROC_DIR / "evidence_synthesis.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    (RAW_DIR / "pubmed_verified_citations.json").write_text(json.dumps(pmid_meta, indent=2), encoding="utf-8")

    csv_fields = [
        "id", "name", "category", "route",
        "pubmed_cholu_total", "pubmed_cholu_rct", "ctgov_cholu_trials", "ctgov_cholu_raw_hits", "tier_cholu_num",
        "pubmed_csu_total", "pubmed_csu_rct_ma", "ctgov_csu_trials", "ctgov_csu_raw_hits", "tier_csu_num",
        "pubmed_mastcell_mrgprx2", "top_pmids",
    ]
    with open(PROC_DIR / "evidence_synthesis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            row_out = {k: (";".join(r[k]) if isinstance(r[k], list) else r[k]) for k in csv_fields}
            w.writerow(row_out)

    # Print headline summary stats
    non_anchor = [r for r in rows if r["category"] != "Specialist Reference Anchor"]
    phyto = [r for r in rows if r["category"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    print("\n=== MODULE 01 SUMMARY ===")
    print(f"Total interventions audited: {len(rows)} ({len(non_anchor)} accessible + {len(rows)-len(non_anchor)} specialist anchors)")
    print(f"Phytochemicals/Herbals ({len(phyto)}): median MastCell/MRGPRX2 papers={sorted(r['pubmed_mastcell_mrgprx2'] for r in phyto)[len(phyto)//2]}, CholU RCTs={sum(r['pubmed_cholu_rct'] for r in phyto)}, CSU RCTs/MAs={sum(r['pubmed_csu_rct_ma'] for r in phyto)}")
    print(f"Saved: {PROC_DIR / 'evidence_synthesis.json'} & {PROC_DIR / 'evidence_synthesis.csv'}")


if __name__ == "__main__":
    main()
