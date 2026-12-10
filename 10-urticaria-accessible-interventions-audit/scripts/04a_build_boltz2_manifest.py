#!/usr/bin/env python3
"""
Module 04a — Build Calibrated 4-Target Boltz-2 Structural Triangulation Manifest
(`10-urticaria-accessible-interventions-audit`).

Constructs an 84-complex screening manifest across 4 verified human receptors:
  1. MRGPRX2 (Q96LB1, 330 aa): 14 dietary phytochemicals/herbals + baicalin (MRGPRX2 activator ctrl)
     + 6 clinical MRGPRX2 aggravator drugs + EP262 clinical antagonist anchor + OTC/Rx comparators.
  2. CHRM3_dICL3 (P20309, aa 66-257 + GSGS + 485-548 = 260 aa): 10 ChEMBL-calibrated M3 antagonists
     + 1st-gen vs 2nd-gen H1 head-to-head sweat-sparing audit + top herbals/topicals.
  3. HRH1_dICL3 (P35367, 291 aa): 11 ChEMBL-calibrated H1 blockers (2nd independent calibration curve!)
     + natural-product H1 myth check (quercetin, luteolin, EGCG, paeonol) + negative control.
  4. TRPM8_TM (Q7Z2W7, aa 680-1020 monomeric exploratory truncation = 341 aa; native channel is a
     Ca2+/PIP2-bound domain-swapped homotetramer): cooling benchmarks (icilin, WS-12/acoltremon,
     L-menthol, eucalyptol) + topical comparators (capsaicin, pramoxine) + top herbals + negative control.

Every SMILES is fetched live from ChEMBL (except clinical anchor EP262, verified isomeric SMILES),
stripped to largest parent fragment, and canonicalized with RDKit stereochemistry intact.
"""
from __future__ import annotations

import json
import socket
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rdkit import Chem

# Force IPv4 in IPv4-only containers
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # type: ignore[no-untyped-def]
    return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)
USER_AGENT = "estevecastells-science-open-research/1.0"

RECEPTORS: dict[str, dict[str, Any]] = {
    "MRGPRX2": {
        "uniprot": "Q96LB1",
        "chembl_target": "CHEMBL5849",
        "sequence": "MDPTTPAWGTESTTVNGNDQALLLLCGKETLIPVFLILFIALVGLVGNGFVLWLLGFRMRRNAFSVYVLSLAGADFLFLCFQIINCLVYLSNFFCSISINFPSFFTTVMTCAYLAGLSMLSTVSTERCLSVLWPIWYRCRRPRHLSAVVCVLLWALSLLLSILEGKFCGFLFSDGDSGWCQTFDFITAAWLIFLFMVLCGSSLALLVRILCGSRGLPLTRLYLTILLTVLVFLLCGLPFGIQWFLILWIWKDSDVLFCHIHPVSVVLSSLNSSANPIIYFFVGSFRKQWRLQQPILKLALQRALQDIAEVDHSEGCFRQGTPEMSRSSLV",
        "length": 330,
        "subpocket1_construct_idx": [164, 184],
        "subpocket1_human_labels": ["Glu164", "Asp184"],
        "subpocket2_construct_idx": [170, 243, 244, 247, 248, 279],
        "subpocket2_human_labels": ["Phe170", "Trp243", "Phe244", "Leu247", "Trp248", "Tyr279"],
    },
    "CHRM3_dICL3": {
        "uniprot": "P20309",
        "chembl_target": "CHEMBL245",
        "sequence": "WQVVFIAFLTGILALVTIIGNILVIVSFKVNKQLKTVNNYFLLSLACADLIIGVISMNLFTTYIIMNRWALGNLACDLWLAIDYVASNASVMNLLVISFDRYFSITRPLTYRAKRTTKRAGVMIGLAWVISFVLWAPAILFWQYFVGKRTVPPGECFIQFLSEPTITFGTAIAAFYMPVTIMTILYWRIYKEGSGSKEKKAAQTLSAILLAFIITWTPYNIMVLVNTFCDSCIPKTFWNLGYWLCYINSTVNPVCYALCN",
        "length": 260,
        "orthosteric_construct_idx": [83, 84, 216, 219, 220],
        "orthosteric_human_labels": ["Asp148", "Tyr149", "Trp504", "Tyr507", "Asn508"],
        "vestibule_construct_idx": [60, 63, 152, 157, 161, 226, 230, 235, 238, 242],
        "vestibule_human_labels": ["F125", "Y128", "P217", "F222", "L226", "N514", "D518", "K523", "W526", "Y530"],
        "linker_construct_idx": [193, 194, 195, 196],
    },
    "HRH1_dICL3": {
        "uniprot": "P35367",
        "chembl_target": "CHEMBL231",
        "sequence": "KTTMASPQLMPLVVVLSTICLVTVGLNLLVLYAVRSERKLHTVGNLYIVSLSVADLIVGAVVMPMNILYLLMSKWSLGRPLCLFWLSMDYVASTASIFSVFILCIDRYRSVQQPLRYLKYRTKTRASATILGAWFLSFLWVIPILGWNHFMQQTSVRREDKCETDFYDVTWFKVMTAIINFYLPTLLMLWFYAKIYKAVRQHCQGSGSLHMNRERKAAKQLGFIMAAFILCWIPYFIFFMVIAFCKNCCNEHLHMFTIWLGYINSTLNPLIYPLCNENFKKTFKRILHIRS",
        "length": 291,
        "orthosteric_construct_idx": [89, 94, 180, 232, 235, 236, 239],
        "orthosteric_human_labels": ["Asp107", "Thr112", "Asn198", "Trp428", "Tyr431", "Phe432", "Phe435"],
        "linker_construct_idx": [205, 206, 207, 208],
    },
    "TRPM8_TM": {
        "uniprot": "Q7Z2W7",
        "chembl_target": "CHEMBL1075319",
        "sequence": "KQWYGEISRDTKNWKIILCLFIIPLVGCGFVSFRKKPVDKHKKLLWYYVAFFTSPFVVFSWNVVFYIAFLLLFAYVLLMDFHSVPHPPELVLYSLVFVLFCDEVRQWYVNGVNYFTDLWNVMDTLGLFYFIAGIVFRLHSSNKSSLYSGRVIFCLDYIIFTLRLIHIFTVSRNLGPKIIMLQRMLIDVFFFLFLFAVWMVAFGVARQGILRQNEQRWRWIFRSVIYEPYLAMFGQVPSDVDGTTYDFAHCTFTGNESKPLCVELDEHNLPRFPEWITIPLVCIYMLSTNILLVNLLVAMFGYTVGTVQENNDQVWKFQRYFLVQEYCSRLNIPFPFIVFAY",
        "length": 341,
        "vsld_pocket_construct_idx": [66, 120, 123, 126, 163, 166, 326],
        "vsld_pocket_human_labels": ["Tyr745", "Asn799", "Asp802", "Gly805", "Arg842", "His845", "Tyr1005"],
    },
}

LIGAND_REGISTRY: dict[str, dict[str, Any]] = {
    # 14 Dietary Phytochemicals & Herbal Bioactives
    "quercetin": {"name": "Quercetin", "chembl_id": "CHEMBL50", "role": "Dietary Phytochemical"},
    "luteolin": {"name": "Luteolin", "chembl_id": "CHEMBL151", "role": "Dietary Phytochemical"},
    "apigenin": {"name": "Apigenin", "chembl_id": "CHEMBL28", "role": "Dietary Phytochemical"},
    "kaempferol": {"name": "Kaempferol", "chembl_id": "CHEMBL150", "role": "Dietary Phytochemical"},
    "egcg": {"name": "EGCG", "chembl_id": "CHEMBL297453", "role": "Dietary Phytochemical"},
    "osthole": {"name": "Osthole", "chembl_id": "CHEMBL52229", "role": "Herbal Bioactive"},
    "paeoniflorin": {"name": "Paeoniflorin", "chembl_id": "CHEMBL4303209", "role": "Herbal Bioactive"},
    "paeonol": {"name": "Paeonol", "chembl_id": "CHEMBL1079227", "role": "Herbal Bioactive"},
    "shikonin": {"name": "Shikonin", "chembl_id": "CHEMBL9470", "role": "Herbal Bioactive"},
    "rosmarinic_acid": {"name": "Rosmarinic Acid", "chembl_id": "CHEMBL324842", "role": "Dietary Phytochemical"},
    "curcumin": {"name": "Curcumin", "chembl_id": "CHEMBL140", "role": "Dietary Phytochemical"},
    "resveratrol": {"name": "Resveratrol", "chembl_id": "CHEMBL165", "role": "Dietary Phytochemical"},
    "baicalein": {"name": "Baicalein", "chembl_id": "CHEMBL8260", "role": "Herbal Bioactive"},
    "imperatorin": {"name": "Imperatorin", "chembl_id": "CHEMBL453805", "role": "Herbal Bioactive"},
    # Natural-Product MRGPRX2 Activator Control!
    "baicalin": {"name": "Baicalin (MRGPRX2 Activator)", "chembl_id": "CHEMBL485818", "role": "Herbal MRGPRX2 Activator"},
    # Everyday Clinical Drug MRGPRX2 Activators (Silent Aggravators)
    "ciprofloxacin": {"name": "Ciprofloxacin", "chembl_id": "CHEMBL8", "role": "MRGPRX2 Activator Drug"},
    "levofloxacin": {"name": "Levofloxacin", "chembl_id": "CHEMBL33", "role": "MRGPRX2 Activator Drug"},
    "moxifloxacin": {"name": "Moxifloxacin", "chembl_id": "CHEMBL32", "role": "MRGPRX2 Activator Drug"},
    "morphine": {"name": "Morphine", "chembl_id": "CHEMBL70", "role": "MRGPRX2 Activator Drug"},
    "codeine": {"name": "Codeine", "chembl_id": "CHEMBL485", "role": "MRGPRX2 Activator Drug"},
    "rocuronium": {"name": "Rocuronium", "chembl_id": "CHEMBL1201244", "role": "MRGPRX2 Activator Drug"},
    # Clinical MRGPRX2 Antagonist Benchmark
    "ep262": {
        "name": "EP262 (Clinical MRGPRX2 Anchor)",
        "chembl_id": None,
        "smiles_override": "O=C(N[C@@H]1CCC[C@H](Nc2cc(C(F)(F)F)nc3ccc(Cl)cc23)C1)c1cn(CC(F)(F)F)nc1Cl",
        "role": "Clinical MRGPRX2 Anchor",
    },
    # 2nd-Gen Sweat-Sparing H1s
    "bilastine": {"name": "Bilastine", "chembl_id": "CHEMBL1742423", "role": "2nd-Gen H1"},
    "cetirizine": {"name": "Cetirizine", "chembl_id": "CHEMBL1000", "role": "2nd-Gen H1"},
    "fexofenadine": {"name": "Fexofenadine", "chembl_id": "CHEMBL914", "role": "2nd-Gen H1"},
    "loratadine": {"name": "Loratadine", "chembl_id": "CHEMBL998", "role": "2nd-Gen H1"},
    "rupatadine": {"name": "Rupatadine", "chembl_id": "CHEMBL91397", "role": "2nd-Gen H1"},
    # 1st-Gen Sedating H1s / TCAs
    "diphenhydramine": {"name": "Diphenhydramine", "chembl_id": "CHEMBL657", "role": "1st-Gen H1 (CHRM3+)"},
    "hydroxyzine": {"name": "Hydroxyzine", "chembl_id": "CHEMBL896", "role": "1st-Gen H1 (CHRM3+)"},
    "chlorpheniramine": {"name": "Chlorpheniramine", "chembl_id": "CHEMBL505", "role": "1st-Gen H1 (CHRM3+)"},
    "promethazine": {"name": "Promethazine", "chembl_id": "CHEMBL643", "role": "1st-Gen H1 (CHRM3+)"},
    "doxepin": {"name": "Doxepin", "chembl_id": "CHEMBL1628227", "role": "TCA H1 (CHRM3+)"},
    "cyproheptadine": {"name": "Cyproheptadine", "chembl_id": "CHEMBL516", "role": "1st-Gen H1 (CHRM3+)"},
    "ketotifen": {"name": "Ketotifen", "chembl_id": "CHEMBL534", "role": "H1 + MC (Sedating)"},
    # CHRM3 Calibration Anchors & Other OTC/Rx Controls
    "oxybutynin": {"name": "Oxybutynin", "chembl_id": "CHEMBL1231", "role": "M3 Antagonist Anchor"},
    "scopolamine": {"name": "Scopolamine", "chembl_id": "CHEMBL569713", "role": "M3 Antagonist Anchor"},
    "solifenacin": {"name": "Solifenacin", "chembl_id": "CHEMBL1734", "role": "M3 Antagonist Anchor"},
    "amitriptyline": {"name": "Amitriptyline", "chembl_id": "CHEMBL629", "role": "TCA M3 Anchor"},
    "montelukast": {"name": "Montelukast", "chembl_id": "CHEMBL787", "role": "LTRA Adjunct"},
    "cromolyn": {"name": "Cromolyn", "chembl_id": "CHEMBL428880", "role": "MC Stabilizer (Low PK)"},
    # Topical Cooling / Antipruritic Controls
    "menthol": {"name": "L-Menthol", "chembl_id": "CHEMBL470670", "role": "Topical TRPM8 Agonist"},
    "icilin": {"name": "Icilin", "chembl_id": "CHEMBL258405", "role": "TRPM8 Super-Agonist Anchor"},
    "ws12": {"name": "WS-12 (Acoltremon)", "chembl_id": "CHEMBL2441929", "role": "TRPM8 Cryo-EM Anchor"},
    "eucalyptol": {"name": "Eucalyptol (1,8-Cineole)", "chembl_id": "CHEMBL485259", "role": "Weak Cooling Terpene"},
    "capsaicin": {"name": "Capsaicin", "chembl_id": "CHEMBL294199", "role": "TRPV1 Benchmark"},
    "pramoxine": {"name": "Pramoxine", "chembl_id": "CHEMBL1198", "role": "Topical Nav Antipruritic"},
    # Negative Control
    "metformin": {"name": "Metformin", "chembl_id": "CHEMBL1431", "role": "Negative Control"},
}

TARGET_PANELS: dict[str, list[str]] = {
    "MRGPRX2": [
        "ep262", "quercetin", "luteolin", "apigenin", "kaempferol", "egcg",
        "osthole", "paeoniflorin", "paeonol", "shikonin", "rosmarinic_acid",
        "curcumin", "resveratrol", "baicalein", "imperatorin", "baicalin",
        "ciprofloxacin", "levofloxacin", "moxifloxacin", "morphine", "codeine", "rocuronium",
        "cromolyn", "ketotifen", "bilastine", "cetirizine", "fexofenadine", "menthol", "metformin",
    ],
    "CHRM3_dICL3": [
        "oxybutynin", "scopolamine", "solifenacin", "amitriptyline", "promethazine",
        "doxepin", "cyproheptadine", "diphenhydramine", "ketotifen", "montelukast",
        "hydroxyzine", "chlorpheniramine", "bilastine", "cetirizine", "fexofenadine",
        "loratadine", "rupatadine", "menthol", "pramoxine", "osthole", "paeonol",
        "quercetin", "luteolin", "egcg", "curcumin", "metformin",
    ],
    "HRH1_dICL3": [
        "doxepin", "ketotifen", "cyproheptadine", "promethazine", "rupatadine",
        "chlorpheniramine", "hydroxyzine", "cetirizine", "bilastine", "fexofenadine",
        "diphenhydramine", "loratadine", "quercetin", "luteolin", "egcg", "paeonol", "metformin",
    ],
    "TRPM8_TM": [
        "icilin", "ws12", "menthol", "eucalyptol", "capsaicin", "pramoxine",
        "osthole", "paeonol", "imperatorin", "quercetin", "luteolin", "metformin",
    ],
}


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


def largest_parent_smiles(raw_smi: str) -> str:
    frags = raw_smi.split(".")
    best = max(frags, key=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0)
    mol = Chem.MolFromSmiles(best)
    assert mol is not None, f"Invalid SMILES: {raw_smi}"
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def fetch_chembl_smiles_and_parent(chembl_id: str) -> tuple[str, str]:
    mol = http_get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json")
    assert mol is not None, f"ChEMBL molecule not found: {chembl_id}"
    par = (mol.get("molecule_hierarchy") or {}).get("parent_chembl_id") or chembl_id
    raw_smi = (mol.get("molecule_structures") or {}).get("canonical_smiles")
    if not raw_smi and par != chembl_id:
        pmol = http_get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{par}.json")
        raw_smi = ((pmol or {}).get("molecule_structures") or {}).get("canonical_smiles")
    assert raw_smi, f"No SMILES for {chembl_id}"
    return largest_parent_smiles(raw_smi), par


def fetch_chembl_target_nm(chembl_id: str, parent_id: str, target_id: str) -> tuple[float | None, str]:
    ids = ",".join(list(dict.fromkeys([chembl_id, parent_id])))
    url = (
        f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
        f"molecule_chembl_id__in={ids}&target_chembl_id={target_id}"
        f"&standard_type__in=Ki,IC50,EC50&standard_units=nM&limit=200"
    )
    data = http_get_json(url)
    if not data:
        return None, "none"
    ki_vals: list[float] = []
    other_vals: list[float] = []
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
                    other_vals.append(vf)
        except ValueError:
            pass
    if ki_vals:
        return round(statistics.median(ki_vals), 3), f"ChEMBL Ki (n={len(ki_vals)})"
    if other_vals:
        return round(statistics.median(other_vals), 3), f"ChEMBL IC50/EC50 (n={len(other_vals)})"
    return None, "none"


def main() -> None:
    print(f"[04a] Resolving {len(LIGAND_REGISTRY)} ligands from live ChEMBL...", flush=True)
    resolved: dict[str, dict[str, Any]] = {}
    for lid, info in LIGAND_REGISTRY.items():
        if info.get("smiles_override"):
            smi = largest_parent_smiles(info["smiles_override"])
            par = None
            src = "verified_clinical_isomeric_smiles"
        else:
            smi, par = fetch_chembl_smiles_and_parent(info["chembl_id"])
            src = f"ChEMBL:{info['chembl_id']}"
            time.sleep(0.08)
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
        resolved[lid] = {
            **info,
            "parent_chembl_id": par,
            "smiles": smi,
            "smiles_source": src,
            "n_heavy_atoms": mol.GetNumHeavyAtoms(),
            "n_specified_chiral_centers": len(chiral_centers),
        }
        print(f"  {lid:18s} | HA={mol.GetNumHeavyAtoms():2d} | chiral={len(chiral_centers)} | {smi[:55]}", flush=True)

    jobs: list[dict[str, Any]] = []
    for rname, lids in TARGET_PANELS.items():
        t_chembl = RECEPTORS[rname]["chembl_target"]
        print(f"\n[04a] Building {rname} panel ({len(lids)} ligands) + live ChEMBL {t_chembl} calibration anchors...", flush=True)
        for lid in lids:
            lig = resolved[lid]
            exp_nm, exp_src = (None, "none")
            if lig["chembl_id"]:
                exp_nm, exp_src = fetch_chembl_target_nm(lig["chembl_id"], lig["parent_chembl_id"] or lig["chembl_id"], t_chembl)
                time.sleep(0.07)
            exp_p = round(9.0 - __import__("math").log10(exp_nm), 3) if exp_nm else None
            job_id = f"{rname}__{lid}"
            jobs.append({
                "job_id": job_id,
                "receptor": rname,
                "ligand_id": lid,
                "ligand_name": lig["name"],
                "chembl_id": lig["chembl_id"],
                "role": lig["role"],
                "smiles": lig["smiles"],
                "smiles_source": lig["smiles_source"],
                "n_heavy_atoms": lig["n_heavy_atoms"],
                "n_specified_chiral_centers": lig["n_specified_chiral_centers"],
                "chembl_exp_nM": exp_nm,
                "chembl_exp_pActivity": exp_p,
                "chembl_exp_source": exp_src,
            })
            if exp_nm is not None:
                print(f"    cal anchor: {job_id:32s} exp={exp_nm:8.2f} nM (p={exp_p:.2f}, {exp_src})", flush=True)

    out = {
        "schema": "10-urticaria-accessible-interventions-audit-boltz2-manifest-v1",
        "n_receptors": len(RECEPTORS),
        "n_jobs": len(jobs),
        "receptors": RECEPTORS,
        "jobs": jobs,
    }
    out_path = PROC_DIR / "boltz2_accessible_manifest.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[04a] Saved manifest: {out_path} ({len(jobs)} jobs across {len(RECEPTORS)} receptors)", flush=True)


if __name__ == "__main__":
    main()
