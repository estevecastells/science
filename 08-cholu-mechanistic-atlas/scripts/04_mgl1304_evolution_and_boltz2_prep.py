#!/usr/bin/env python3
"""Module 04 — MGL_1304 (PF38094 / ROW1) 5-Species Malassezia Evolutionary Dissection
& Boltz-2 GPU 114-Complex Structural Suite Manifest Builder.

Performs:
  1. Sequence & physicochemical dissection of the 5-species human-skin Malassezia MGL_1304
     pan-allergen family (M. globosa A8PX28, M. restricta A0A3G2S4X5, M. sympodialis O93972,
     M. furfur A0ABY8ETV4, M. pachydermatis A0A0N0RRY9):
       - Exact conserved Kex2/furin dibasic 'RR' proteolytic maturation site (29 kDa -> 17 kDa)
       - 10/10 Cysteine conservation & AlphaFoldDB 5-disulfide bond topology
       - Net charge titration across acidic human sweat (pH 4.5) -> dermal interstitial pH (7.4)
       - Pairwise mature-domain sequence identity matrix
  2. Builds the exact self-contained 114-complex GPU Boltz-2 manifest (`boltz2_cholu_manifest.json`):
       - Suite A (13 folds): MGL_1304 full vs mature vs 7 Hiragun-inspired truncation/disulfide-KO
         mutants + 4 Malassezia species orthologs
       - Suite B (5 PPI co-folds): Mature MGL_1304 x {MRGPRX2, FCER1A, CHRM3, TLR2} +
         positive crystallographic calibration control (IL33 x IL1RL1, PDB 4KC3)
       - Suite C (96 protein-ligand co-folds with affinity prediction): 24 clinically pivotal
         CholU/sweat drugs x 4 CholU receptors (HRH1_dICL3, CHRM3_dICL3, BTK_KD, MRGPRX2)
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

MALASSEZIA_ORTHOLOGS = [
    ("M_globosa", "Malassezia globosa", "A8PX28"),
    ("M_restricta", "Malassezia restricta", "A0A3G2S4X5"),
    ("M_sympodialis", "Malassezia sympodialis", "O93972"),
    ("M_furfur", "Malassezia furfur", "A0ABY8ETV4"),
    ("M_pachydermatis", "Malassezia pachydermatis", "A0A0N0RRY9"),
]

# 24 clinically pivotal CholU / sweat-axis small molecules for 4-receptor Boltz-2 selectivity atlas
DRUG_LIST_24 = [
    # 2nd-gen CHRM3-sparing H1
    ("Cetirizine", "H1_2nd_Clean", "CETIRIZINE"),
    ("Levocetirizine", "H1_2nd_Clean", "LEVOCETIRIZINE"),
    ("Fexofenadine", "H1_2nd_Clean", "FEXOFENADINE"),
    ("Bilastine", "H1_2nd_Clean", "BILASTINE"),
    # 2nd-gen CHRM3-active H1
    ("Desloratadine", "H1_2nd_CHRM3Active", "DESLORATADINE"),
    ("Ebastine", "H1_2nd_CHRM3Active", "EBASTINE"),
    ("Loratadine", "H1_2nd_CHRM3Active", "LORATADINE"),
    ("Rupatadine", "H1_2nd_CHRM3Active", "RUPATADINE"),
    ("Ketotifen", "H1_2nd_CHRM3Active", "KETOTIFEN"),
    # 1st-gen CHRM3-potent H1
    ("Hydroxyzine", "H1_1st_Gen", "HYDROXYZINE"),
    ("Diphenhydramine", "H1_1st_Gen", "DIPHENHYDRAMINE"),
    ("Cyproheptadine", "H1_1st_Gen", "CYPROHEPTADINE"),
    ("Promethazine", "H1_1st_Gen", "PROMETHAZINE"),
    ("Doxepin", "H1_1st_Gen", "DOXEPIN"),
    # FAERS-flagged CHRM3 CholU / sweat-shutdown triggers
    ("Olanzapine", "CNS_CHRM3_Trigger", "OLANZAPINE"),
    ("Clozapine", "CNS_CHRM3_Trigger", "CLOZAPINE"),
    ("Oxybutynin", "Muscarinic_Antag", "OXYBUTYNIN"),
    ("Glycopyrrolate", "Muscarinic_Antag", "GLYCOPYRROLATE"),
    # Axis A Clinical BTK Inhibitors (RemIND Phase III etc.)
    ("Remibrutinib", "AxisA_BTK", "REMIBRUTINIB"),
    ("Rilzabrutinib", "AxisA_BTK", "RILZABRUTINIB"),
    ("Fenebrutinib", "AxisA_BTK", "FENEBRUTINIB"),
    ("Ibrutinib", "AxisA_BTK", "IBRUTINIB"),
    # Axis B Clinical MRGPRX2 & Sudomotor Control
    ("EP262", "AxisB_MRGPRX2", "EP262"),
    ("Pilocarpine", "Sudomotor_Agonist", "PILOCARPINE"),
]

PKA_SIDE = {"D": (3.9, -1), "E": (4.1, -1), "C": (8.3, -1), "Y": (10.1, -1), "H": (6.0, 1), "K": (10.5, 1), "R": (12.5, 1)}
AA_MASS = {
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14, "E": 129.12, "Q": 128.13,
    "G": 57.05, "H": 137.14, "I": 113.16, "L": 113.16, "K": 128.17, "M": 131.20, "F": 147.18,
    "P": 97.12, "S": 87.08, "T": 101.11, "W": 186.21, "Y": 163.18, "V": 99.13,
}


def fetch_json(url: str, timeout: int = 25) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "OpenScienceLab/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def net_charge(seq: str, ph: float, disulfide_cys: bool = True) -> float:
    q = 1.0 / (1.0 + 10.0 ** (ph - 8.0)) - 1.0 / (1.0 + 10.0 ** (3.1 - ph))
    for aa in seq:
        if aa == "C" and disulfide_cys:
            continue
        if aa in PKA_SIDE:
            pka, sign = PKA_SIDE[aa]
            if sign > 0:
                q += 1.0 / (1.0 + 10.0 ** (ph - pka))
            else:
                q -= 1.0 / (1.0 + 10.0 ** (pka - ph))
    return round(q, 2)


def mw_kda(seq: str) -> float:
    return round((sum(AA_MASS.get(a, 110.0) for a in seq) + 18.015) / 1000.0, 2)


def nw_identity(s1: str, s2: str) -> float:
    """Exact Needleman-Wunsch global alignment sequence identity (%)."""
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)
    for i in range(1, m + 1):
        dp[i, 0] = -2 * i
        bt[i, 0] = 1
    for j in range(1, n + 1):
        dp[0, j] = -2 * j
        bt[0, j] = 2
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sc = dp[i - 1, j - 1] + (2 if s1[i - 1] == s2[j - 1] else -1)
            up = dp[i - 1, j] - 2
            lf = dp[i, j - 1] - 2
            if sc >= up and sc >= lf:
                dp[i, j] = sc
                bt[i, j] = 0
            elif up >= lf:
                dp[i, j] = up
                bt[i, j] = 1
            else:
                dp[i, j] = lf
                bt[i, j] = 2
    i, j = m, n
    matches, cols = 0, 0
    while i > 0 or j > 0:
        if bt[i, j] == 0:
            if s1[i - 1] == s2[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif bt[i, j] == 1:
            i -= 1
        else:
            j -= 1
        cols += 1
    return round(100.0 * matches / max(cols, 1), 1)


def cleave_after_rr(seq: str) -> tuple[int, str, str]:
    """Identify conserved Kex2/furin dibasic RR cleavage site in N-terminal 20..35 window."""
    idx = seq.find("RR", 18, 36)
    if idx == -1:
        return 29, seq[:29], seq[29:]
    cut = idx + 2
    return cut, seq[:cut], seq[cut:]


def resolve_smiles(drug: str, cname: str, chembl_df: pd.DataFrame | None) -> tuple[str | None, str]:
    if chembl_df is not None:
        m = chembl_df[chembl_df["drug"] == drug]
        if not m.empty and pd.notna(m.iloc[0]["smiles"]):
            return str(m.iloc[0]["chembl_id"]), str(m.iloc[0]["smiles"])
    # PubChem fallback preserving stereochemistry: PubChem REST renamed IsomericSMILES -> SMILES
    # (Note: the archived v1.0/v1.1 NVIDIA L4 Boltz-2 run co-folded EP262 prior to this key-name fix, using
    # PubChem ConnectivitySMILES; future re-folds will automatically retrieve stereospecific SMILES.)
    q = urllib.parse.quote(cname)
    pc = fetch_json(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/SMILES,IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON")
    props = pc["PropertyTable"]["Properties"][0]
    smi = props.get("SMILES") or props.get("IsomericSMILES") or props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
    return f"CID_{props['CID']}", str(smi)


def main() -> None:
    print("[1/3] Fetching & dissecting 5-species Malassezia MGL_1304 (PF38094) pan-allergen family...", flush=True)
    orth_data = []
    mature_seqs: dict[str, str] = {}
    full_seqs: dict[str, str] = {}
    for slug, sp_name, acc in MALASSEZIA_ORTHOLOGS:
        u = fetch_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
        seq = u["sequence"]["value"]
        cut, sig, mat = cleave_after_rr(seq)
        full_seqs[slug] = seq
        mature_seqs[slug] = mat
        cys_pos = [i + 1 for i, a in enumerate(mat) if a == "C"]
        orth_data.append({
            "slug": slug, "species": sp_name, "uniprot": acc,
            "full_len": len(seq), "rr_cut_pos": cut, "signal_pro": sig,
            "mature_len": len(mat), "mature_mw_kda": mw_kda(mat),
            "mature_n_cys": len(cys_pos),
            "charge_sweat_ph45": net_charge(mat, 4.5, disulfide_cys=True),
            "charge_sweat_ph55": net_charge(mat, 5.5, disulfide_cys=True),
            "charge_sweat_ph62": net_charge(mat, 6.2, disulfide_cys=True),
            "charge_dermis_ph74": net_charge(mat, 7.4, disulfide_cys=True),
            "mature_seq": mat,
        })
        print(f"  {sp_name:24s} ({acc}): RR@{cut} -> mature {len(mat)} aa ({mw_kda(mat)} kDa, {len(cys_pos)} Cys) | q(pH4.5)={net_charge(mat,4.5):+.1f} | q(pH5.5)={net_charge(mat,5.5):+.1f} | q(pH6.2)={net_charge(mat,6.2):+.1f} -> q(pH7.4)={net_charge(mat,7.4):+.1f}", flush=True)

    # Pairwise identity matrix on mature 17-kDa domain
    slugs = [o["slug"] for o in orth_data]
    id_mat = pd.DataFrame(index=slugs, columns=slugs, dtype=float)
    for a in slugs:
        for b in slugs:
            id_mat.loc[a, b] = 100.0 if a == b else nw_identity(mature_seqs[a], mature_seqs[b])
    id_mat.to_csv(OUT / "mgl1304_malassezia_identity_matrix.csv")
    pd.DataFrame(orth_data).to_csv(OUT / "mgl1304_malassezia_orthologs.csv", index=False)
    print("\nMature 17-kDa Domain Sequence Identity Matrix (%):\n", id_mat.to_string())

    # Analyze AlphaFoldDB AF-A8PX28-F1 per-residue pLDDT, 5 disulfides, and solvent exposure proxy (neighbor count < 10 A)
    af_cif = RAW / "AF-A8PX28-F1-model_v6.cif"
    ca_coords, ca_plddt, ca_res = {}, {}, {}
    cys_sg = {}
    with open(af_cif) as f:
        for line in f:
            if line.startswith("ATOM "):
                p = line.split()
                atom, res, resi = p[3], p[5], int(p[8])
                xyz = np.array([float(p[10]), float(p[11]), float(p[12])])
                bf = float(p[14])
                if atom == "CA":
                    ca_coords[resi] = xyz
                    ca_plddt[resi] = bf
                    ca_res[resi] = res
                elif res == "CYS" and atom == "SG":
                    cys_sg[resi] = xyz
    disulfides = []
    c_keys = sorted(cys_sg)
    for i in range(len(c_keys)):
        for j in range(i + 1, len(c_keys)):
            d = float(np.linalg.norm(cys_sg[c_keys[i]] - cys_sg[c_keys[j]]))
            if d < 3.0:
                disulfides.append({"cys1": c_keys[i], "cys2": c_keys[j], "sg_dist_angstrom": round(d, 3), "seq_sep": c_keys[j] - c_keys[i]})
    res_ids = sorted(r for r in ca_coords if r >= 30)
    coords_arr = np.array([ca_coords[r] for r in res_ids])
    dmat = np.linalg.norm(coords_arr[:, None, :] - coords_arr[None, :, :], axis=-1)
    n_nbr10 = (dmat < 10.0).sum(axis=1) - 1
    ep_rows = []
    for k, resi in enumerate(res_ids):
        ep_rows.append({
            "resi_full": resi, "resi_mature": resi - 29, "resname": ca_res[resi],
            "plddt": round(ca_plddt[resi], 2), "neighbors_10A": int(n_nbr10[k]),
            "surface_exposed": bool(n_nbr10[k] <= 12),
        })
    pd.DataFrame(ep_rows).to_csv(OUT / "mgl1304_afdb_surface_topology.csv", index=False)

    print("\n[2/3] Fetching exact human target receptor sequences for Boltz-2 GPU suite...", flush=True)
    def get_seq(acc: str) -> str:
        return fetch_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")["sequence"]["value"]

    seq_hrh1_full = get_seq("P35367")      # 487 aa
    seq_chrm3_full = get_seq("P20309")     # 590 aa
    seq_btk_full = get_seq("Q06187")       # 659 aa
    seq_mrgprx2 = get_seq("Q96LB1")        # 330 aa
    seq_fcer1a_full = get_seq("P12319")    # 257 aa
    seq_tlr2_full = get_seq("O60603")      # 784 aa
    seq_il33_full = get_seq("O95760")      # 270 aa
    seq_il1rl1_full = get_seq("Q01638")    # 556 aa

    # Crystal-accurate compact domains (matching PDB 3RZE/7DFL, 4DAJ/8E9Z, 5P9J, 7S8L, 4KC3):
    receptors = {
        "HRH1_dICL3": {
            "uniprot": "P35367",
            "note": "Human HRH1 7TM core (1-225 + GSGS + 405-487; crystal-style ICL3 excision matching PDB 3RZE/7DFL)",
            "seq": seq_hrh1_full[:225] + "GSGS" + seq_hrh1_full[404:],
            "pocket_residues": [107, 158, 198],  # Asp107 (D3.32), Trp158, Asn198 (N5.46) in 1-indexed construct
        },
        "CHRM3_dICL3": {
            "uniprot": "P20309",
            "note": "Human CHRM3 7TM core (55-260 + GSGS + 480-565; crystal-style N-term/ICL3 excision matching PDB 4DAJ/8E9Z)",
            "seq": seq_chrm3_full[54:260] + "GSGS" + seq_chrm3_full[479:565],
            "pocket_residues": [94, 95, 239],  # Exact human P20309 (590 aa): Asp148->94 (D3.32), Tyr149->95 (Y3.33), Asn508->239 (N6.52)
        },
        "BTK_KD": {
            "uniprot": "Q06187",
            "note": "Human BTK catalytic kinase domain (382-659; matching remibrutinib/ibrutinib crystal structures)",
            "seq": seq_btk_full[381:659],
            "pocket_residues": [96, 100, 158],  # Met477->96, Cys481->100, Asp539->158 in construct
        },
        "MRGPRX2": {
            "uniprot": "Q96LB1",
            "note": "Full-length human MRGPRX2 (1-330; matching cryo-EM PDB 7S8L/7VV0)",
            "seq": seq_mrgprx2,
            "pocket_residues": [164, 184],  # Glu164, Asp184 acidic subpocket 1
        },
    }
    for rname, rinfo in receptors.items():
        print(f"  Receptor {rname:12s} ({rinfo['uniprot']}): len={len(rinfo['seq'])} aa", flush=True)

    # Resolve 24 drug SMILES
    chembl_csv = OUT / "chembl_59drug_receptor_panel.csv"
    chembl_df = pd.read_csv(chembl_csv) if chembl_csv.exists() else None
    drugs_resolved = []
    for drug, dclass, cname in DRUG_LIST_24:
        cid, smi = resolve_smiles(drug, cname, chembl_df)
        drugs_resolved.append({"drug": drug, "drug_class": dclass, "id": cid, "smiles": smi})
    print(f"  Resolved SMILES for {len(drugs_resolved)}/24 drugs.", flush=True)

    print("\n[3/3] Building 114-complex GPU Boltz-2 manifest...", flush=True)
    mgl_full = full_seqs["M_globosa"]
    mgl_mat = mature_seqs["M_globosa"]  # residues 30..183 (154 aa)

    def mut_cys_to_ala(mat_seq: str, full_positions: list[int]) -> str:
        arr = list(mat_seq)
        for fp in full_positions:
            idx = fp - 30
            assert arr[idx] == "C", f"Expected C at full pos {fp}, got {arr[idx]}"
            arr[idx] = "A"
        return "".join(arr)

    suite_a = [
        {"job_id": "MGL_01_full_precursor", "group": "MGL_WT", "desc": "M. globosa MGL_1304 full precursor (1-183)", "seq": mgl_full},
        {"job_id": "MGL_02_mature_WT", "group": "MGL_WT", "desc": "M. globosa MGL_1304 mature 17-kDa allergen (30-183)", "seq": mgl_mat},
        {"job_id": "MGL_03_delN_69_183", "group": "MGL_Trunc", "desc": "N-term truncation (69-183; deletes Cys45-Cys68 clamp)", "seq": mgl_full[68:]},
        {"job_id": "MGL_04_delC_30_145", "group": "MGL_Trunc", "desc": "C-term truncation (30-145; deletes Cys101-183 staple & C-knot)", "seq": mgl_full[29:145]},
        {"job_id": "MGL_05_core_65_145", "group": "MGL_Trunc", "desc": "Central linear peptide (65-145; Hiragun JACI 2013 IgE-null)", "seq": mgl_full[64:145]},
        {"job_id": "MGL_06_KO_C45A_C68A", "group": "MGL_CysKO", "desc": "Single N-term disulfide KO (C45A/C68A)", "seq": mut_cys_to_ala(mgl_mat, [45, 68])},
        {"job_id": "MGL_07_KO_C101A_C183A", "group": "MGL_CysKO", "desc": "Single C-term staple KO (C101A/C183A)", "seq": mut_cys_to_ala(mgl_mat, [101, 183])},
        {"job_id": "MGL_08_KO_Cknot_4x", "group": "MGL_CysKO", "desc": "C-term cystine-knot KO (C154A/C173A/C158A/C164A)", "seq": mut_cys_to_ala(mgl_mat, [154, 173, 158, 164])},
        {"job_id": "MGL_09_KO_all10Cys", "group": "MGL_CysKO", "desc": "All 10 Cys->Ala (simulating reduced E. coli TF-rMGL_1304)", "seq": mgl_mat.replace("C", "A")},
        {"job_id": "MGL_10_M_restricta", "group": "Malassezia_Orth", "desc": "M. restricta A0A3G2S4X5 mature (#1 human skin fungus)", "seq": mature_seqs["M_restricta"]},
        {"job_id": "MGL_11_M_sympodialis", "group": "Malassezia_Orth", "desc": "M. sympodialis O93972 mature (Mala s 8 allergen)", "seq": mature_seqs["M_sympodialis"]},
        {"job_id": "MGL_12_M_furfur", "group": "Malassezia_Orth", "desc": "M. furfur A0ABY8ETV4 mature", "seq": mature_seqs["M_furfur"]},
        {"job_id": "MGL_13_M_pachydermatis", "group": "Malassezia_Orth", "desc": "M. pachydermatis A0A0N0RRY9 mature", "seq": mature_seqs["M_pachydermatis"]},
    ]

    suite_b = [
        {
            "job_id": "PPI_01_MGL1304_x_MRGPRX2", "desc": "Mature MGL_1304 + Human MRGPRX2 (direct non-IgE test)",
            "chain_a_name": "MRGPRX2", "chain_a_seq": seq_mrgprx2,
            "chain_b_name": "MGL_1304", "chain_b_seq": mgl_mat,
        },
        {
            "job_id": "PPI_02_MGL1304_x_FCER1A", "desc": "Mature MGL_1304 + Human FcεRIα ectodomain (26-205, IgE-dependence control)",
            "chain_a_name": "FCER1A_ecto", "chain_a_seq": seq_fcer1a_full[25:205],
            "chain_b_name": "MGL_1304", "chain_b_seq": mgl_mat,
        },
        {
            "job_id": "PPI_03_MGL1304_x_CHRM3", "desc": "Mature MGL_1304 + Human CHRM3 dICL3 (direct eccrine blockade test)",
            "chain_a_name": "CHRM3_dICL3", "chain_a_seq": receptors["CHRM3_dICL3"]["seq"],
            "chain_b_name": "MGL_1304", "chain_b_seq": mgl_mat,
        },
        {
            "job_id": "PPI_04_MGL1304_x_TLR2", "desc": "Mature MGL_1304 + Human TLR2 ectodomain (21-588, innate fungal sensing)",
            "chain_a_name": "TLR2_ecto", "chain_a_seq": seq_tlr2_full[20:588],
            "chain_b_name": "MGL_1304", "chain_b_seq": mgl_mat,
        },
        {
            "job_id": "PPI_05_POSCTRL_IL33_x_IL1RL1", "desc": "Positive calibration control: Human IL-33 (112-270) + IL1RL1/ST2 ectodomain (19-328, PDB 4KC3)",
            "chain_a_name": "IL1RL1_ecto", "chain_a_seq": seq_il1rl1_full[18:328],
            "chain_b_name": "IL33_mature", "chain_b_seq": seq_il33_full[111:270],
        },
    ]

    suite_c = []
    for rname in ["HRH1_dICL3", "CHRM3_dICL3", "BTK_KD", "MRGPRX2"]:
        for d in drugs_resolved:
            suite_c.append({
                "job_id": f"DRUG_{rname}__{d['drug']}",
                "receptor": rname,
                "drug": d["drug"],
                "drug_class": d["drug_class"],
                "smiles": d["smiles"],
            })

    manifest = {
        "schema": "08-cholu-boltz2-gpu-v1",
        "total_jobs": len(suite_a) + len(suite_b) + len(suite_c),
        "receptors": receptors,
        "suite_a_mgl1304": suite_a,
        "suite_b_ppi": suite_b,
        "suite_c_drugs": suite_c,
        "mgl1304_afdb_disulfides": disulfides,
    }
    (OUT / "boltz2_cholu_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n=== MODULE 04 COMPLETE: {manifest['total_jobs']} Boltz-2 GPU jobs ready (13 Suite A + 5 Suite B + 96 Suite C) ===")


if __name__ == "__main__":
    main()
