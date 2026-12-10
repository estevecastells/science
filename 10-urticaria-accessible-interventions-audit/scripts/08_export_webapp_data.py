#!/usr/bin/env python3
"""
Module 08 — Strict RFC-8259 Web Atlas Data Exporter & Byte-Identical Mirror
(`10-urticaria-accessible-interventions-audit`).

Exports:
  - `data/urticaria_accessible_audit_v1.json` (allow_nan=False)
  - 6 publication figures (`figures/fig01..fig06.png`)
  - 17 curated real Boltz-2 (`--use_potentials`) 3D `.cif` complexes across all 4 human targets
    (`MRGPRX2`, `CHRM3_dICL3`, `HRH1_dICL3`, `TRPM8_TM`) for interactive 3Dmol.js viewing
into BOTH `10-urticaria-accessible-interventions-audit/web/` and `docs/urticaria-accessible-audit/`
(byte-identical mirror).
"""
from __future__ import annotations

import json
import math
import shutil
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
STRUCT = ROOT / "data" / "structures"
WEB_LOCAL = ROOT / "web"
WEB_DOCS = ROOT.parent / "docs" / "urticaria-accessible-audit"

FEATURED_3D_JOBS: list[tuple[str, str]] = [
    ("TRPM8_TM__menthol", "L-Menthol @ TRPM8_TM (Topical Cooling Bypass, VSLD 3.54 Å; Monomer Construct)"),
    ("TRPM8_TM__icilin", "Icilin @ TRPM8_TM (Super-Agonist, VSLD 2.46 Å; Missing Obligatory Ca²⁺/PIP2)"),
    ("TRPM8_TM__ws12", "WS-12 @ TRPM8_TM [Monomer Off-Pocket Artifact — 9.23 Å Miss on Truncation Stump]"),
    ("MRGPRX2__ep262", "EP262 @ MRGPRX2 [Clinical Antagonist Benchmark — Boltz-2 Miss: P=0.17, 5.42 Å]"),
    ("MRGPRX2__osthole", "Osthole @ MRGPRX2 (Herbal Coumarin — Dual-Route Aq Barrier; Cosolvent Hypoth.)"),
    ("MRGPRX2__paeonol", "Paeonol @ MRGPRX2 (Herbal Acetophenone — Sole Aq Topical Borderline 0.12)"),
    ("MRGPRX2__quercetin", "Quercetin @ MRGPRX2 (PAINS Flavonol — Dual-Route Barrier)"),
    ("MRGPRX2__luteolin", "Luteolin @ MRGPRX2 (PAINS Flavone — Dual-Route Barrier)"),
    ("MRGPRX2__baicalin", "Baicalin @ MRGPRX2 (Glucuronide Activator Control, PMID:32707128)"),
    ("MRGPRX2__ciprofloxacin", "Ciprofloxacin @ MRGPRX2 (Silent Aggravator — Direct Agonist)"),
    ("HRH1_dICL3__bilastine", "Bilastine @ HRH1 (2nd-Gen Sweat-Sparing H1)"),
    ("HRH1_dICL3__cetirizine", "Cetirizine @ HRH1 (2nd-Gen Sweat-Sparing H1)"),
    ("HRH1_dICL3__doxepin", "Doxepin @ HRH1 (Sub-nM H1 / Potent CHRM3 TCA)"),
    ("CHRM3_dICL3__oxybutynin", "Oxybutynin @ CHRM3 (Positive M3 Sweat-Suppressor, Ki 1.0 nM)"),
    ("CHRM3_dICL3__diphenhydramine", "Diphenhydramine @ CHRM3 (1st-Gen H1 — ChEMBL Ki 137 nM, 25% M3 Occ [Cu/Ki=0.34])"),
    ("CHRM3_dICL3__doxepin", "Doxepin @ CHRM3 (TCA — ChEMBL Ki 15 nM, 33% M3 Occ [Cu/Ki=0.50])"),
    ("CHRM3_dICL3__bilastine", "Bilastine @ CHRM3 (Sweat-Sparing 2nd-Gen Control)"),
]


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def main() -> None:
    m1 = json.loads((PROC / "evidence_synthesis.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROC / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC / "silent_aggravators_faers.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "boltz2_accessible_audited.json").read_text(encoding="utf-8"))
    m5 = json.loads((PROC / "master_triangulation.json").read_text(encoding="utf-8"))

    for base in (WEB_LOCAL, WEB_DOCS):
        (base / "data").mkdir(parents=True, exist_ok=True)
        (base / "figures").mkdir(parents=True, exist_ok=True)
        (base / "structures").mkdir(parents=True, exist_ok=True)

    # Copy all 6 figures
    figs_copied = []
    for fp in sorted(FIGS.glob("fig*.png")):
        shutil.copy2(fp, WEB_LOCAL / "figures" / fp.name)
        shutil.copy2(fp, WEB_DOCS / "figures" / fp.name)
        figs_copied.append(fp.name)

    # Extract featured Boltz-2 3D CIFs from verified tarball
    tar_path = STRUCT / "boltz2_accessible_cifs.tar.gz"
    pred_by_id = {p["job_id"]: p for p in m4["predictions"]}
    struct_entries = []
    if tar_path.exists():
        wanted = {jid: lbl for jid, lbl in FEATURED_3D_JOBS}
        extracted: dict[str, bytes] = {}
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                stem = Path(member.name).stem
                if stem in wanted:
                    f = tf.extractfile(member)
                    if f is not None:
                        extracted[stem] = f.read()
        for jid, lbl in FEATURED_3D_JOBS:
            if jid in extracted:
                fn = f"{jid}.cif"
                (WEB_LOCAL / "structures" / fn).write_bytes(extracted[jid])
                (WEB_DOCS / "structures" / fn).write_bytes(extracted[jid])
                p = pred_by_id.get(jid, {})
                struct_entries.append({
                    "id": jid,
                    "file": f"structures/{fn}",
                    "receptor": p.get("receptor"),
                    "ligand_id": p.get("ligand_id"),
                    "label": lbl,
                    "boltz_pic50": p.get("boltz_pic50"),
                    "affinity_prob": p.get("affinity_prob"),
                    "ligand_iptm": p.get("ligand_iptm"),
                    "pocket_primary_min_a": p.get("pocket_primary_min_a"),
                    "stereo_audit_status": p.get("stereo_audit_status"),
                    "n_clashes_lt_2p0a": p.get("n_clashes_lt_2p0a"),
                })

    # Keep top 5 verified PMIDs per intervention for lean, fast browser payload
    ev_compact = []
    for ev in m1["interventions"]:
        ev_compact.append({
            **{k: v for k, v in ev.items() if k != "verified_citations"},
            "verified_citations": ev.get("verified_citations", [])[:5],
        })

    payload = sanitize({
        "schema": "10-urticaria-accessible-interventions-audit-web-v2",
        "headline_metrics": m5["headline_metrics"],
        "evidence_gap_stats": m5["evidence_gap_stats"],
        "pk_guillotine_stats": m5["pk_guillotine_stats"],
        "faers_totals": m3["faers_totals"],
        "faers_stats": m3["statistical_tests"],
        "faers_opposite_sign_hyperhidrosis_medians": m3["opposite_sign_hyperhidrosis_medians"],
        "faers_forensic_duplicate_chains": m3["forensic_duplicate_chains_exposed"],
        "boltz2_summary": m4["summary"],
        "boltz2_calibration": m4["chembl_calibration"],
        "boltz2_structural_stats": m5["boltz2_structural_stats"],
        "research_tier_counts": m5["research_tier_counts"],
        "master_interventions": m5["interventions"],
        "evidence_interventions": ev_compact,
        "pk_compounds": m2["compounds"],
        "faers_drugs": m3["drugs"],
        "boltz2_predictions": [
            {k: v for k, v in p.items() if k != "smiles"}
            for p in m4["predictions"]
        ],
        "structures_3d": struct_entries,
        "figures": figs_copied,
    })

    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (WEB_LOCAL / "data" / "urticaria_accessible_audit_v1.json").write_text(raw, encoding="utf-8")
    (WEB_DOCS / "data" / "urticaria_accessible_audit_v1.json").write_text(raw, encoding="utf-8")

    # Sync index.html if present
    idx_local = WEB_LOCAL / "index.html"
    if idx_local.exists():
        shutil.copy2(idx_local, WEB_DOCS / "index.html")

    print(f"=== MODULE 08 COMPLETE: Exported strict RFC-8259 JSON ({len(raw)/1024:.1f} KB) + {len(figs_copied)} figures + {len(struct_entries)} 3D CIFs ===")


if __name__ == "__main__":
    main()
