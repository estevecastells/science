#!/usr/bin/env python3
"""Fetch live Open Targets Platform v4 and EMBL-EBI ChEMBL v3 data for Investigation 04:
Meibomian Gland Dysfunction (MGD) & Evaporative Dry Eye.

Collects:
1. Disease-level clinical drug counts & associated target counts across ocular surface diseases
   (MGD / Meibomian gland disorder, Dry Eye Syndrome, Blepharitis, Conjunctivitis, Glaucoma)
   to quantify the MGD clinical pipeline gap.
2. 18-gene MGD mechanistic target network spanning 4 biological bottlenecks:
   - Meibogenesis & Lipid Fluidity (PPARG, SOAT1, SCD, ELOVL4, AWAT2, CYP4F22)
   - Hormonal & Exocrine Regulation (AR, ESR1, CHRM3, AQP5)
   - Ductal Hyperkeratinization & Retinoid Toxicity (KRT1, TGM1, RARA)
   - Ocular Surface Tear Reflex & Inflammation (TRPM8, CHRNA4, ITGAL, PPIA, MMP9)
3. ChEMBL potent small-molecule bioactivities (pChEMBL >= 6) per target + approved/late-stage MGD drugs.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OT_GQL = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
OUT_OT = Path(__file__).resolve().parents[1] / "data" / "raw" / "opentargets_mgd_network.json"
OUT_CHEMBL = Path(__file__).resolve().parents[1] / "data" / "raw" / "chembl_mgd_targets.json"

TARGET_SPEC = [
    # Module A: Meibogenesis & Lipid Fluidity (making runny oil vs. solid wax)
    ("PPARG",   "ENSG00000132170", "meibogenesis_lipid", "Master nuclear receptor driving meibocyte lipid production"),
    ("SOAT1",   "ENSG00000057252", "meibogenesis_lipid", "Cholesteryl ester synthase; inhibition lowers meibum melting point"),
    ("SCD",     "ENSG00000099194", "meibogenesis_lipid", "Stearoyl-CoA desaturase; inserts cis-double bonds to drop lipid melting point"),
    ("ELOVL4",  "ENSG00000118402", "meibogenesis_lipid", "Very-long-chain (>=C26) fatty acid elongase essential for tear lipid layer"),
    ("AWAT2",   "ENSG00000147160", "meibogenesis_lipid", "Wax ester synthase; knockout abolishes wax esters & causes severe MGD"),
    ("CYP4F22", "ENSG00000171954", "meibogenesis_lipid", "Omega-hydroxylase supporting polar lipid barrier / OAHFA family"),
    # Module B: Hormonal & Exocrine Gland Survival / Secretion
    ("AR",      "ENSG00000169083", "hormonal_exocrine",  "Androgen receptor; master trophic maintainer of meibomian gland lipid output"),
    ("ESR1",    "ENSG00000091831", "hormonal_exocrine",  "Estrogen receptor alpha; opposes androgenic lipogenesis in meibocytes"),
    ("CHRM3",   "ENSG00000133019", "hormonal_exocrine",  "Muscarinic M3 receptor; cholinergic tear/gland tone (antihistamine off-target!)"),
    ("AQP5",    "ENSG00000161798", "hormonal_exocrine",  "Aquaporin-5 water channel in lacrimal gland & corneal/conjunctival epithelium"),
    # Module C: Ductal Hyperkeratinization & Retinoid Gland Atrophy
    ("KRT1",    "ENSG00000167768", "keratinization",     "Epithelial keratin upregulated in hyperkeratinized meibomian duct plugs"),
    ("TGM1",    "ENSG00000092295", "keratinization",     "Transglutaminase-1 cross-linking tough cornified keratin envelopes"),
    ("RARA",    "ENSG00000131759", "keratinization",     "Retinoic acid receptor alpha; mediates isotretinoin-induced MGD gland atrophy"),
    # Module D: Tear Reflex & Ocular Surface Inflammation
    ("TRPM8",   "ENSG00000144481", "reflex_inflammation","Corneal cold-sensing channel stimulating basal tear film (acoltremon target)"),
    ("CHRNA4",  "ENSG00000101204", "reflex_inflammation","Trigeminal nicotinic AChR triggering nasolacrimal tear reflex (varenicline)"),
    ("ITGAL",   "ENSG00000005844", "reflex_inflammation","LFA-1 integrin mediating ocular surface T-cell inflammation (lifitegrast)"),
    ("PPIA",    "ENSG00000196262", "reflex_inflammation","Cyclophilin A / calcineurin pathway (cyclosporine ophthalmic target)"),
    ("MMP9",    "ENSG00000100985", "reflex_inflammation","Matrix metalloproteinase-9 elevated by tear hyperosmolarity & breakup"),
]

DISEASE_SEARCH_TERMS = [
    ("meibomian_gland_dysfunction", "meibomian"),
    ("blepharitis", "blepharitis"),
    ("dry_eye_syndrome", "dry eye syndrome"),
    ("keratoconjunctivitis_sicca", "keratoconjunctivitis sicca"),
    ("allergic_conjunctivitis", "allergic conjunctivitis"),
    ("glaucoma", "open-angle glaucoma"),
]


def post_gql(query: str, variables: dict) -> dict:
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(
        OT_GQL,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "science-open-lab/0.4"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        if "errors" in res:
            raise RuntimeError(f"Open Targets GQL error: {res['errors']}")
        return res["data"]


def get_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "science-open-lab/0.4"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_diseases() -> list[dict]:
    search_q = """
    query($q: String!) {
      search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 5}) {
        hits { id name entity }
      }
    }
    """
    disease_q = """
    query($id: String!) {
      disease(efoId: $id) {
        id
        name
        description
        associatedTargets(page: {index: 0, size: 1}) { count }
        drugAndClinicalCandidates {
          count
          rows {
            maxClinicalStage
            drug { id name drugType maximumClinicalStage }
          }
        }
      }
    }
    """
    out = []
    for key, term in DISEASE_SEARCH_TERMS:
        hits = post_gql(search_q, {"q": term})["search"]["hits"]
        if not hits:
            print(f"[WARN] No Open Targets disease hit for {term}")
            continue
        best = hits[0]
        ddata = post_gql(disease_q, {"id": best["id"]})["disease"]
        drugs = ddata.get("drugAndClinicalCandidates") or {}
        uniq_drugs = sorted({(r.get("drug") or {}).get("name", "") for r in drugs.get("rows", []) if (r.get("drug") or {}).get("name")})
        rec = {
            "key": key,
            "query": term,
            "id": ddata["id"],
            "name": ddata["name"],
            "associated_targets_count": (ddata.get("associatedTargets") or {}).get("count", 0),
            "clinical_drug_rows_count": drugs.get("count", 0),
            "unique_clinical_drugs_sample": len(uniq_drugs),
            "example_drugs": uniq_drugs[:10],
        }
        out.append(rec)
        print(
            f"[OT Disease] {rec['name']:36s} ({rec['id']:15s}) | "
            f"drugs={rec['clinical_drug_rows_count']:4d} (uniq={rec['unique_clinical_drugs_sample']:3d}) | "
            f"targets={rec['associated_targets_count']:5d}"
        )
        time.sleep(0.1)
    return out


def fetch_targets() -> list[dict]:
    tq = """
    query($id: String!) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        tractability { label modality value }
        safetyLiabilities { event }
        drugAndClinicalCandidates {
          count
          rows {
            maxClinicalStage
            drug { id name drugType maximumClinicalStage }
            diseases { disease { id name } }
          }
        }
      }
    }
    """
    results = []
    for sym, ensg, mod, role in TARGET_SPEC:
        t = post_gql(tq, {"id": ensg})["target"]
        if not t:
            print(f"[WARN] Missing OT target {sym} ({ensg})")
            continue
        drugs_block = t.get("drugAndClinicalCandidates") or {}
        rows = drugs_block.get("rows") or []
        drug_names = []
        ocular_drugs = []
        for r in rows:
            dname = (r.get("drug") or {}).get("name")
            if dname and dname not in drug_names:
                drug_names.append(dname)
            dis_names = [((x.get("disease") or {}).get("name") or "").lower() for x in (r.get("diseases") or [])]
            if any(k in dn for dn in dis_names for k in ("dry eye", "meibomian", "blepharitis", "ocular", "keratoconjunctivitis", "eye", "conjunctiv")):
                if dname and dname not in ocular_drugs:
                    ocular_drugs.append(dname)

        tr = t.get("tractability") or []
        sm_tractable = any(x["modality"] == "SM" and x["value"] for x in tr)
        ab_tractable = any(x["modality"] == "AB" and x["value"] for x in tr)
        safety_events = sorted({x["event"] for x in (t.get("safetyLiabilities") or []) if x.get("event")})

        rec = {
            "symbol": sym,
            "ensembl_id": ensg,
            "module": mod,
            "role": role,
            "approved_name": t.get("approvedName"),
            "ot_clinical_drugs_count": drugs_block.get("count", 0),
            "unique_clinical_drugs": len(drug_names),
            "example_drugs": drug_names[:8],
            "ocular_clinical_drugs": ocular_drugs[:8],
            "safety_liabilities_count": len(safety_events),
            "safety_events_sample": safety_events[:8],
            "sm_tractable": sm_tractable,
            "ab_tractable": ab_tractable,
        }
        results.append(rec)
        print(
            f"[OT Target ] {sym:8s} | {mod:20s} | drugs={rec['ot_clinical_drugs_count']:3d} | "
            f"ocular={len(ocular_drugs):2d} | safety={rec['safety_liabilities_count']:2d} | "
            f"SM={sm_tractable} | ex={drug_names[:3]}"
        )
        time.sleep(0.08)
    return results


def fetch_chembl_for_targets() -> dict[str, dict]:
    out = {}
    for sym, ensg, mod, _ in TARGET_SPEC:
        # Resolve single-protein human target in ChEMBL by gene symbol
        q = urllib.parse.urlencode(
            {
                "target_components__target_component_synonyms__component_synonym__iexact": sym,
                "organism": "Homo sapiens",
                "target_type": "SINGLE PROTEIN",
                "format": "json",
                "limit": 10,
            }
        )
        tdata = get_json(f"{CHEMBL_BASE}/target.json?{q}")
        targs = tdata.get("targets", [])
        tid = None
        for tg in targs:
            # Prefer exact gene symbol match in target_components
            comps = tg.get("target_components") or []
            syns = {s.get("component_synonym", "").upper() for c in comps for s in (c.get("target_component_synonyms") or [])}
            if sym.upper() in syns:
                tid = tg["target_chembl_id"]
                break
        if not tid and targs:
            tid = targs[0]["target_chembl_id"]

        potent_count = 0
        mech_count = 0
        if tid:
            qa = urllib.parse.urlencode(
                {
                    "target_chembl_id": tid,
                    "pchembl_value__gte": "6.0",
                    "standard_relation": "=",
                    "format": "json",
                    "limit": 1,
                }
            )
            adata = get_json(f"{CHEMBL_BASE}/activity.json?{qa}")
            potent_count = (adata.get("page_meta") or {}).get("total_count", 0)

            qm = urllib.parse.urlencode({"target_chembl_id": tid, "format": "json", "limit": 1})
            mdata = get_json(f"{CHEMBL_BASE}/mechanism.json?{qm}")
            mech_count = (mdata.get("page_meta") or {}).get("total_count", 0)

        out[sym] = {
            "symbol": sym,
            "target_chembl_id": tid,
            "potent_bioactivities_pchembl_ge_6": potent_count,
            "approved_mechanisms_count": mech_count,
        }
        print(f"[ChEMBL    ] {sym:8s} -> {str(tid):12s} | potent(pChEMBL>=6)={potent_count:6d} | mechanisms={mech_count:3d}")
        time.sleep(0.1)
    return out


def main() -> None:
    OUT_OT.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    diseases = fetch_diseases()
    targets = fetch_targets()
    chembl = fetch_chembl_for_targets()

    OUT_OT.write_text(
        json.dumps(
            {
                "source": "Open Targets Platform GraphQL API v4",
                "fetched_at": ts,
                "diseases": diseases,
                "targets": targets,
            },
            indent=2,
        )
    )
    OUT_CHEMBL.write_text(
        json.dumps(
            {
                "source": "EMBL-EBI ChEMBL REST API v3",
                "fetched_at": ts,
                "targets": chembl,
            },
            indent=2,
        )
    )
    print(f"\nSaved Open Targets data to {OUT_OT} and ChEMBL data to {OUT_CHEMBL}")


if __name__ == "__main__":
    main()
