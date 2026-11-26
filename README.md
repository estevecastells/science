# Science

Open, reproducible computational science investigations built by a human + AI research partnership.

Inspired by open research notebooks like [`solved-conjectures`](https://github.com/1337isnot1337/solved-conjectures), every folder in this repository is a self-contained investigation backed by real public datasets, verifiable code, automated tests, and honest boundaries about what is proven versus what remains a hypothesis.

## Investigations

| # | Project | Field | Core Question | Live Tool | Status |
|---|---|---|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | Computational Genomics / Clinical Biomarkers | How do shared germline glycosylation & clearance variants (`FUT2`, `FUT3`, `ABO`, `CEACAM5`, `ASGR1`) push **CEA** and **CA 19-9** up together across world ancestries—and what rare/continental blind spots exist across 807k gnomAD exomes & 2,504 real 1000G genomes? | [GlycoRef Explorer](https://estevecastells.github.io/science/glycoref/) | **v0.3 Shipped — 2,504 Real Genomes + Preprint Draft + AMY1/Panel** |
| 02 | [`02-cholu`](./02-cholu) | Translational Immunology / Pharmacology | Why do H1 antihistamines fail inconsistently in **Cholinergic Urticaria**, which non-H1 mast-cell/eosinophil targets (`TSLP`, `HRH4`, `SIGLEC8`, `BTK`, `MRGPRX2`) sit in the low-safety-liability sweet spot, and how can patients map triggers via safe N-of-1 logging? | [CholU N-of-1 Logger](https://estevecastells.github.io/science/cholu/) | **v0.1 Shipped — Open Targets v4 + ChEMBL Audit + Private N-of-1 App** |

> **What's next?** See the prioritized research roadmap in [`BACKLOG.md`](./BACKLOG.md) (including upcoming Investigation #03 on **euhydrated nocturnal dry mouth & thirst–hydration dissociation**, lab reference-range bias, and circadian immunology).

## Operating Principles

1. **Real public data only:** Every effect size, allele frequency, target safety flag, and benchmark is pulled directly from curated public repositories (EMBL-EBI GWAS Catalog, Ensembl / 1000 Genomes Phase 3, gnomAD v4.1, Open Targets Platform v4, ChEMBL) with raw API provenance preserved.
2. **Reproducible end-to-end:** Every number, table, and figure can be regenerated from scripts and verified by automated `pytest` replication checks.
3. **Brutal honesty on scope:** Biomedical tools here model *statistical baselines and hypotheses*—they are research software, never medical devices or substitutes for clinical evaluation.
4. **Local-first privacy:** Any tool that touches personal DNA or health logs runs 100% locally in Python or browser memory/`localStorage`—zero personal data ever leaves the user's machine.

## License

MIT — use, fork, audit, and improve freely.
