# Science

Open, reproducible computational science investigations built by a human + AI research partnership.

Inspired by open research notebooks like [`solved-conjectures`](https://github.com/1337isnot1337/solved-conjectures), every folder in this repository is a self-contained investigation backed by real public datasets, verifiable code, automated tests, and honest boundaries about what is proven versus what remains a hypothesis.

## Investigations

| # | Project | Field | Core Question | Live Tool | Status |
|---|---|---|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | Computational Genomics / Clinical Biomarkers | How often do shared germline glycosylation & clearance variants (`FUT2`, `FUT3`, `FUT6`, `ABO`, `ASGR1`, `CEACAM5`) simultaneously push *both* **CEA** and **CA 19-9** above standard clinical cutoffs in healthy people across world ancestries—and what rare variants (807k gnomAD v4.1 exomes) do standard panels miss? | [Interactive Explorer](https://estevecastells.github.io/science/glycoref/) | **v0.2 Shipped — 500k Sim + 807k gnomAD Rare Scan + Live Tool** |

## Operating Principles

1. **Real public data only:** Every effect size, allele frequency, and benchmark is pulled directly from curated public repositories (EMBL-EBI GWAS Catalog, Ensembl / 1000 Genomes / gnomAD, peer-reviewed clinical cohorts) with raw API provenance preserved.
2. **Reproducible end-to-end:** Every number, table, and figure can be regenerated from scripts and verified by automated `pytest` replication checks.
3. **Brutal honesty on scope:** Biomedical tools here model *statistical baselines and hypotheses*—they are research software, never medical devices or substitutes for clinical evaluation.
4. **Local-first privacy:** Any tool that touches personal genomic data runs 100% locally in Python or in the browser—zero DNA data ever leaves the user's machine.

## License

MIT — use, fork, audit, and improve freely.
