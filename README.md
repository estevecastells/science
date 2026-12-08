# Science

Open, reproducible computational science investigations built by a human + AI research partnership.

Inspired by open research notebooks like [`solved-conjectures`](https://github.com/1337isnot1337/solved-conjectures), every folder in this repository is a self-contained investigation backed by real public datasets, verifiable code, automated tests, and honest boundaries about what is proven versus what remains a hypothesis.

## Investigations

| # | Project | Field | Core Question | Live Tool | Status |
|---|---|---|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | Computational Genomics / Clinical Biomarkers | How do shared germline glycosylation & clearance variants (`FUT2`, `FUT3`, `ABO`, `CEACAM5`, `ASGR1`, `MUC1`, `AMY1`) shift **7 routine blood biomarkers** across world ancestries—validated across 807k gnomAD exomes & 2,504 real 1000G genomes? | [GlycoRef v0.4 Explorer](https://estevecastells.github.io/science/glycoref/) | **v0.4 Shipped — Offline DNA Parser + 7 Markers in Browser + Preprint** |
| 02 | [`02-cholu`](./02-cholu) | Translational Immunology / Pharmacology | Why do H1 antihistamines fail inconsistently in **Cholinergic Urticaria**, which targets sit in the 0–1 safety-flag & 0.000-TPM-brain sweet spot (`MRGPRX2`, `BTK`, `TSLP`, `HRH4`, `SIGLEC8`), and how do their ChEMBL chemical spaces compare? | [CholU N-of-1 Logger](https://estevecastells.github.io/science/cholu/) | **v0.2 Shipped — Open Targets + ChEMBL Chemical Space + GTEx v2** |
| 03 | [`03-nocturnal-dryness`](./03-nocturnal-dryness) | Everyday Physiology / Psychrometrics / Pharmacology | Why do fully hydrated people wake up parched at night? Combines a nighttime saliva-shutdown evaporation simulator, live ChEMBL `CHRM3` dry-mouth drug audit, and GTEx salivary bridge (`FUT2`/`MUC7`/`AQP5`). | [Nocturnal Dryness Lab](https://estevecastells.github.io/science/nocturnal-dryness/) | **v0.1 Shipped — ChEMBL `CHRM3` Audit + Physics Sim + N-of-1 Debugger** |
| 04 | [`04-meibomian-lipid-film`](./04-meibomian-lipid-film) | Ocular Biophysics / Bioheat PDE / Pharmacology | Why do eyelid oil glands clog so tears evaporate 3×–5× faster, which daily creams/drops sabotage meibocytes (TFOS 2023), and why does IPL sometimes fail? Includes 1D Bioheat PDE, 18-gene Open Targets/ChEMBL/GTEx audit, and BYOK photo/DB INCI scanner. | [Meibomian Lab v0.3](https://estevecastells.github.io/science/mgd/) | **v0.3 Shipped — BYOK Photo/DB INCI Scanner + Auto-Log + IPL Guide + Bioheat PDE** |
| 05 | [`05-circadian-immune`](./05-circadian-immune) | Chronobiology / Pharmacovigilance / Cutaneous Immunology | Why do cutaneous mast-cell flares spike at dawn, does live `openFDA FAERS` (21.05M reports) reproduce the May 2025 cetirizine withdrawal signal, and how does `CellGemma` (`google/cellgemma-e4b`) respond to human PBMC cytokines & cortisol-clock (`NR3C1`/`FKBP5`/`NR1D1`/`PER2`) perturbations? | [Circadian Immune Lab v0.2](https://estevecastells.github.io/science/circadian-immune/) | **v0.2 Shipped — openFDA FAERS + GTEx v2 Skin Clock + Live CellGemma PBMC/CRISPRi Audit** |
| 06 | [`06-mrgprx2-virtual-screen`](./06-mrgprx2-virtual-screen) | Structural Biophysics / 3D Docking / Boltz-2 / Deep Learning | Can 11,364 3D AutoDock Vina runs + **92 live GPU `Boltz-2` (MIT) flexible 3D co-folding** complexes + 75 strict Bemis–Murcko scaffold-CV models separate `MRGPRX2` actives from non-cationic peripheral scaffolds—and what do 21M FDA FAERS & `CellGemma` reveal? | [MRGPRX2 3D & Boltz-2 Atlas v0.3](https://estevecastells.github.io/science/mrgprx2-screen/) | **v0.3 Shipped — 11.4k Vina + 92 GPU `Boltz-2` Flexible Co-Folds + 75 Scaffold Models + `CellGemma`** |
| 07 | [`07-cellgemma-stress-test`](./07-cellgemma-stress-test) | Foundation Models / Mechanistic Interpretability / Single-Cell | Where inside `CellGemma-E4B`'s 42 layers & individual attention heads does chemical/PPI structure live, and how does it hold up against real wet-lab Perturb-seq & dose ground truth? **805 live native `bfloat16` GPU runs** (incl. **173 full `2,048`-tok `<eos>` sweeps**) + **42-layer & 16-head causal patching** (dual-route `L29.H2`/`L29.H6`, `1.76×` synergy), 100% OOD `Adamson 2016` (`36/36`), `Norman 2019` (`30/30` double-counting & `11/12` STRING-KG), `SciPlex 3` (`96/96` vs OOD Ridge), & Stage-2 `BatchNorm1d` sign-inversion audit. | [CellGemma Audit Lab v2.1](https://estevecastells.github.io/science/cellgemma-audit/) | **v2.1 Shipped — 805 `BF16` Runs + 9 Figs + Preprint PDF + [Zenodo DOI](https://doi.org/10.5281/zenodo.24974249)** |

> **What's next?** See the prioritized research roadmap in [`BACKLOG.md`](./BACKLOG.md) (next up: context-adjusted routine lab reference ranges, circadian mast-cell flares, and histamine enzymology).

## Operating Principles

1. **Real public data only:** Every effect size, allele frequency, target safety flag, receptor affinity, and tissue expression value is pulled directly from curated public repositories (EMBL-EBI GWAS Catalog, Ensembl / 1000 Genomes Phase 3, gnomAD v4.1, Open Targets Platform v4, ChEMBL v3, GTEx Portal v2) with raw API provenance preserved.
2. **Reproducible end-to-end:** Every number, table, and figure can be regenerated from scripts and verified by automated `pytest` replication checks.
3. **Brutal honesty on scope:** Biomedical tools here model *statistical baselines and hypotheses*—they are research software, never medical devices or substitutes for clinical evaluation.
4. **Local-first privacy:** Any tool that touches personal DNA or health logs runs 100% locally in Python or browser memory/`localStorage`—zero personal data ever leaves the user's machine.

## License

MIT — use, fork, audit, and improve freely.
