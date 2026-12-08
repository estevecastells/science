# AGENTS.md — Open Science Lab Operating Rules

Instructions for AI coding and research agents working in `estevecastells/science`.

## 1. Scientific Rigor & Reproducibility
- **Real public data only:** Every quantitative claim, allele frequency, receptor affinity, tissue TPM, crystal/cryo-EM structure, and pharmacovigilance ratio must come from real public datasets (EMBL-EBI GWAS Catalog, 1000 Genomes, gnomAD, Ensembl, Open Targets, ChEMBL, GTEx, RCSB PDB, B3DB, openFDA FAERS) with exact scripts and raw/curated provenance preserved.
- **Brutal honesty on negative results & bugs:** Never p-hack, cherry-pick, or hide null results. If a pipeline bug or data-leakage flaw is discovered (e.g., silent scaffold-split fallback), fix it, add a regression test, and document the before/after correction openly.
- **Mandatory independent adversarial peer-review ("Reviewer #2" gate):** Before finalizing any investigation, manuscript, or major release, ALWAYS spawn at least one **independent, fresh-context read-only subagent** (never author self-review) acting as a skeptical, hostile domain reviewer tasked with breaking every headline claim across six failure modes: (1) sample overlap, train/test leakage, or circularity; (2) confounding by indication, batch, or ascertainment bias; (3) missing negative or opposite-sign specificity controls; (4) upstream public-dataset metadata/label-orientation errors (e.g., GEO sample swaps); (5) exact numeric consistency across prose, tables, figures, and processed CSV/JSON outputs; and (6) overclaiming beyond computational evidence. Resolve every valid critique via a new control, fix + regression test, or explicit Limitation before pushing.
- **Mandatory visual QA:** Visually inspect every generated figure and compiled PDF before committing and fix any label overlap, clipping, pagination orphan, or legend collision.
- **Verification before every push:** Run all relevant `pytest` suites, run `node --check` on every HTML/JS app under `docs/`, use repo-relative or portable `Path.home()` paths (never hardcoded `/Users/...` or `/home/...` paths), and verify GitHub Pages builds return HTTP `200 OK`.

## 2. Privacy, Secrets & Medical Safety
- **Zero personal or private data in public artifacts:** Never include personal health details, individual names, clinic names, or private conversation context in commits, READMEs, web apps, figures, or public summaries.
- **Zero secrets in git:** Never print, echo, or commit API keys, tokens, `.env` files, or anything under `.secrets/` or `.agents/`.
- **Strict research/educational scope:** All biomedical tools and reports are research software only—never clinical advice, diagnosis, or prescribing guidance.

## 3. Upstream Open-Source Bug Reports & Fix Contributions (Authorized)
When encountering a genuine bug in an upstream open-source library or tool during work in this repository, the agent is **authorized** to report bugs and/or contribute upstream fix PRs without waiting for prior approval, provided all of the following quality gates are met:
1. **Check for duplicates first:** Search both open and closed issues/PRs on the upstream repository (and any relevant packaging repo, e.g., wheel builders) before opening a new issue. If an issue already exists, do not duplicate it—only add a brief confirming comment when contributing genuinely new environment/reproducer signal or a concrete root-cause finding.
2. **Minimal Reproducible Example (MRE):** Verify the bug cleanly in isolation and include exact OS, architecture, runtime, and library versions plus a short copy-paste reproducer.
3. **Minimal, tested PRs:** Before opening a pull request, read the repository's `CONTRIBUTING.md` (if present), keep the diff tightly scoped to the bug, include a unit test that fails before the fix and passes after, and run the relevant upstream test suite locally.
4. **High-signal, human tone:** Keep issues, comments, and PR descriptions concise, technical, respectful, and free of filler.
5. **Privacy & attribution:** Never include local private paths, credentials, or personal data in upstream posts or commit messages. Always share clickable URLs of any upstream issues, comments, or PRs opened in the conversation summary.
