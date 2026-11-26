# 01 — GlycoRef: Joint Genotype-Adjusted Reference Ranges for CEA & CA 19-9

> **Research & Educational Software Only:** GlycoRef models constitutional *healthy baseline variation* caused by inherited germline genetics (`FUT2`, `FUT3`, `FUT6`, `ABO`, `ASGR1`, `CEACAM5`, `ST3GAL4`, `B3GALT5`, `B3GNT3`). It is **not** a medical device, does **not** diagnose or exclude cancer, and must never replace endoscopy, imaging, heterophile-antibody checks, or physician-guided workup.

---

## Plain-English Summary (Why This Exists)

Every clinical blood lab flags two widely ordered tumor markers using **hardcoded global cutoffs**:
- **CEA** `> 3.0 ng/mL` (non-smokers)
- **CA 19-9** `> 36.0 U/mL`

When *both* markers come back elevated in a healthy adult, clinicians intuitively treat them as two independent alarms firing simultaneously.

**The problem:** The exact same inherited DNA "config flags"—especially **`FUT2`** (secretor status), **`FUT3`/`FUT6`** (Lewis blood group enzymes), **`ABO`**, **`CEACAM5`**, and hepatic glycoprotein clearance/sialylation genes (**`ST3GAL4`**, **`B3GALT5`**, **`ASGR1`**)—control baseline serum levels of **both CEA and CA 19-9**.

Using live audited data from **14 EMBL-EBI GWAS Catalog studies (>250,000 individuals)**, **1000 Genomes Phase 3** across 5 global ancestries (`EUR`, `EAS`, `AFR`, `AMR`, `SAS`), and the Johns Hopkins clinical calibration (**Dbouk, Abe, Goggins et al., *Clin Cancer Res* 2023**), we built the first open-source, multi-ancestry, offline-first engine that models `(CEA, CA 19-9)` **jointly** and simulated **500,000 healthy diploid individuals** to quantify the real-world clinical impact.

---

## Headline Findings (N = 500,000 Simulated Healthy Diploid Adults)

### 1. Shared DNA Pleiotropy Breaks the "Independent Alarms" Assumption
- Under standard hardcoded cutoffs (`CEA > 3.0` & `CA 19-9 > 36`), **~0.50%–0.54%** of completely healthy European, East Asian, and African non-smokers trigger **BOTH tumor-marker alarms simultaneously**—**2.1× higher** than naive independent-marker math predicts (`~0.25%`).
- Even in a strict **pure-genetics sensitivity check ($\rho_{\text{resid}} = 0.00$, zero environmental correlation)**, shared DNA pleiotropy alone inflates dual false positives **1.33×–1.46×** population-wide and **6.9×–13.9×** inside `FUT-high` carriers.
- Inside the **~18%–19%** of healthy EUR/EAS/AFR adults who are **`FUT-high`** (`FUT2` non-secretor `se/se` + functional `FUT3`), **2.35%–2.67%** trigger **both** standard alarms simultaneously (rising to **3.1%–3.9%** in `FUT-high` + top-10% CEA genetics).
- **Applying GlycoRef’s personalized 99th-percentile cutoffs eliminates 90.4%–95.6% of dual false alarms across all five world ancestries.**

![Dual false-positive enrichment and reduction](./figures/fig3_dual_false_positive_enrichment.png)

### 2. Global Genomic Equity: Minimal European-Tag Panels Fail Non-European Patients
Because different continents carry completely different loss-of-function mutations in `FUT2` (`rs601338` in EUR/AFR vs. `rs1047781` in EAS) and `FUT3` (`le²` in EUR vs. `le_59_508`/`le_59_1067` in EAS/AFR/AMR/SAS):
- A minimal genotyping panel testing only the two primary European tag alleles (`rs601338` + `FUT3 le²`) misclassifies **14.4% of Europeans**, rising sharply to **59.6% of East Asians** (missing **99.99%** of true East Asian `FUT-high` individuals and **99.2%** of `FUT3-null` non-producers!), **47.1% of Africans** (missing **94.4%** of `FUT3-null` patients!), **42.8% of Admixed Americans**, and **39.5% of South Asians**.
- Nearly **4 in 10 African-ancestry adults (39.0%)** sit in the two extreme CA 19-9 groups (**19.6% `FUT3-null`** who cannot synthesize CA 19-9 + **19.4% `FUT-high`** whose healthy ceiling is `89.2 U/mL`).

![Global ancestry FUT group prevalence and misclassification](./figures/fig1_ancestry_fut_groups.png)

### 3. Visualizing How Germline DNA Moves Healthy Baselines Into the Red Zone
`FUT2` non-secretor status pushes **both** CEA and CA 19-9 upward together (same-sign pleiotropy), whereas `FUT3/FUT6` (`rs708686-T`) pushes CEA up while lowering CA 19-9 (opposite-sign pleiotropy), and common European `CEACAM5` *cis*-pQTL `rs9621-A` (`+0.71 SD` clinical CEA, `+0.95 SD` Olink) shifts CEA dramatically on its own.

![Joint healthy reference contours](./figures/fig2_joint_bivariate_contours.png)

![Pleiotropy pathway map](./figures/fig4_pleiotropy_pathway_map.png)

---

## Summary Table Across All 5 Global Superpopulations (`rho_resid = 0.15`, N = 100,000/group)

| Ancestry | `FUT3-null` (%) | `FUT-high` (%) | EUR-Only Panel Misclass (%) | Standard Dual FP (%) | Naive Indep. Dual FP (%) | `FUT-high` Dual FP (%) | GlycoRef Dual FP (%) | Dual FP Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EUR** | 7.68% | 17.89% | 14.37% | 0.530% | 0.253% | 2.354% | 0.033% | **-93.8%** |
| **EAS** | 10.22% | 17.63% | **59.63%** | 0.504% | 0.243% | 2.417% | 0.026% | **-94.8%** |
| **AFR** | **19.62%** | **19.42%** | **47.06%** | 0.543% | 0.257% | 2.498% | 0.024% | **-95.6%** |
| **AMR** | 16.53% | 9.79% | 42.81% | 0.341% | 0.157% | 2.605% | 0.025% | **-92.7%** |
| **SAS** | 14.04% | 7.11% | 39.45% | 0.281% | 0.130% | 2.672% | 0.027% | **-90.4%** |

---

## Key Bioinformatics Safeguards Built Into GlycoRef

1. **Haplotype-Aware `FUT3` Calling (No Cis Double-Counting):** `rs812936-G` (`c.202T>C`) and `rs778986-A` (`c.314C>T`) sit in *cis* on the same chromosome (`le²`), and `rs28362459-C` (`c.59T>G`) is the backbone for `rs3745635-T` (`le_59_508`) and `rs3894326-T` (`le_59_1067`) — verified mathematically across all 5 continents in 1000 Genomes ($\text{freq}(59\text{G}) \approx \text{freq}(508\text{A}) + \text{freq}(1067\text{A})$). Naive SNP-counting tools falsely call `Le/le` heterozygotes as `FUT3-null`; GlycoRef resolves cis haplotypes cleanly for both phased (`|`) and unphased (`/`) genotypes.
2. **Palindromic SNP Strand Audit:** Verified `rs1047781` (`A/T`) allele direction across independent East Asian GWAS (`GCST90429169`) and clinical cohorts (`Dbouk 2023`), preventing strand-flip sign errors.
3. **100% Local-First Privacy:** Both the Python CLI and the standalone browser tool (`web/index.html`) execute entirely on your local device with zero network transmission.

---

## Quick Start

### 1. Interactive Browser Explorer (Live Online or Offline — 100% Client-Side)
- **Live tool:** https://estevecastells.github.io/science/glycoref/
- **Offline copy:** Open [`web/index.html`](./web/index.html) directly in any browser—toggle DNA flags, test presets, or drop a local 23andMe/Ancestry `.txt` or GRCh38 `.vcf` file privately on your own machine (zero network uploads).

### 2. Python CLI & Reproducibility
```bash
cd 01-glycoref
uv sync --extra dev

# Run automated replication & verification suite (7 tests)
.venv/bin/pytest -v

# Score a local WGS VCF or 23andMe file (never leaves your computer)
.venv/bin/glycoref score --vcf my_genome_grch38.vcf.gz --ancestry EUR --cea 5.5 --ca199 65

# Or test directly with manual SNPs
.venv/bin/glycoref score --snp rs601338=A/A --snp rs812936=A/A --snp rs9621=G/A --cea 7.5 --ca199 75

# Regenerate all 500,000-person simulation tables and publication figures
.venv/bin/python scripts/run_discovery_analysis.py
```

---

## Primary Data Provenance
- **Dbouk M, Abe T, Goggins M, et al.** *Clinical Cancer Research* (2023) — 4-group `FUT2`/`FUT3` clinical CA 19-9 upper limits (`3.0`, `34.9`, `41.8`, `89.2 U/mL`).
- **Ólafsson S, et al.** *Cancer Epidemiol Biomarkers Prev* (2020; PMID 31666285; `GCST009650`, `GCST009648`) — Icelandic clinical CEA (N=22,309) & CA 19-9 (N=9,945) GWAS.
- **EMBL-EBI GWAS Catalog v2** — `EFO_0005760` (CEA), `EFO_0010584` (CA 19-9), `OBA_2051089` (`CEACAM5` UKB-PPP `GCST90468696` N=47,745 & `GCST90860080` N=49,718; Korean `GCST90662869` N=153,950 & `GCST90429169`).
- **Ensembl REST API / 1000 Genomes Phase 3** — GRCh38 coordinates, genomic `+` strand alleles, and 5-superpopulation allele frequencies (`data/raw/ensembl_core_variants.json`).
