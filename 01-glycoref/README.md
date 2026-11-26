# 01 — GlycoRef (v0.3): Joint Genotype-Adjusted Reference Ranges for CEA, CA 19-9 & Multi-Biomarker Panel

> **Research & Educational Software Only:** GlycoRef models constitutional *healthy baseline variation* caused by inherited germline genetics (`FUT2`, `FUT3`, `FUT6`, `ABO`, `ASGR1`, `CEACAM5`, `ST3GAL4`, `B3GALT5`, `B3GNT3`, `MUC1`, `MUC16`, `SERPINA1`, `AMY1`). It is **not** a medical device, does **not** diagnose or exclude cancer, and must never replace endoscopy, imaging, heterophile-antibody checks, or physician-guided workup.

- **Live Interactive Explorer (100% Client-Side, Zero Uploads):** https://estevecastells.github.io/science/glycoref/
- **Full Preprint Manuscript Draft:** [`MANUSCRIPT.md`](./MANUSCRIPT.md)

---

## Plain-English Summary (Why This Exists)

Every clinical blood lab flags two widely ordered tumor markers using **hardcoded global cutoffs**:
- **CEA** `> 3.0 ng/mL` (non-smokers)
- **CA 19-9** `> 36.0 U/mL`

When *both* markers come back elevated in a healthy adult, clinicians intuitively treat them as two independent alarms firing simultaneously.

**The problem:** The exact same inherited DNA "config flags"—especially **`FUT2`** (secretor status), **`FUT3`/`FUT6`** (Lewis blood group enzymes), **`ABO`**, **`CEACAM5`**, and hepatic glycoprotein clearance/sialylation genes (**`ST3GAL4`**, **`B3GALT5`**, **`ASGR1`**)—control baseline serum levels of **both CEA and CA 19-9**.

Using live audited data from **14 EMBL-EBI GWAS Catalog studies (>250,000 individuals)**, **gnomAD v4.1 (807,162 human exomes & genomes)**, **1000 Genomes Phase 3** across 5 global ancestries (`EUR`, `EAS`, `AFR`, `AMR`, `SAS`), and the Johns Hopkins clinical calibration (**Dbouk, Abe, Goggins et al., *Clin Cancer Res* 2023**), we built an open-source, multi-ancestry, offline-first engine that models `(CEA, CA 19-9)` **jointly**—supporting both common SNP panels and **whole-gene rare coding/pLoF scanning for 30× WGS VCFs**.

---

## Headline Findings (v0.2 — N = 500,000 Simulated Healthy Diploid Adults + 807k gnomAD v4.1 Exomes)

### 1. Shared DNA Pleiotropy Breaks the "Independent Alarms" Assumption
- Under standard hardcoded cutoffs (`CEA > 3.0` & `CA 19-9 > 36`), **0.49%–0.58%** of completely healthy European, East Asian, South Asian, and African non-smokers trigger **BOTH tumor-marker alarms simultaneously**—**2.0×–2.4× higher** than naive independent-marker math predicts.
- Even in a strict **pure-genetics sensitivity check ($\rho_{\text{resid}} = 0.00$, zero environmental correlation)**, shared DNA pleiotropy alone inflates dual false positives **1.39×–1.53×** population-wide and **6.2×–11.2×** inside `FUT-high` carriers.
- Inside healthy **`FUT-high`** carriers (`15.6%–21.4%` of EUR/EAS/SAS/AFR adults), **2.3%–2.8%** trigger **both** standard alarms simultaneously (rising to **3.2%–4.2%** in `FUT-high` + top-10% CEA genetics).
- **GlycoRef’s personalized 99th-percentile cutoffs eliminate 92.0%–95.5% of dual false alarms across all five world ancestries.**

![Dual false-positive enrichment and reduction](./figures/fig3_dual_false_positive_enrichment.png)

### 2. Uncovering the South Asian `FUT2 se³⁰²` Blind Spot & Rare Coding Burden (gnomAD v4.1)
Scanning **3,099 coding variants across 807,162 exomes/genomes** in `FUT2`, `FUT3`, `CEACAM5`, and `ASGR1` exposed a major ancestry blind spot in standard 2-SNP (`rs601338` + `rs1047781`) `FUT2` clinical panels (including our own v0.1!):
- **`rs200157007` (`p.Pro112Leu`, South Asian `se³⁰²` non-secretor allele)** has a **`13.66%` allele frequency in South Asians** (`REVEL = 0.734`). Without it, **53.8% of South Asian `FUT-high` individuals are missed** (true prevalence jumps from `7.3%` → **`15.8%`**!).
- Ancestry-specific truncating `FUT2` alleles—African frameshift **`rs1799761` (`1.55%`)** & stop-gain **`rs144566043` (`0.65%`)**, and East Asian stop-gains **`rs1800030` (`0.62%`)** & **`rs1800028` (`0.47%`)**—are systematically missed by LOFTEE `HC` filters because `FUT2` and `FUT3` are single-coding-exon genes (`END_TRUNC` / `LC`).
- **888 additional curated rare truncating & high-confidence damaging missense variants** across `FUT2`, `FUT3`, `CEACAM5` (114 rare pLoF "CEA low-producer" alleles), and `ASGR1` (82 rare truncating hepatic-clearance alleles), plus replicated low-frequency UK Biobank / deCODE CEA pQTLs (`rs41309437` `+0.82 SD` Olink at `1.02%` EUR; `rs200489612` `ASGR1/DLG4` locus at `0.48%` EUR), are now scanned automatically in `glycoref score --vcf`.

![gnomAD v4.1 South Asian blind spot and rare coding burden](./figures/fig5_gnomad_v4_blindspots.png)

### 3. Global Genomic Equity: Minimal European-Tag Panels Fail Non-European Patients
- A minimal genotyping panel testing only the two primary European tag alleles (`rs601338` + `FUT3 le²`) misclassifies **14.4% of Europeans**, rising sharply to **60.2% of East Asians**, **48.2% of Africans**, **44.7% of South Asians**, and **43.0% of Admixed Americans**.
- Over **4 in 10 African-ancestry adults (41.0%)** sit in the two extreme CA 19-9 groups (**19.6% `FUT3-null`** non-producers + **21.4% `FUT-high`** high-baseline producers).

![Global ancestry FUT group prevalence and misclassification](./figures/fig1_ancestry_fut_groups.png)

### 4. Empirical Validation Across All 2,504 Real Phased Human Genomes (1000 Genomes Phase 3)
To verify our model under real linkage disequilibrium (not just simulation), we scored all **2,504 real phased human genomes (5,008 chromosomes)** directly from 1000 Genomes Phase 3 (`scripts/validate_1000g_real_genomes.py`):
- **Strict cis-linkage proof:** `FUT3 314T` sits in *cis* with `202C` on **559/559 (100.0%)** real chromosomes (`508A` with `59G` on 99.1%; `1067A` with `59G` on 97.7%). A naive unphased SNP-counting script falsely classifies **29.0% of real Europeans** as `FUT3-null`!
- **Real South Asian *se³⁰²* proof:** `rs200157007-T` had **0/179 cis co-occurrence** with `rs601338-A` and reclassified **63 of 489 real South Asians** into `FUT-high` (`9.4%` → **`22.3%`** — **57.8% missed** by 2-SNP panels!).
- **Independent African *FUT3* `c.484G>A` (`rs28362463`) haplotype:** Found on **243/243 (100.0%) independent African chromosomes** without `59G`, `508A`, `202C`, or `1067A` (18.4% AF in 1000G AFR), highlighting an urgent need for prospective African CA 19-9 calibration.
- **Empirical genetic co-elevation under real LD:** Personalized CEA & CA 19-9 genetic shifts correlate at **`r = +0.48` (EUR), `+0.50` (EAS), `+0.58` (AFR), `+0.40` (AMR), `+0.58` (SAS)** among CA 19-9 producers.

![Validation on 2,504 real phased 1000 Genomes humans](./figures/fig6_1000g_real_genomes_validation.png)

### 5. Visualizing How Germline DNA Moves Healthy Baselines Into the Red Zone & Multi-Biomarker Expansion (v0.3)
`FUT2` non-secretor status pushes **both** CEA and CA 19-9 upward together (same-sign pleiotropy), whereas `FUT3/FUT6` (`rs708686-T`) pushes CEA up while lowering CA 19-9 (opposite-sign pleiotropy), and common/low-frequency European `CEACAM5` *cis*-pQTLs (`rs9621-A` `+0.71 SD` at `4.26%` EUR; `rs41309437-A` at `1.02%` EUR) shift CEA dramatically on their own. In **v0.3**, `glycoref` also extends to the full deCODE 6-biomarker panel (**`AFP`**, **`CA 125`**, **`CA 15-3`**, **`ALP`**) plus an **`AMY1` copy-number constitutional serum amylase** estimator.

![Joint healthy reference contours](./figures/fig2_joint_bivariate_contours.png)

![Pleiotropy pathway map](./figures/fig4_pleiotropy_pathway_map.png)

---

## Summary Table Across All 5 Global Superpopulations (`v0.2`, `rho_resid = 0.15`, N = 100,000/group)

| Ancestry | `FUT3-null` (%) | `FUT-high` (%) | Minimal EUR-Tag Misclass (%) | Standard Dual FP (%) | Naive Indep. Dual FP (%) | `FUT-high` Dual FP (%) | GlycoRef Dual FP (%) | Dual FP Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EUR** | 7.68% | 17.93% | 14.39% | 0.491% | 0.249% | 2.303% | 0.025% | **-94.9%** |
| **EAS** | 10.22% | 18.58% | **60.17%** | 0.555% | 0.246% | 2.524% | 0.025% | **-95.5%** |
| **AFR** | **19.62%** | **21.37%** | **48.15%** | 0.579% | 0.279% | 2.354% | 0.034% | **-94.1%** |
| **AMR** | 16.53% | 10.09% | 42.97% | 0.327% | 0.158% | 2.409% | 0.026% | **-92.0%** |
| **SAS** | 14.04% | **15.64%** *(was 7.1% w/o se³⁰²!)* | **44.71%** | 0.521% | 0.217% | 2.787% | 0.025% | **-95.2%** |

---

## Key Bioinformatics Safeguards Built Into GlycoRef

1. **Haplotype-Aware `FUT3` Calling (No Cis Double-Counting):** Resolves cis-linked `le²` (`rs812936`+`rs778986`), `le_59_508`, `le_59_1067`, and African cis-aware `rs28362463` cleanly for both phased (`|`) and unphased (`/`) genotypes.
2. **Single-Exon Truncating LoF Capture:** Explicitly captures single-exon `FUT2` & `FUT3` stop-gained/frameshift alleles (marked `LC`/`END_TRUNC` by LOFTEE in gnomAD v4.1) so WGS scans don't silently drop real null alleles.
3. **Palindromic SNP Strand Audit:** Verified `rs1047781` (`A/T`) allele direction across independent East Asian GWAS (`GCST90429169`) and clinical cohorts (`Dbouk 2023`).
4. **100% Local-First Privacy:** Both the Python CLI and the browser explorer execute entirely locally on your device—zero DNA files ever upload anywhere.

---

## Quick Start

### 1. Interactive Browser Explorer (Live Online or Offline — 100% Client-Side)
- **Live tool:** https://estevecastells.github.io/science/glycoref/
- **Offline copy:** Open [`web/index.html`](./web/index.html) directly in any browser—toggle DNA flags, test presets, or drop a local 23andMe/Ancestry `.txt` or GRCh38 `.vcf` file privately on your own machine.

### 2. Python CLI & Reproducibility
```bash
cd 01-glycoref
uv sync --extra dev

# Run automated replication & verification suite (9 tests)
.venv/bin/pytest -v

# Score a local 30x WGS VCF (checks common haplotypes + 888 rare gnomAD v4.1 coding variants!)
.venv/bin/glycoref score --vcf my_genome_grch38.vcf.gz --ancestry EUR --cea 5.5 --ca199 65

# v0.3: Score secondary deCODE biomarkers (AFP, CA125, CA15_3, ALP) or AMY1 amylase copy number
.venv/bin/glycoref panel --marker CA15_3 --snp rs760077=A/A --observed 35
.venv/bin/glycoref amylase --amy1-cn 12 --observed 125

# Regenerate the v0.2 rare catalog, 500k simulation, 2,504 real-genome validation, and all 6 figures
.venv/bin/python scripts/build_v02_rare_catalog.py
.venv/bin/python scripts/run_discovery_analysis.py
.venv/bin/python scripts/validate_1000g_real_genomes.py
```

---

## Primary Data Provenance
- **Dbouk M, Abe T, Goggins M, et al.** *Clinical Cancer Research* (2023) — 4-group `FUT2`/`FUT3` clinical CA 19-9 upper limits (`3.0`, `34.9`, `41.8`, `89.2 U/mL`).
- **Ólafsson S, et al.** *Cancer Epidemiol Biomarkers Prev* (2020; PMID 31666285; `GCST009650`, `GCST009648`) — Icelandic clinical CEA (N=22,309) & CA 19-9 (N=9,945) GWAS.
- **EMBL-EBI GWAS Catalog v2** — `EFO_0005760` (CEA), `EFO_0010584` (CA 19-9), `OBA_2051089` (`CEACAM5` UKB-PPP `GCST90468696` N=47,745 & `GCST90860080` N=49,718; Korean `GCST90662869` N=153,950).
- **gnomAD v4.1 (807,162 exomes & genomes)** — Coding/pLoF/damaging missense variant tables across `FUT2`, `FUT3`, `CEACAM5`, `ASGR1` (`data/raw/gnomad_v4_coding_variants.json`).
- **Ensembl REST API / 1000 Genomes Phase 3** — GRCh38 coordinates, genomic `+` strand alleles, and 5-superpopulation allele frequencies (`data/raw/ensembl_core_variants.json`).
