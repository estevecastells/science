# GlycoRef: Joint Genotype-Adjusted Reference Ranges for CEA & CA 19-9

**Project Goal:** Build an open-source, multi-ancestry computational genomics framework and local-first clinical research tool that models the **joint pleiotropic genetic baseline** of serum tumor biomarkers—starting with **CEA (`CEACAM5`)** and **CA 19-9 (sialyl-Lewis a)**—using public GWAS, pQTL, and population genetics data.

> **Clinical Safety Principle:** This project is an open-science research and statistical modeling tool. Genotype-adjusted reference ranges quantify expected *healthy baseline variation*; they **never** diagnose or rule out malignancy and **never** replace clinically indicated imaging, endoscopy, or serial biomarker follow-up.

---

## 1. The Scientific Gap & Novelty

Clinicians routinely interpret serum **CEA** (standard cutoff `≤ 3–5 ng/mL` in non-smokers) and **CA 19-9** (standard cutoff `≤ 36 U/mL`) using one-size-fits-all population cutoffs and implicitly treat two elevated markers as independent warning signals.

Large-scale human genetics proves both assumptions break down:
- **Dbouk, Abe, Goggins et al. (*Clin Cancer Res*, 2023)** showed that `FUT2` × `FUT3` genotyping splits healthy CA 19-9 upper limits (99th percentile) across a **30-fold span**: `FUT3-null` (**3.0 U/mL**), `FUT-low` (**34.9 U/mL**), `FUT-intermediate` (**41.8 U/mL**), and `FUT-high` (**89.2 U/mL**), lifting specificity from **91.4% → 98.9%** and AUC from **0.84 → 0.92**.
- **Ólafsson et al. (*CEBP*, 2020; deCODE)** and **He et al. (*Gut*, 2014)** demonstrated that common and rare germline variants explain **11.9%+ of CEA variance** and **up to 42% across blood tumor markers**, driven heavily by **pleiotropic glycosylation and hepatic-clearance loci**:
  - `FUT2` (secretor status; EUR `rs601338`, EAS `rs1047781`)
  - `FUT3` / `FUT6` / `FUT5` cluster on chr19p13.3 (`rs28362459`, `rs3745635`, `rs778986`, `rs812936`, `rs708686`, `rs3760775`)
  - `ABO` blood group locus (`rs8176719`, `rs8176746`, `rs8176747`, `rs505922`, `rs8176749`)
  - `ASGR1` (hepatic Ashwell–Morell asialoglycoprotein clearance receptor)
  - `CEACAM5` (*cis*-pQTLs for CEA)

### What Is Missing Today (Our Contribution)
1. **Joint Bivariate Modeling `(CEA, CA 19-9) | Genotype`:** Prior papers adjust CA 19-9 or CEA marginally. Because `FUT2`, `FUT3/FUT6`, `ABO`, and `ASGR1` are **pleiotropic**, healthy individuals carrying shared alleles have correlated elevations in *both* biomarkers simultaneously. Quantifying the joint healthy distribution shows how badly the naive independence assumption inflates false-positive alarms.
2. **Multi-Ancestry Haplotype Calling:** European and East Asian cohorts rely on completely different causal `FUT2` and `FUT3` alleles. A unified caller handling `EUR`, `EAS`, `AFR`, `AMR`, and `SAS` alleles—plus LD across the chr19 `FUT3–FUT6–FUT5` cluster—is needed for global equity.
3. **Rare Variant & AlphaMissense / Structural Layer:** Incorporating rare loss-of-function and deleterious missense variants in `FUT2`, `FUT3`, `ASGR1`, and `CEACAM5` (which SNP microarrays miss, but 30x WGS captures).
4. **Open, Local-First Tooling:** No open-source, VCF/23andMe-ready, privacy-preserving package + offline browser calculator currently exists to run genotype-adjusted joint biomarker baselines locally.

---

## 2. Open Public Datasets (Zero Private Data Required to Start)

| Source | Content | Use in GlycoRef |
|---|---|---|
| **EMBL-EBI GWAS Catalog (REST API v2)** | Curated GWAS associations & summary statistics for CEA (`serum carcinoembryonic antigen measurement`) and CA 19-9 (`cancer antigen 19.9 measurement`) | Harmonized multi-study effect sizes ($\beta$, SE, EAF, ancestry) |
| **Landmark Published Studies** | Dbouk et al. (2023), Abe et al. (2020), Ólafsson et al. (2020), He et al. (2014), UKB-PPP (`CEACAM5` Olink pQTLs) | Clinical unit calibration (ng/mL & U/mL), 4-group FUT cutoffs, variance-explained benchmarks |
| **gnomAD v4 / 1000 Genomes** | Multi-ancestry allele frequencies, haplotype LD matrices (chr19 `FUT3/FUT6` & `FUT2`), rare LoF/missense annotations | Population-level simulation of joint false-positive & false-negative rates across 5 ancestries |
| **ClinVar / AlphaMissense** | Predicted pathogenicity/functional impact of rare missense variants in `FUT2`, `FUT3`, `ASGR1`, `CEACAM5` | Extending beyond common GWAS tag SNPs to WGS rare variants |

---

## 3. Execution Roadmap

### Phase 1 — Literature & Open Data Harvest
- Query GWAS Catalog v2 API for all CEA and CA 19-9 studies and pull harmonized association tables.
- Curate a versioned, fully cited `variants_catalog.yaml` with GRCh38 + GRCh37 coordinates, rsIDs, functional annotations, effect alleles, and study-specific $\beta$ estimates (in SD and log-concentration units) for `FUT2`, `FUT3`, `FUT6`, `ABO`, `ASGR1`, `CEACAM5`, and secondary loci.
- Cross-check all effect directions and allele strands (especially palindromic SNPs) against dbSNP/Ensembl.

### Phase 2 — Diplotype Caller & Statistical Engine (`src/glycoref/`)
- **Genotype/VCF Parser:** Support local parsing of standard `.vcf` / `.vcf.gz` (WGS/WES), consumer raw genotype files (23andMe/Ancestry), and manual rsID entry—100% offline.
- **Functional Diplotype Caller:**
  - `FUT2` secretor status (`Se/Se`, `Se/se`, `se/se`) across multi-ancestry null/hypomorphic alleles (`rs601338`, `rs1047781`, `rs602662`, rare LoF).
  - `FUT3` Lewis enzyme activity (`Le/Le`, `Le/le`, `le/le`) with phase-aware compound heterozygosity handling (`rs28362459`, `rs3745635`, `rs778986`, `rs812936`, `rs3894326`, rare LoF).
  - `ABO` blood group inference (`O`, `A1`, `A2`, `B`, `AB`) from `rs8176719`, `rs8176746`, `rs8176747`, `rs1053878`.
  - `ASGR1` & `CEACAM5` common + rare functional burden scoring.
- **Joint Bivariate Reference Model:**
  - Combine functional `FUT2`×`FUT3` stratification (calibrated to Dbouk et al. 2023) with additive log-scale polygenic shifts (`ABO`, `ASGR1`, `FUT6`, `CEACAM5`, smoking status covariate).
  - Model the bivariate healthy distribution $\log(\text{CEA}, \text{CA 19-9}) \mid G \sim \mathcal{N}(\boldsymbol{\mu}(G), \boldsymbol{\Sigma})$ including shared genetic covariance and residual environmental correlation.
  - Output personalized 95th/99th reference intervals, marginal z-scores, joint percentile / Mahalanobis distance, and transparent uncertainty bounds.

### Phase 3 — Global Population Discovery Analysis (Preprint-Grade Research)
- Simulate realistic multi-ancestry diploid cohorts using 1000 Genomes / gnomAD haplotype frequencies (`EUR`, `EAS`, `AFR`, `AMR`, `SAS`).
- Quantify:
  1. How often healthy individuals exceed *both* standard cutoffs (`CEA > 3` and `CA 19-9 > 36`) purely from inherited genetics, stratified by ancestry.
  2. How much false-positive rate drops—and `FUT3-null` false-negative rate improves—under joint genotype-adjusted cutoffs vs. standard cutoffs.
  3. Sensitivity analysis for unphased vs. phased genotypes, assay-platform scaling, and heterophile interference.

### Phase 4 — Local-First Web Calculator & Personal WGS Readiness
- Build a zero-backend, privacy-first browser interface (runs locally; genome files never upload anywhere).
- Package reproducible CLI (`glycoref score --vcf sample.vcf.gz --cea 5.5 --ca199 65`), test suite, documentation, and preprint draft.
- Optional expansion track: `AMY1` copy-number / serum amylase baseline modeling & secondary markers (`AFP`, `CA 125`, `CA 15-3`).

---

## 4. Verification & Scientific Rigor Standards
- **Exact Replication Check:** Must reproduce Dbouk et al. (2023) 4-group CA 19-9 classifications and published variance-explained benchmarks (`~11.9%` CEA from Ólafsson et al. 2020; CA 19-9 variance from `FUT2`/`FUT3`).
- **Negative Controls:** Confirm that benign genetic scores do *not* inflate cancer-risk predictions inappropriately, and test calibration under synthetic null and true-elevation scenarios.
- **Strand & Build Safety:** Automated unit tests verifying GRCh37/GRCh38 coordinate mapping, allele flipping, and missing-genotype uncertainty propagation.
