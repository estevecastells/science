# Pleiotropic Germline Genetics, Ancestral Blind Spots, and Joint Reference Ranges for Serum CEA and CA 19-9 Across Global Populations

**Authors:** Esteve Castells (with AI computational research assistance, Open Science Lab)  
**Repository & Code:** https://github.com/estevecastells/science/tree/main/01-glycoref  
**Interactive Offline Tool:** https://estevecastells.github.io/science/glycoref/  
**Status:** Working Preprint Draft (Open for Community Review & Replication — Research Use Only)

---

## Abstract

**Background:** Serum carcinoembryonic antigen (CEA) and carbohydrate antigen 19-9 (CA 19-9) are routinely interpreted using uniform population thresholds (e.g., CEA ≤ 3.0 ng/mL in non-smokers; CA 19-9 ≤ 36.0 U/mL). Although prior studies established genotype-stratified cutoffs for CA 19-9 based on *FUT2* and *FUT3* (Dbouk et al., 2023) and mapped genome-wide determinants of individual tumor biomarkers (Ólafsson et al., 2020; He et al., 2014), two clinical and equity gaps remain unquantified: (1) how pleiotropic glycosylation and hepatic-clearance loci (*FUT2*, *FUT3/FUT6*, *ABO*, *ASGR1*, *ST3GAL4*, *B3GALT5*, *CEACAM5*) distort the **joint** false-positive rate when both CEA and CA 19-9 are measured together, and (2) the global misclassification burden caused by ancestry-specific and rare coding variants omitted from common SNP panels.

**Methods:** We integrated live association summary data across 14 EMBL-EBI GWAS Catalog studies (>250,000 individuals), curated 3,099 coding variants across 807,162 exomes/genomes in gnomAD v4.1 (*FUT2*, *FUT3*, *CEACAM5*, *ASGR1*), and constructed a haplotype-aware, multi-ancestry bivariate log-normal reference engine (**GlycoRef**). We simulated 500,000 healthy non-smoking diploid adults (100,000 per 1000 Genomes superpopulation: EUR, EAS, AFR, AMR, SAS) under both residual correlation $\rho = 0.15$ and pure-genetics ($\rho = 0.00$) sensitivity models, and empirically validated haplotype linkage disequilibrium, ancestry misclassification, and genetic correlation directly across all **2,504 real phased human genomes** (5,008 chromosomes) of the 1000 Genomes Project Phase 3.

**Results:** Under standard uniform thresholds, 0.49%–0.58% of healthy EUR, EAS, AFR, and SAS adults simultaneously exceed both CEA > 3.0 ng/mL and CA 19-9 > 36.0 U/mL—**2.0×–2.4× higher** than naive clinical independence predicts (and 1.39×–1.53× higher even at $\rho = 0.00$). Inside healthy *FUT-high* carriers (15.6%–21.4% of EUR/EAS/SAS/AFR adults), 2.3%–2.8% trigger both alarms simultaneously (6.2×–11.2× above naive independence at $\rho = 0.00$), rising to 3.2%–4.2% when paired with top-decile CEA polygenic scores. Joint genotype-adjusted 99th-percentile limits reduce dual false positives by **92.0%–95.5%** across all five ancestries. Across 807,162 gnomAD v4.1 exomes/genomes and 2,504 real phased genomes, we identified three major global genotyping traps: (i) standard 2-SNP *FUT2* panels (`rs601338` + `rs1047781`) miss **57.8% (63/109) of real South Asian *FUT-high* adults** due to the mutually exclusive South Asian *se³⁰²* allele (`rs200157007`, gnomAD SAS AF = 13.66%, 0/179 cis with `rs601338`); (ii) naive unphased SNP-counting across cis-linked *FUT3* variants (`rs812936`/`rs778986` 100.0% cis on 559/559 chromosomes) misclassifies **29.0% of real Europeans** as false *FUT3-null*; and (iii) African *FUT3* `c.484G>A` (`rs28362463`, PolyPhen = 1.0) resides on **243/243 (100%) independent African chromosomes** without `59G`, `508A`, or `202C`, warranting prospective African clinical calibration.

**Conclusions:** Interpreting CEA and CA 19-9 jointly without multi-ancestry genetic context systematically inflates dual-marker false alarms in healthy individuals while misclassifying large fractions of South Asian, East Asian, and African populations. We release GlycoRef as an open-source, 100% local-first Python CLI and browser explorer to facilitate reproducible research and multi-ancestry clinical validation.

---

## 1. Introduction

Serum tumor biomarkers such as carcinoembryonic antigen (CEA; encoded by *CEACAM5*) and carbohydrate antigen 19-9 (CA 19-9; the sialyl-Lewis a carbohydrate epitope) are among the most frequently ordered assays in gastrointestinal medicine and oncology. In routine practice, laboratories report uniform population reference intervals—typically ≤ 3.0 ng/mL for CEA in non-smokers and ≤ 36.0 U/mL for CA 19-9—and clinicians naturally view simultaneous elevation of both markers as two independent warning signals multiplying clinical suspicion.

Large-scale human genetics demonstrates that substantial inter-individual variation in healthy baseline concentrations is constitutional rather than pathological. For CA 19-9, biosynthesis depends directly on the Lewis $\alpha$-(1,3/4)-fucosyltransferase (*FUT3*) and competes for Type-1 glycan precursors with the secretor $\alpha$-(1,2)-fucosyltransferase (*FUT2*). Dbouk, Abe, Goggins et al. (*Clin Cancer Res*, 2023) established four functional *FUT2* × *FUT3* clinical groups whose healthy 99th-percentile CA 19-9 upper limits span nearly 30-fold: *FUT3-null* (3.0 U/mL), *FUT-low* (34.9 U/mL), *FUT-intermediate* (41.8 U/mL), and *FUT-high* (89.2 U/mL), improving pancreatic cancer diagnostic specificity from 91.4% to 98.9% (AUC 0.84 to 0.92). Concurrently, genome-wide association studies (GWAS) in Icelandic (Ólafsson et al., *CEBP* 2020), Chinese (He et al., *Gut* 2014), Korean (Jee et al., `GCST90662869`, N = 153,950), and European UK Biobank (`GCST90468696` / `GCST90860080`, N ≈ 48,000–50,000) cohorts revealed that *FUT2*, *FUT3/FUT6*, *ABO*, *CEACAM5* cis-pQTLs (`rs9621`, `rs41309437`), sialyltransferases (*ST3GAL4*, *ST6GAL1*), Type-1 chain synthases (*B3GALT5*, *B3GNT3*), and the hepatic asialoglycoprotein clearance receptor (*ASGR1*) explain >10–12% of CEA variance and >40% of CA 19-9 variance.

Despite these advances, three practical barriers hinder translation:
1. **Marginal rather than joint modeling:** Prior studies evaluate CA 19-9 or CEA individually, leaving clinicians without quantitative expectations for healthy *co-elevation* driven by pleiotropic *FUT2* and glycan-clearance loci.
2. **Global ancestry blind spots and rare coding alleles:** Non-European populations harbor distinct loss-of-function mutations in *FUT2* and *FUT3* (including single-exon truncating variants systematically down-weighted as low-confidence by standard LOFTEE filters).
3. **Lack of open, privacy-preserving tooling:** No open-source, multi-ancestry, VCF-ready computational framework currently implements haplotype-safe *FUT2*/*FUT3* calling alongside joint (CEA, CA 19-9) bivariate reference modeling.

---

## 2. Methods

### 2.1 Public Data Provenance & Variant Curation
All genetic parameters were retrieved programmatically from public repositories with full raw JSON snapshots preserved in `data/raw/`:
- **EMBL-EBI GWAS Catalog REST API v2:** Traits `EFO_0005760` (CEA; 6 studies, 52 associations), `EFO_0010584` (CA 19-9; 3 studies, 6 associations), `OBA_2051089` (plasma CEACAM5; 5 studies, 112 associations), plus the complete 6-biomarker deCODE panel (`GCST009647`–`GCST009652`). Palindromic SNPs (notably East Asian *FUT2* `rs1047781` A/T) were strand-audited across independent GWAS (`GCST90429169`) and Dbouk et al. (2023). Low-frequency UKB-PPP Olink *CEACAM5* pQTL betas (`rs41309437`, `rs200489612`) were conservatively rescaled by the empirical clinical-to-Olink ratio observed at `rs9621` ($0.710 / 0.955 = 0.743$).
- **gnomAD v4.1 (807,162 exomes and genomes):** Queried via the Broad Institute GraphQL API for all coding and splice variants across *FUT2* (598 variants), *FUT3* (858), *CEACAM5* (1,100), and *ASGR1* (543). Because *FUT2* and *FUT3* are single-coding-exon genes where LOFTEE annotates genuine stop-gained and frameshift mutations as low-confidence (`LC` / `END_TRUNC`), we explicitly captured all coding truncating consequences (`stop_gained`, `frameshift_variant`, `start_lost`, canonical splice) plus high-confidence damaging missense variants (`REVEL >= 0.70` or `CADD >= 22` and `PolyPhen >= 0.90`), yielding 888 curated rare coding variants for whole-genome VCF scanning (`data/curated/rare_variants_v02.json`).
- **1000 Genomes Project Phase 3:** Individual-level phased diploid genotypes for all 2,504 real human participants (5,008 chromosomes across 26 subpopulations: EUR n=503, EAS n=504, AFR n=661, AMR n=347, SAS n=489) were retrieved across 24 core loci via the Ensembl REST API (`?genotypes=1`) alongside the official IGSR sample panel.

### 2.2 Haplotype-Aware *FUT2* and *FUT3* Diplotype Calling
- ***FUT2* (chr19q13.33, + strand):** Evaluates `rs601338-A` (*se⁴²⁸*, EUR/AFR/AMR/SAS; or `r² ≈ 1` proxy `rs492602-G`), `rs1047781-T` (*se³⁸⁵*, EAS), `rs200157007-T` (*se³⁰²*, SAS AF = 13.66%), ancestry-specific truncating nulls (`rs1799761` AFR frameshift 1.55%, `rs144566043` AFR stop-gain 0.65%, `rs1800030` & `rs1800028` EAS stop-gains 1.09% combined), and any rare WGS truncating *FUT2* variant.
- ***FUT3* (chr19p13.3, - strand; GRCh38 + strand alleles):** Resolves mutually exclusive null lineages without cis double-counting: `le_202_314` (`max(rs812936-G, rs778986-A)` rather than sum), `le_59_508` (`rs3745635-T`), and `le_59_1067` (`rs3894326-T`), using `rs28362459-C` (`59G`) only as a fallback when downstream alleles are absent, and explicitly flagging phase ambiguity for unphased double heterozygotes across distinct lineages. Functional *FUT2* × *FUT3* groups replicate Dbouk et al. (2023) exactly.

### 2.3 Joint Bivariate Healthy Reference Model
Conditioned on germline genotype $G$ and smoking status $S$:
$$\begin{pmatrix} \ln \text{CEA} \\ \ln \text{CA 19-9} \end{pmatrix} \Big|\, G, S \sim \mathcal{N}\!\left(\begin{pmatrix} \mu_{\text{CEA}}(G, S) \\ \mu_{\text{CA 19-9}}(G) \end{pmatrix},\ \begin{pmatrix} \sigma_{\text{CEA},\text{resid}}^2 & \rho_{\text{resid}}\sigma_{\text{CEA},\text{resid}}\sigma_{\text{CA}} \\ \rho_{\text{resid}}\sigma_{\text{CEA},\text{resid}}\sigma_{\text{CA}} & \sigma_{\text{CA}}^2 \end{pmatrix}\right)$$
where $\mu_{\text{CEA}}(G, S)$ combines ancestry-centered additive SD shifts across *FUT2* non-secretor copies, *CEACAM5* (`rs9621`, `rs41309437`, `rs12985771`, `rs59654817`, `rs7247317`), *CEACAM6* (`rs770162662`), *ABO* (`rs2519093`, `rs10901252`), *FUT3/FUT6* (`rs708686`), *FAM3B* (`rs441810`), *B3GALT5* (`rs2837113`), *ST3GAL4* (`rs11220477`), *ASGR1/DLG4* (`rs55714927`, `rs200489612`), and *LINC01505* (`rs7041150`), calibrated to a healthy non-smoker baseline median of 1.35 ng/mL ($\sigma_{\text{total}} = 0.50$, smoking shift $+0.65$ SD), with residual variance tightened by $\sqrt{1 - R^2_G}$. $\mu_{\text{CA 19-9}}(G)$ is directly anchored to Dbouk et al. (2023) 99th-percentile upper limits (3.0, 34.9, 41.8, and 89.2 U/mL) plus the independent *B3GNT3* (`rs34262244`) modifier.

### 2.4 Population Simulation & Real-Genome Validation
We simulated 100,000 healthy non-smoking diploid adults per superpopulation (N = 500,000 total; fixed seed `20261126`) at both $\rho_{\text{resid}} = 0.15$ and $\rho_{\text{resid}} = 0.00$ (pure genetic pleiotropy sensitivity check), modeling chr19p13.3 linkage between `rs708686-T` and *FUT3* null haplotypes. Independently, we ran `GlycoRefModel` directly on all 2,504 real phased 1000 Genomes Phase 3 individuals to measure empirical cis-LD, trans-exclusivity, ancestry misclassification, and genetic correlation under real linkage disequilibrium.

---

## 3. Results

### 3.1 Pleiotropic Co-Elevation Inflates Dual False Alarms (N = 500,000)
Across 500,000 simulated healthy non-smoking adults ($\rho_{\text{resid}} = 0.15$), simultaneous false positives exceeding standard thresholds (`CEA > 3.0 ng/mL` AND `CA 19-9 > 36.0 U/mL`) occurred in **0.491% (EUR), 0.555% (EAS), 0.579% (AFR), 0.327% (AMR), and 0.521% (SAS)**—consistently **2.0×–2.4× higher** than naive independent-marker expectations (`0.158%–0.279%`). Even under strict zero residual correlation ($\rho_{\text{resid}} = 0.00$), pure shared genetics inflated population-wide dual false positives **1.39×–1.53×**.

Within healthy *FUT-high* carriers (`se/se` + functional *FUT3*), standard cutoffs triggered dual false alarms in **2.30%–2.79%** of healthy adults (**6.2×–11.2×** above naive independence even at $\rho = 0.00$), climbing to **3.17%–4.19%** among *FUT-high* individuals in the top decile of CEA polygenic score (Figures 2–3). Personalized 99th-percentile cutoffs reduced dual false alarms by **92.0%–95.5%** across all five superpopulations (`0.025%–0.034%`).

### 3.2 gnomAD v4.1 (807,162 Exomes/Genomes) Exposes the South Asian *FUT2 se³⁰²* Blind Spot
Scanning 3,099 coding variants in gnomAD v4.1 revealed that *FUT2* `rs200157007` (`p.Pro112Leu`, *se³⁰²*, `REVEL = 0.734`) reaches **13.66% allele frequency in South Asians** (versus 0.01% in Europeans). Omitting `rs200157007` caused standard 2-SNP *FUT2* panels (`rs601338` + `rs1047781`) to underestimate South Asian *FUT-high* prevalence by more than half (7.3% vs. 15.8% simulated; **53.8% missed**; Figure 5). Furthermore, 78 *FUT2* and 90 *FUT3* coding truncating variants—including African frameshift `rs1799761` (1.55% AFR) and stop-gain `rs144566043` (0.65% AFR), plus East Asian stop-gains `rs1800030` (0.62% EAS) and `rs1800028` (0.47% EAS)—were labeled `LC` (`END_TRUNC`) by LOFTEE due to single-exon gene architecture. Across *CEACAM5* and *ASGR1*, we cataloged 114 and 82 truncating variants respectively (carrier frequencies 0.06%–0.28% and 0.02%–0.15%), alongside low-frequency UK Biobank *CEACAM5* pQTLs (`rs41309437` EUR AF = 1.02%; `rs200489612` *ASGR1/DLG4* locus EUR AF = 0.48%).

### 3.3 Empirical Validation on 2,504 Real Phased Human Genomes (1000 Genomes Phase 3)
Auditing 5,008 real phased human chromosomes directly confirmed every core modeling assumption and uncovered an additional African *FUT3* haplotype observation (Figure 6):
1. **Strict *FUT3* cis-linkage & naive-calling bug:** `314T` (`rs778986-A`) sat in cis with `202C` (`rs812936-G`) on **559/559 (100.0%)** real chromosomes; `508A` sat with `59G` on **99.1%** and `1067A` with `59G` on **97.7%**. A naive unphased SNP-counting script falsely labeled **29.0% of real Europeans** (146/503), 19.0% of AMR, 16.2% of SAS, and 10.3% of AFR individuals as *FUT3-null*.
2. **Real South Asian *se³⁰²* trans-exclusivity:** `rs200157007-T` (*se³⁰²*) showed **0/179 cis co-occurrence** with `rs601338-A` (*se⁴²⁸*) in real South Asian chromosomes. Including `rs200157007` reclassified **63 of 489 real South Asian individuals** from Secretor to *FUT-high* (`9.41%` → **`22.29%`**), proving directly on real DNA that **57.8% (63/109) of real South Asian *FUT-high* adults** are missed by 2-SNP *FUT2* panels.
3. **Independent African *FUT3* `c.484G>A` (`rs28362463`) lineage:** Contrary to informal assumptions that `484G>A` (`p.Asp162Asn`, PolyPhen = 1.0) rides predominantly on `59G`/`508A`, **243/243 (100.0%)** real 1000G African chromosomes carrying `rs28362463-T` (AF = 18.4% in AFR) lacked `59G`, `508A`, `202C`, `314T`, and `1067A`—constituting an independent African haplotype linked to the classic *le*⁴⁸⁴,⁶⁶⁷,⁸⁰⁸ lineage.
4. **Empirical genetic co-elevation under real LD:** Among CA 19-9 producers across all 2,504 real genomes, personalized genetic CEA and CA 19-9 shifts correlated strongly (`r = +0.480` EUR, `+0.503` EAS, `+0.580` AFR, `+0.402` AMR, `+0.577` SAS). In the Iberian Spanish (`IBS`, n = 107) subpopulation, 19.6% were *FUT-high*, 7.5% *FUT3-null*, and individual healthy personalized 99th-percentile CEA ceilings reached up to 7.23 ng/mL (9.27 ng/mL across EUR).

---

## 4. Discussion & Limitations

Our results demonstrate that treating CEA and CA 19-9 as independent uniform-cutoff biomarkers creates preventable clinical friction—particularly for the ~16%–22% of healthy adults across Europe, Asia, and Africa who are *FUT2* non-secretors with functional *FUT3*. Equally important, genomic medicine risks worsening health disparities if clinical panels omit continental null alleles (*se³⁸⁵* in East Asia, *se³⁰²* in South Asia, frameshift `rs1799761` and `484G>A` in Africa) or apply naive LOFTEE/unphased filtering rules.

**Key limitations and clinical guardrails:**
1. *Baseline modeling vs. cancer diagnostics:* Our 500,000-person simulation evaluates healthy specificity and false-positive rates rather than prospective sensitivity in malignancy cohorts. Genotype-adjusted ceilings must **never** be used to rule out cancer or defer indicated endoscopy, cross-sectional imaging, heterophile-antibody blocking assays, or serial marker monitoring.
2. *Platform calibration:* Several secondary CEA pQTLs originate from Olink proximity-extension assays (UKB-PPP); although we conservatively rescaled Olink betas using the clinical-to-Olink ratio at `rs9621`, direct calibration on clinical chemiluminescent immunoassays (Roche Elecsys, Abbott Architect, Siemens) across multi-ethnic clinical biobanks is needed.
3. *Prospective calibration of South Asian `rs200157007` and African `rs28362463`:* While functional enzymology and gnomAD/1000G genetics strongly support non-secretor and Lewis-impairing effects, prospective serum CA 19-9 / CEA cohorts in South Asian and African populations are required to verify exact clinical 99th-percentile limits.

---

## 5. Data & Code Availability
All raw API provenance snapshots (EMBL-EBI GWAS Catalog v2, Ensembl 1000 Genomes Phase 3, gnomAD v4.1), curated YAML/JSON catalogs, simulation/validation scripts, automated verification tests, and the zero-backend browser explorer are openly available under the MIT License at https://github.com/estevecastells/science/tree/main/01-glycoref.

## References
1. Dbouk M, Abe T, Goggins M, et al. Personalized CA19-9 reference ranges based on *FUT2* and *FUT3* genotyping improve pancreatic cancer screening specificity. *Clinical Cancer Research* (2023).
2. Ólafsson S, et al. Common and rare sequence variants influencing tumor biomarkers in blood. *Cancer Epidemiology, Biomarkers & Prevention* (2020); PMID 31666285 (`GCST009647`–`GCST009652`).
3. He M, et al. A genome-wide association study of genetic loci that influence tumour biomarkers cancer antigen 19-9, carcinoembryonic antigen and α-fetoprotein and their associations with cancer risk. *Gut* (2014).
4. Sun BB, et al. Plasma proteomic associations with genetics and health in the UK Biobank. *Nature* (2023); GWAS Catalog `OBA_2051089` (`GCST90468696`, `GCST90860080`).
5. Jee YH, et al. Genome-wide association study of serum carcinoembryonic antigen levels in 153,950 Korean individuals. GWAS Catalog `GCST90662869` (PMID 40436827).
6. Chen S, et al. A genomic mutational constraint map using variation in 76,156 human genomes (gnomAD v4). *Nature* (2024).
7. The 1000 Genomes Project Consortium. A global reference for human genetic variation. *Nature* (2015).
