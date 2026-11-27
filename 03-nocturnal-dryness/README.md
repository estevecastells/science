# Investigation 03 — Euhydrated Nocturnal Dry Mouth & Thirst–Hydration Dissociation

> **Live Interactive Physics Simulator & Private N-of-1 Debugger:** https://estevecastells.github.io/science/nocturnal-dryness/  
> *(Runs 100% locally in browser memory / `localStorage` — zero servers, zero data uploaded.)*

> **Research & Educational Use Only:** This project models local oral-mucosa evaporation physics, public receptor pharmacology (ChEMBL), and normal human tissue expression (GTEx v2). It is **not** medical advice and never replaces evaluation by a physician or sleep specialist (especially if waking dry mouth co-occurs with loud snoring, gasping, or daytime fatigue). Never change prescribed medications on your own.

---

## The Core Question

Why do **fully hydrated** people (normal plasma osmolality, zero systemic water deficit) repeatedly wake up with a bone-dry mouth or an urgent urge to drink at night—when drinking a full glass of water rarely stops it from returning an hour later?

## Key Quantitative Findings (Live ChEMBL v3 + GTEx v2 + Biophysical Modeling)

### 1. Circadian Saliva Shutdown Turns Mild Mouth Breathing Into a 20–45 Minute Desiccation Trap
- During sleep, resting salivary secretion drops ~90% (from ~`0.35 mL/min` awake down to ~`0.030 mL/min` asleep) so you do not choke or constantly swallow.
- Using psychrometric water-vapor physics (`34°C` oral mucosa vs. `21°C` bedroom air, `5.5 L/min` sleeping ventilation), **pure nasal breathing** pre-humidifies incoming air and keeps the oral film moist all night.
- In contrast, a dry winter bedroom (`30% RH`) paired with partial **mouth breathing (`75%`)** evaporates **`0.046 mL/min`**—outrunning nocturnal saliva and depleting the ~`0.70 mL` protective mucosal film in **`~43 minutes`** (or **`~22 minutes`** if an evening medication cuts resting saliva by 50%).
- Once the oral surface dries, trigeminal wetness/temperature sensors signal the brain's feedforward thirst circuit (`SFO`/`OVLT`; Zimmerman & Knight *Nature* 2016/2019; Gizowski & Bourque *Nature* 2016), triggering an **alarm that feels like thirst even when blood hydration is 100% normal**.

### 2. The Hidden "Nocturnal Dry-Mouth Tax": Not All 2nd-Generation Antihistamines Are Clean on `CHRM3`
Querying live **EMBL-EBI ChEMBL v3** human salivary muscarinic M3 receptor (`CHRM3`, `CHEMBL245`) bioactivities across 29 widely used evening OTC and prescription medications revealed a striking split *inside* modern 2nd-generation antihistamines and SSRIs:

| Molecule | Class | Live ChEMBL Human `CHRM3` Affinity | Interpretation |
|---|---|---:|---|
| **Oxybutynin** *(control)* | Bladder antimuscarinic | `1.3 nM` (`pChEMBL 8.89`) | Potent M3 salivary blocker (positive control) |
| **Promethazine** | 1st-gen H1 antihistamine | `4.15 nM` (`pChEMBL 8.38`) | Nearly matches bladder antimuscarinics |
| **Amitriptyline** | Tricyclic (evening sleep/pain) | `5.44 nM` (`pChEMBL 8.26`) | Very strong salivary M3 blockade |
| **Doxepin** | Tricyclic (sleep / urticaria) | `15.0 nM` (`pChEMBL 7.82`) | Strong salivary M3 blockade |
| **Paroxetine** | SSRI antidepressant | `38.0 nM` (`pChEMBL 7.42`) | **20× stronger** on `CHRM3` than fluoxetine (`762 nM`) & **290×** stronger than sertraline (`11,000 nM`) |
| **Desloratadine** | **2nd-gen H1 antihistamine** | **`95.0 nM` (`pChEMBL 7.02`)** | **2nd-gen surprise:** stronger on `CHRM3` than 1st-gen diphenhydramine—and **200×** stronger than parent loratadine (`19,000 nM`)! |
| **Diphenhydramine** | 1st-gen H1 (OTC sleep/allergy) | `137.0 nM` (`pChEMBL 6.86`) | Classic OTC dry-mouth culprit |
| **Ebastine** | **2nd-gen H1 antihistamine** | **`137.2 nM` (`pChEMBL 6.86`)** | **2nd-gen surprise:** matches diphenhydramine on `CHRM3` |
| **Cetirizine** | 2nd-gen H1 antihistamine | **`> 10,000 nM`** | Confirmed clean on human `CHRM3` |
| **Fexofenadine** | 2nd-gen H1 antihistamine | **`> 30,000 nM`** | Confirmed clean (`-20%` inhibition) |
| **Azelastine** | Intranasal H1 spray | **`> 30,000 nM`** | Confirmed clean (`Ki > 10,000 nM`) |
| **Melatonin / Famotidine / Trazodone** | Evening controls | **`> 10,000–30,000 nM`** | Confirmed clean on human `CHRM3` |

![ChEMBL CHRM3 Nocturnal Dry-Mouth Tax](./figures/fig1_chrm3_dry_mouth_tax.png)

### 3. The Unexpected Molecular Bridge Across All 3 Repository Investigations (Live GTEx v2)
Querying all 54 normal human tissues via the **GTEx Portal API v2** revealed that our first three investigations literally converge on the **Minor Salivary Gland**:
- **`FUT2`** (the central secretor gene from [`01-glycoref`](../01-glycoref)) has its **#1 highest expression in the entire human body in Minor Salivary Gland (`75.5 TPM`)**, right alongside the water-binding oral mucosal pellicle mucins **`MUC7` (`31,781 TPM`, #1 in body)** and **`MUC5B` (`668 TPM`, #1 in body)**!
- **`AQP5`** (`269 TPM` Minor Salivary Gland, `167 TPM` Skin) and **`CHRM3`** (`4.4 TPM` Salivary, `5.1 TPM` Brain Cortex) form the exact cholinergic fluid-transport pump shared between **salivary glands** (Investigation #03) and **eccrine sweat glands** ([`02-cholu`](../02-cholu)).

![Nocturnal Evaporation Phase Diagram and GTEx Tissue Bridge](./figures/fig2_evaporation_and_gtex_bridge.png)

---

## Reproducibility & Files

```bash
# 1. Fetch live ChEMBL human CHRM3/HRH1 drug panel
python 03-nocturnal-dryness/scripts/fetch_chrm3_chembl.py

# 2. Fetch live GTEx v2 54-tissue expression (via rate-limited GTEx wrapper)
python 03-nocturnal-dryness/scripts/fetch_gtex_shared_axis.py

# 3. Recompute biophysical evaporation scenarios and regenerate Figures 1 & 2
python 03-nocturnal-dryness/scripts/analyze_nocturnal_dryness.py
```

- Raw API snapshots: [`data/raw/chembl_chrm3_drug_panel.json`](./data/raw/chembl_chrm3_drug_panel.json), [`data/raw/gtex_exocrine_mucosal_expression.json`](./data/raw/gtex_exocrine_mucosal_expression.json)
- Curated outputs: [`data/curated/chrm3_dry_mouth_tax.csv`](./data/curated/chrm3_dry_mouth_tax.csv), [`data/curated/nocturnal_evaporation_scenarios.json`](./data/curated/nocturnal_evaporation_scenarios.json)
- Offline web simulator & N-of-1 logger: [`web/index.html`](./web/index.html) (deployed at [`docs/nocturnal-dryness/index.html`](../docs/nocturnal-dryness/index.html))

*Data provenance: EMBL-EBI ChEMBL v3 and GTEx Portal API v2 (please review GTEx Portal Terms of Use at https://gtexportal.org/home/license).*
