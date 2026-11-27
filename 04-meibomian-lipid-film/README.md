# Investigation 04 — Meibomian Lab: Eyelid Lipid Melting Physics, Tear Evaporation & MGD Target Network

> **Live Interactive Physics Simulator, Guided 10-Min Warm-Mask Timer & Private N-of-1 Tracker:** https://estevecastells.github.io/science/mgd/  
> *(Runs 100% locally in browser memory / `localStorage` — zero servers, zero data uploaded.)*

> **Research & Educational Use Only:** This investigation models eyelid heat transfer, tear-film evaporation physics, and public pharmacology/expression datasets (Open Targets Platform v4, EMBL-EBI ChEMBL v3, GTEx Portal v2). It is **not** medical advice and never replaces evaluation by an ophthalmologist or optometrist (ideally with infrared *meibography* imaging of the meibomian glands). Never press aggressively on the eyeball or apply scalding heat (&gt;45°C skin contact).

---

## The Core Question

**Meibomian Gland Dysfunction (MGD)** is the root cause of roughly 80%–86% of evaporative dry eye. Tiny holocrine oil glands inside the upper and lower eyelids secrete an ultra-thin lipid layer (**meibum**) over the tear film that cuts tear evaporation by 3×–5×. In MGD, altered lipid composition raises meibum's melting point from **`~32–34°C`** (liquid at body temperature) up to **`40–42°C+`** (toothpaste-like wax), while ductal hyperkeratinization physically seals the gland orifices.

We combined **first-principles eyelid bioheat PDE modeling**, **tear-evaporation psychrometrics**, and a **live Open Targets v4 + ChEMBL v3 + GTEx v2 18-gene audit** to answer three questions:
1. Why do quick hot washcloths routinely fail to liquefy obstructed MGD oil—and how long does a sustained warm mask actually take?
2. How does screen-work blink suppression interact with dry indoor air and a thin oil layer to cause chronic eye burning?
3. Why are there so few disease-modifying MGD drugs—and which biological targets sit wide open?

---

## Headline Findings

### 1. 1D Eyelid Pennes Bioheat PDE: Why Quick Hot Washcloths Fail (`38.6°C` Peak, `~3.5%` Melt)
Solving the transient **1D Pennes Bioheat Equation** across the 4 anatomical layers of a 2.2 mm human eyelid (`skin 0–0.8 mm` → `blood-perfused orbicularis oculi muscle 0.8–1.3 mm` → `tarsal plate & meibomian glands 1.3–2.0 mm` → `conjunctiva 2.0–2.2 mm`) shows that **eyelid capillary blood flow acts as a strong thermal heat sink**:

| Warming Modality | Peak Inner Gland Temp (`x = 1.65 mm`) | Minutes `>= 40.0°C` | Estimated Obstructed MGD Melt |
|---|---:|---:|---:|
| **Hot damp washcloth (1×, unreheated)** | **`38.59°C`** | `0.00 min` | **`3.5%`** *(never reaches melting threshold)* |
| **Hot damp washcloth (re-dipped every 2 min)** | **`38.97°C`** | `0.00 min` | **`6.5%`** *(loses heat during re-dip gaps)* |
| **Sustained `45°C` warm eye mask (bead / USB, 10–12 min)** | **`40.67°C`** | **`9.58 min`** | **`54.9%`** *(sustained liquefaction soak!)* |
| **In-office inner-lid thermal pulsation (`42.5°C` inside lid)** | **`41.94°C`** | **`11.67 min`** | **`84.5%`** *(bypasses outer muscle heat sink)* |

![1D Eyelid Pennes Bioheat PDE and Cross-Section](./figures/fig1_eyelid_bioheat_melting.png)

### 2. The Screen-Work Evaporative Trap: Flipping `TBUT > Inter-Blink Interval`
- With an obstructed oil layer (`<15 nm`), dry office air (`30% RH`), and screen-focus blinking (`6 blinks/min` = `10.0 s` between blinks), **Tear Breakup Time (`TBUT`) collapses to `4.2 s`**—leaving the cornea exposed and drying for **`5.8 seconds` on every single blink cycle**.
- Stacking evidence-based levers quantitatively flips protection positive:
  1. Obstructed MGD baseline (`30% RH`, `6 blinks/min`): `TBUT 4.2 s` vs. `10.0 s` blink gap (**`-5.8 s` DRY**)
  2. + Desk humidifier (`52% RH`) + conscious full blinks (`12/min`): `TBUT 5.5 s` vs. `5.0 s` (**`+0.5 s`** break-even)
  3. + Sustained `42°C` warm-mask oil flow restoration: `TBUT 11.9 s` vs. `5.0 s` (**`+6.9 s` safe**)
  4. + Water-free anti-evaporation lipid shield (e.g., `perfluorohexyloctane` monolayer): `TBUT 18.5 s` vs. `5.0 s` (**`+13.5 s` safe**)

![Screen-Work Tear Evaporation Trap and Lever Stacking](./figures/fig2_tear_evaporation_screen_trap.png)

### 3. Live Open Targets v4 + ChEMBL v3 + GTEx v2: The "Meibogenesis Druggability Chasm"
Querying live **Open Targets Platform v4**, **ChEMBL v3**, and **GTEx v2 (54 human tissues)** across an 18-gene MGD mechanistic network reveals a dramatic blind spot in ocular drug discovery:

- **Ontology & Clinical Pipeline Neglect:** In Open Targets v4, `"meibomian"` resolves to *chalazion* (`MONDO_0005844`: only **6 clinical drugs**, 31 targets) and *blepharitis* (`MONDO_0004785`: **23 drugs**), vs. **91 clinical drugs** for general Dry Eye Syndrome (`MONDO_0006733`) and **67 drugs / 3,950 associated targets** for open-angle glaucoma.
- **Zero-Ligand Meibogenesis Chasm:** The three core lipid-biosynthesis genes that construct healthy, low-melting tear oil—**`ELOVL4`**, **`AWAT2`**, and **`CYP4F22`**—**ALL peak #1 in Human Skin across all 54 tissues of GTEx v2** (`69.3`, `3.7`, and `98.1 TPM`), yet all three have **0 clinical drugs and 0 potent small-molecule ligands (`pChEMBL >= 6`) in all of ChEMBL**!
- **The Clean `0`-Safety-Flag Translational Sweet Spot:**
  - **`SOAT1`** (cholesteryl-ester remodeling enzyme—inhibiting `SOAT1` drops meibum melting point & clears duct obstruction in preclinical MGD models): **`0` safety liabilities**, **3 clinical drugs** (`nevanimibe`, `pactimibe`), **194 potent ChEMBL ligands**, and **`0` ocular clinical trials yet**—a wide-open topical repurposing candidate.
  - **`TRPM8`** (corneal cold-reflex basal tear channel): **`0` safety flags**, **654 potent ChEMBL ligands**, active ocular trials (`acoltremon` / `elismetrep`).
  - **`ITGAL`** (`lifitegrast`, `0` flags) and **`PPIA`** (`cyclosporine`, `0` flags) cover ocular inflammation—while systemic hormonal/autonomic targets (**`AR`** 39 flags, **`ESR1`** 38 flags, **`CHRM3`** 35 flags, **`PPARG`** 19 flags) explain why **localized topical eyelid delivery** is crucial (and why systemic retinoids acting on **`RARA`** or oral `CHRM3`-blocking antihistamines dry out the ocular surface).

![MGD 18-Gene Drug Landscape and GTEx Expression](./figures/fig3_mgd_target_landscape_gtex.png)

### 4. v0.2 Practical Translation: TFOS-2023 Cosmetic Saboteur Scanner & Why IPL Sometimes Fails
Peer-reviewed reviews (**TFOS Lifestyle Cosmetics Report**, Sullivan et al. *The Ocular Surface* 2023; clinical IPL non-responder studies; Phase 3 **GOBI & MOJAVE** trials) highlight two practical reasons MGD stays refractory even after thermal masks or in-office Intense Pulsed Light (IPL):
- **Hidden daily chemical re-insult ("mopping while the tap runs"):** Topical **retinoids** (`retinol`, `retinal`, `retinyl palmitate` — even applied on cheeks/forehead via migration & pillowcases), **prostaglandin lash serums** (`isopropyl cloprostenate`), **BAK**, **formaldehyde releasers** (toxic to human meibocytes even at 100×–1,000× below legal cosmetic limits), **phenoxyethanol**, **parabens**, **chlorphenesin**, and **waterproof orifice-pluggers** directly damage meibomian gland cells daily.
- **Why IPL underperforms in non-responders & evidence-backed pivots:** IPL targets vascular telangiectasia rather than solid keratin caps, severely shortened glands (high *Meiboscore*), high baseline `MMP-9`/staining, occult *Demodex* blepharitis, or nocturnal eyelid gaps (*lagophthalmos*). When glandular oil output remains low, **water-free 100% perfluorohexyloctane** (*EvoTears* OTC in Europe / *Miebo* Rx in US; Phase 3 **GOBI & MOJAVE**, `N > 1,200`, `p < 0.0001`) forms a preservative-free anti-evaporation shield that bypasses low gland output directly.

![TFOS-2023 Periocular Saboteurs and Why IPL Fails](./figures/fig4_tfos_cosmetics_and_ipl_nonresponders.png)

---

## Reproducibility & Files

```bash
# 1. Fetch live Open Targets v4 + ChEMBL v3 18-gene MGD network
01-glycoref/.venv/bin/python 04-meibomian-lipid-film/scripts/fetch_mgd_open_targets_chembl.py

# 2. Fetch live GTEx v2 expression (via rate-limited GTEx wrapper)
01-glycoref/.venv/bin/python 04-meibomian-lipid-film/scripts/fetch_gtex_mgd.py

# 3. Solve 1D Pennes Bioheat PDE, tear evaporation model, and generate Figures 1–4
01-glycoref/.venv/bin/python 04-meibomian-lipid-film/scripts/model_mgd_biophysics.py
01-glycoref/.venv/bin/python 04-meibomian-lipid-film/scripts/analyze_mgd_network.py
01-glycoref/.venv/bin/python 04-meibomian-lipid-film/scripts/analyze_tfos_cosmetics_and_rcts.py
```

- Raw API snapshots: [`data/raw/opentargets_mgd_network.json`](./data/raw/opentargets_mgd_network.json), [`data/raw/chembl_mgd_targets.json`](./data/raw/chembl_mgd_targets.json), [`data/raw/gtex_mgd_lipid_expression.json`](./data/raw/gtex_mgd_lipid_expression.json)
- Curated outputs: [`data/curated/mgd_biophysics_benchmarks.json`](./data/curated/mgd_biophysics_benchmarks.json), [`data/curated/mgd_target_matrix.csv`](./data/curated/mgd_target_matrix.csv), [`data/curated/tfos_2023_mgd_ingredients.yaml`](./data/curated/tfos_2023_mgd_ingredients.yaml)
- Offline 6-tab web app (BYOK Gemini 2.5 Flash Camera/Photo OCR + Open Beauty Facts DB Lookup + TFOS-2023 INCI Scanner + IPL Non-Responder & EU/US Evidence Guide + Bioheat PDE + Evaporation Sim + 10-Min Timer / Blink Coach + OSDI-6 & Printable Doctor Prep Sheet): [`web/index.html`](./web/index.html) (live at https://estevecastells.github.io/science/mgd/) — *zero API keys are stored in this repository; optional AI photo mode uses strictly browser-local Bring Your Own Key (`localStorage`)*.

*Data provenance: Open Targets Platform v4, EMBL-EBI ChEMBL v3, and GTEx Portal API v2 (see GTEx terms at https://gtexportal.org/home/license).*
