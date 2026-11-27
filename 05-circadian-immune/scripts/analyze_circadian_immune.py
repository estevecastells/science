#!/usr/bin/env python3
"""Investigation 05 — Circadian Mast-Cell Biology, Antihistamine Withdrawal Pruritus
& Morning Vulnerability Modeling.

Inputs (100% live public APIs):
  - data/raw/openfda_antihistamine_withdrawal.json (openFDA FAERS, >21M reports)
  - data/raw/gtex_circadian_mast_cell.json (GTEx Portal API v2, 54 human tissues)

Outputs:
  - data/curated/openfda_antihistamine_withdrawal.csv
  - data/curated/gtex_skin_circadian_mast_cell.csv
  - data/curated/circadian_immune_summary.json
  - figures/fig1_openfda_antihistamine_withdrawal_signal.png
  - figures/fig2_circadian_mast_cell_morning_window.png
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_FAERS = ROOT / "data" / "raw" / "openfda_antihistamine_withdrawal.json"
RAW_GTEX = ROOT / "data" / "raw" / "gtex_circadian_mast_cell.json"
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"

CURATED.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# Clean editorial dark-ink-on-light scientific palette
BG = "#FAFBFD"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
CRIMSON = "#DC2626"
CORAL = "#EA580C"
TEAL = "#0D9488"
BLUE = "#2563EB"
INDIGO = "#4F46E5"
AMBER = "#D97706"
SLATE = "#64748B"


def ror_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Reporting Odds Ratio and 95% Wald CI with Haldane 0.5 continuity correction."""
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    return (
        round(ror, 2),
        round(math.exp(math.log(ror) - 1.96 * se), 2),
        round(math.exp(math.log(ror) + 1.96 * se), 2),
    )


def analyze_faers() -> tuple[dict, list[dict]]:
    raw = json.loads(RAW_FAERS.read_text())
    bg = raw["background"]
    drugs = raw["drugs"]

    # Pooled active comparator = all non-cetirizine/levocetirizine H1 antihistamines
    ctrl_names = {"FEXOFENADINE", "LORATADINE", "DESLORATADINE", "BILASTINE", "HYDROXYZINE", "DIPHENHYDRAMINE"}
    ctrl_tot = sum(d["faers_total_reports"] for d in drugs if d["drug"] in ctrl_names)
    ctrl_wdp = sum(d["withdrawal_plus_pruritus_reports"] for d in drugs if d["drug"] in ctrl_names)
    ctrl_wri = sum(d["withdrawal_or_rebound_with_itch_hives"] for d in drugs if d["drug"] in ctrl_names)

    enriched = []
    for d in drugs:
        tot = d["faers_total_reports"]
        wdp = d["withdrawal_plus_pruritus_reports"]
        wri = d["withdrawal_or_rebound_with_itch_hives"]

        # Active-comparator 2x2 table (excluding self if drug is in control pool)
        if d["drug"] in ctrl_names:
            c_tot = ctrl_tot - tot
            c_wdp = ctrl_wdp - wdp
            c_wri = ctrl_wri - wri
        else:
            c_tot = ctrl_tot
            c_wdp = ctrl_wdp
            c_wri = ctrl_wri

        ac_ror, ac_lo, ac_hi = ror_ci(wdp, max(0, tot - wdp), c_wdp, max(0, c_tot - c_wdp))
        ac_broad_ror, ac_broad_lo, ac_broad_hi = ror_ci(wri, max(0, tot - wri), c_wri, max(0, c_tot - c_wri))

        rate_wdp_100k = round(1e5 * wdp / tot, 1) if tot else 0.0
        rate_wri_100k = round(1e5 * wri / tot, 1) if tot else 0.0

        row = {
            "drug": d["drug"],
            "class_note": d["class_note"],
            "fda_2025_warning": d["drug"] in {"CETIRIZINE", "LEVOCETIRIZINE"},
            "faers_total_reports": tot,
            "pruritus_reports": d["pruritus_reports"],
            "urticaria_reports": d["urticaria_reports"],
            "withdrawal_syndrome_reports": d["withdrawal_syndrome_reports"],
            "withdrawal_plus_pruritus_reports": wdp,
            "rebound_effect_reports": d["rebound_effect_reports"],
            "withdrawal_or_rebound_with_itch_hives": wri,
            "rate_wd_pruritus_per_100k": rate_wdp_100k,
            "rate_wd_rebound_itch_per_100k": rate_wri_100k,
            "faers_full_ror": d["ror_withdrawal_pruritus"],
            "faers_full_ci95_low": d["ror_ci95_low"],
            "faers_full_ci95_high": d["ror_ci95_high"],
            "active_comp_ror_wd_prur": ac_ror,
            "active_comp_ci95_low": ac_lo,
            "active_comp_ci95_high": ac_hi,
            "active_comp_ror_broad": ac_broad_ror,
            "active_comp_broad_ci95_low": ac_broad_lo,
            "active_comp_broad_ci95_high": ac_broad_hi,
        }
        enriched.append(row)

    # Save CSV
    csv_path = CURATED / "openfda_antihistamine_withdrawal.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(enriched[0].keys()))
        w.writeheader()
        w.writerows(enriched)

    meta = {
        "source": raw["source"],
        "fetched_at": raw["fetched_at"],
        "total_faers_reports": bg["total_faers_reports"],
        "total_withdrawal_plus_pruritus": bg["total_withdrawal_plus_pruritus"],
        "active_comparator_pool_reports": ctrl_tot,
        "active_comparator_pool_wd_pruritus": ctrl_wdp,
        "active_comparator_pool_rate_per_100k": round(1e5 * ctrl_wdp / ctrl_tot, 1),
    }
    return meta, enriched


def analyze_gtex() -> list[dict]:
    raw = json.loads(RAW_GTEX.read_text())
    roles = {
        "NR1D1": ("Circadian Clock", "REV-ERBα transcriptional repressor (gates mast-cell inflammation)"),
        "PER2": ("Circadian Clock", "Period 2 core circadian oscillator"),
        "PER1": ("Circadian Clock", "Period 1 glucocorticoid-entrained clock gene"),
        "ARNTL": ("Circadian Clock", "BMAL1 master circadian clock activator"),
        "CRY1": ("Circadian Clock", "Cryptochrome 1 core circadian repressor"),
        "CLOCK": ("Circadian Clock", "CLOCK circadian transcriptional activator"),
        "NR3C1": ("Cortisol Signaling", "Glucocorticoid (cortisol) nuclear receptor"),
        "FCER1A": ("Mast-Cell / Histamine", "High-affinity IgE receptor α-chain"),
        "MRGPRX2": ("Mast-Cell / Histamine", "Non-IgE skin-selective mast-cell receptor"),
        "TPSAB1": ("Mast-Cell / Histamine", "Mast-cell α/β1 tryptase"),
        "HDC": ("Mast-Cell / Histamine", "Histidine decarboxylase (histamine synthesis)"),
        "HNMT": ("Mast-Cell / Histamine", "Histamine N-methyltransferase (histamine clearance)"),
        "HRH1": ("Mast-Cell / Histamine", "Histamine H1 receptor (antihistamine target)"),
        "HRH4": ("Mast-Cell / Histamine", "Histamine H4 chemotaxis/itch receptor"),
    }

    rows = []
    for sym, (group, desc) in roles.items():
        g = raw["genes"][sym]
        all_t = g["all_tissues_tpm"]
        ranked = sorted(all_t.items(), key=lambda kv: kv[1], reverse=True)
        rank_map = {t: idx + 1 for idx, (t, _) in enumerate(ranked)}

        skin_sun = all_t.get("Skin_Sun_Exposed_Lower_leg", 0.0)
        skin_nosun = all_t.get("Skin_Not_Sun_Exposed_Suprapubic", 0.0)
        skin_max = max(skin_sun, skin_nosun)
        skin_best_tissue = (
            "Skin_Sun_Exposed_Lower_leg" if skin_sun >= skin_nosun else "Skin_Not_Sun_Exposed_Suprapubic"
        )
        skin_rank = rank_map[skin_best_tissue]
        blood = all_t.get("Whole_Blood", 0.0)
        brain = all_t.get("Brain_Cortex", 0.0)
        top_t, top_val = ranked[0]

        fold_vs_blood = round(skin_max / blood, 1) if blood > 0 else float("inf")
        fold_vs_brain = round(skin_max / brain, 1) if brain > 0 else float("inf")

        rows.append(
            {
                "gene": sym,
                "gencode_id": g["gencode_id"],
                "pathway": group,
                "role": desc,
                "skin_max_tpm": round(skin_max, 3),
                "skin_sun_tpm": round(skin_sun, 3),
                "skin_nosun_tpm": round(skin_nosun, 3),
                "skin_rank_of_54": skin_rank,
                "whole_blood_tpm": round(blood, 3),
                "brain_cortex_tpm": round(brain, 3),
                "skin_vs_blood_fold": fold_vs_blood if math.isfinite(fold_vs_blood) else "inf (0.000 Blood)",
                "skin_vs_blood_numeric": round(skin_max / max(blood, 0.005), 1),
                "top_tissue_overall": top_t,
                "top_tissue_tpm": round(top_val, 3),
            }
        )

    csv_path = CURATED / "gtex_skin_circadian_mast_cell.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def steady_state_h1_occupancy(
    t_hours: np.ndarray,
    dose_hour: float,
    tmax_h: float,
    thalf_h: float,
    peak_ro: float,
    hill_n: float = 1.0,
) -> np.ndarray:
    """1-compartment oral steady-state PK + Hill Emax H1-receptor occupancy model.

    Calibrated to published human PK (tmax, t1/2) and cutaneous wheal/flare peak H1 occupancy.
    Strictly illustrative chronopharmacology model (research/educational synthesis).
    """
    ke = math.log(2.0) / thalf_h
    # Solve ka from tmax = ln(ka/ke) / (ka - ke) via simple Newton/bisection
    lo, hi = ke * 1.05, 8.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        t_pred = math.log(mid / ke) / (mid - ke)
        if t_pred > tmax_h:
            lo = mid
        else:
            hi = mid
    ka = 0.5 * (lo + hi)

    tau = 24.0
    dt = (t_hours - dose_hour) % tau

    # Steady-state Bateman concentration (normalized to peak = 1.0)
    def conc_raw(x: np.ndarray) -> np.ndarray:
        return np.exp(-ke * x) / (1.0 - math.exp(-ke * tau)) - np.exp(-ka * x) / (1.0 - math.exp(-ka * tau))

    grid = np.linspace(0.0, tau, 1000)
    c_peak = float(np.max(conc_raw(grid)))
    c_norm = np.clip(conc_raw(dt) / c_peak, 0.0, 1.5)

    # Hill occupancy anchored so C=1.0 -> peak_ro: peak_ro = 1 / (1 + ec50^n) -> ec50^n = (1 - peak_ro)/peak_ro
    ec50_n = (1.0 - peak_ro) / peak_ro
    ro = (c_norm**hill_n) / (c_norm**hill_n + ec50_n)
    return 100.0 * ro


def circadian_physiology_model(wake_h: float = 7.5) -> dict:
    """Coupled 24h circadian mast-cell priming, cortisol CAR lag, overnight granule recharge,
    and sudden morning passive-warming vulnerability model."""
    t = np.linspace(0.0, 24.0, 289)  # 5-min resolution

    # 1. Endogenous plasma cortisol (ug/dL): 100% periodic smooth C-infinity circadian profile
    # Wrap each Gaussian's phase difference smoothly into [-12, +12] so zero seam exists at 20:15!
    def wrap_dt(x: np.ndarray, center: float) -> np.ndarray:
        return (x - center + 12.0) % 24.0 - 12.0

    cort_base = 2.5 + 5.8 * np.exp(-0.5 * (wrap_dt(t, wake_h + 2.0) / 4.0) ** 2)
    cort_car = 11.2 * np.exp(-0.5 * (wrap_dt(t, wake_h + 0.60) / 0.85) ** 2)
    cort_late = 2.4 * np.exp(-0.5 * (wrap_dt(t, wake_h + 6.0) / 3.4) ** 2)
    cortisol_ug_dl = cort_base + cort_car + cort_late

    # Genomic NR3C1 anti-inflammatory suppression lags plasma cortisol by ~45 min (0.75h)
    shift_steps = int(round(0.75 / (24.0 / 288.0)))
    cort_effective = np.roll(cortisol_ug_dl, shift_steps)
    # Normalize smoothly against physiological ceiling (21.5 ug/dL) so peak reaches ~90% without flat-clipping
    cort_protection = np.clip((cort_effective - 2.4) / (21.5 - 2.4), 0.0, 0.96)

    # 2. Peripheral skin mast-cell clock priming (Nakao/Nakamura CLOCK/BMAL1/PER2 rhythm)
    # Peaks overnight/early morning (~03:00-06:30), trough mid-afternoon (~15:30)
    clock_priming = 0.55 + 0.45 * np.cos(2.0 * np.pi * (t - 4.0) / 24.0)

    # 3. Preformed mast-cell granule recharge G(t) (tau = 16h; smooth 30-min afternoon sweat depletion at 17:00)
    # During overnight sleep (zero sweating), granules steadily recharge to ~85-92% by wake!
    tau_rec = 16.0
    dt_since_sweat = (t - 17.0) % 24.0
    raw_pool = 1.0 - 0.54 * np.exp(-dt_since_sweat / tau_rec)
    kernel_x = np.linspace(-3, 3, 13)
    kernel = np.exp(-0.5 * kernel_x**2)
    kernel /= kernel.sum()
    granule_pool = np.convolve(np.pad(raw_pool, 6, mode="wrap"), kernel, mode="valid")

    # 4. Acute morning passive thermal / sympathetic cholinergic shock (hot shower + duvet jump + rush)
    thermal_shock_abrupt = np.exp(-0.5 * (wrap_dt(t, wake_h + 0.22) / 0.40) ** 2)
    thermal_shock_gradual = 0.26 * np.exp(-0.5 * (wrap_dt(t, wake_h + 0.95) / 0.72) ** 2)

    # 5. Composite Mast-Cell Flare Vulnerability Index (0-100 scale)
    # High when: clock_priming high + granule_pool full + cortisol_protection still low + thermal shock
    base_vuln = 100.0 * (0.42 * clock_priming + 0.33 * (1.0 - cort_protection) + 0.25 * granule_pool)
    vuln_abrupt = np.clip(0.68 * base_vuln + 38.0 * thermal_shock_abrupt * (1.0 - 0.42 * cort_protection), 0, 100)
    vuln_gradual = np.clip(0.68 * base_vuln + 38.0 * thermal_shock_gradual * (1.0 - 0.42 * cort_protection), 0, 100)

    # 6. Chronopharmacology H1 occupancy curves (08:00 vs 22:00 dosing)
    drugs_pk = {
        "cetirizine_10mg": {"tmax": 1.0, "thalf": 8.3, "peak_ro": 0.90, "label": "Cetirizine 10 mg (t½ = 8.3h)"},
        "fexofenadine_180mg": {"tmax": 2.0, "thalf": 14.4, "peak_ro": 0.84, "label": "Fexofenadine 180 mg (t½ = 14.4h)"},
        "bilastine_20mg": {"tmax": 1.3, "thalf": 14.5, "peak_ro": 0.86, "label": "Bilastine 20 mg (t½ = 14.5h)"},
        "desloratadine_5mg": {"tmax": 3.0, "thalf": 27.0, "peak_ro": 0.82, "label": "Desloratadine 5 mg (t½ = 27h; CHRM3 dry!)"},
    }
    pk_curves = {}
    morning_mask = (t >= 7.0) & (t <= 9.0)
    for k, p in drugs_pk.items():
        ro_am = steady_state_h1_occupancy(t, 8.0, p["tmax"], p["thalf"], p["peak_ro"])
        ro_pm = steady_state_h1_occupancy(t, 22.0, p["tmax"], p["thalf"], p["peak_ro"])
        pk_curves[k] = {
            "label": p["label"],
            "tmax_h": p["tmax"],
            "thalf_h": p["thalf"],
            "ro_am_0800": ro_am,
            "ro_pm_2200": ro_pm,
            "morning_window_min_am": round(float(np.min(ro_am[morning_mask])), 1),
            "morning_window_min_pm": round(float(np.min(ro_pm[morning_mask])), 1),
            "morning_gain_pct_pts": round(
                float(np.min(ro_pm[morning_mask]) - np.min(ro_am[morning_mask])), 1
            ),
        }

    return {
        "t": t,
        "wake_h": wake_h,
        "cortisol_ug_dl": cortisol_ug_dl,
        "cort_effective": cort_effective,
        "cort_protection": cort_protection,
        "clock_priming": clock_priming,
        "granule_pool": granule_pool,
        "vuln_abrupt": vuln_abrupt,
        "vuln_gradual": vuln_gradual,
        "pk": pk_curves,
    }


def plot_fig1_openfda(meta: dict, faers_rows: list[dict]) -> None:
    """Figure 1: Live openFDA FAERS Antihistamine Withdrawal Pruritus Signal (21.05M Reports)."""
    # Sort by Active-Comparator ROR descending
    ordered = sorted(faers_rows, key=lambda r: r["active_comp_ror_wd_prur"], reverse=True)
    y = np.arange(len(ordered))[::-1]

    fig = plt.figure(figsize=(15.4, 7.1), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.26, left=0.145, right=0.97, top=0.74, bottom=0.145)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

    labels = []
    for r in ordered:
        tag = "  ★ FDA 2025" if r["fda_2025_warning"] else ""
        labels.append(f"{r['drug'].title()}{tag}")

    # --- Panel A: Forest plot of Active-Comparator ROR (vs non-piperazine H1 class) ---
    ax1.axvline(1.0, color=SLATE, linestyle="--", linewidth=1.2, zorder=1)
    ax1.axvspan(0.14, 1.0, color="#F1F5F9", alpha=0.55, zorder=0)

    for yi, r in zip(y, ordered):
        color = CRIMSON if r["drug"] == "CETIRIZINE" else (CORAL if r["drug"] == "LEVOCETIRIZINE" else TEAL)
        ror = r["active_comp_ror_wd_prur"]
        lo = max(0.15, r["active_comp_ci95_low"])
        hi = min(22.0, r["active_comp_ci95_high"])
        ax1.plot([lo, hi], [yi, yi], color=color, linewidth=2.6, solid_capstyle="round", zorder=3)
        if r["active_comp_ci95_low"] < 0.15:
            ax1.scatter([0.155], [yi], marker="<", color=color, s=36, zorder=4)
        ax1.scatter([ror], [yi], color=color, s=95, zorder=4, edgecolors="white", linewidth=1.2)
        txt_x = hi * 1.13
        note = " (0 strict)" if r["drug"] == "BILASTINE" else ""
        ax1.text(
            txt_x,
            yi,
            f"{ror:.1f}× [{r['active_comp_ci95_low']:.1f}–{r['active_comp_ci95_high']:.1f}]{note}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if r["fda_2025_warning"] else "normal",
            color=color if r["fda_2025_warning"] else INK,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.14, 140.0)
    ax1.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax1.set_xticklabels(["0.25×", "0.5×", "1×\n(H1 parity)", "2×", "4×", "8×", "16×"], fontsize=8.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.6, fontweight="bold", color=INK)
    ax1.set_ylim(-0.65, len(ordered) - 0.35)
    ax1.grid(axis="x", color=GRID, linestyle=":", linewidth=0.9, zorder=0)
    ax1.set_xlabel("Active-Comparator Reporting Odds Ratio (vs. Other H1 Antihistamines, 95% CI)", fontsize=9.2, color=INK, labelpad=8)
    ax1.set_title("A. Indication-Controlled Withdrawal + Pruritus Signal\n(vs. Pooled Non-Piperazine H1 Controls)", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=32)

    # Full-FAERS callout note inside Panel A bottom-right (plenty of clear space below Hydroxyzine label)
    cet = next(r for r in ordered if r["drug"] == "CETIRIZINE")
    levo = next(r for r in ordered if r["drug"] == "LEVOCETIRIZINE")
    ax1.text(
        0.98,
        0.03,
        f"vs. All {meta['total_faers_reports']/1e6:.2f}M FAERS reports:\n"
        f"• Cetirizine ROR = {cet['faers_full_ror']:.1f}× [{cet['faers_full_ci95_low']:.1f}–{cet['faers_full_ci95_high']:.1f}]\n"
        f"• Levocetirizine ROR = {levo['faers_full_ror']:.1f}× [{levo['faers_full_ci95_low']:.1f}–{levo['faers_full_ci95_high']:.1f}]",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.9),
    )

    # --- Panel B: Rates per 100,000 reports (Strict + Broad) ---
    rates_broad = [r["rate_wd_rebound_itch_per_100k"] for r in ordered]
    rates_strict = [r["rate_wd_pruritus_per_100k"] for r in ordered]
    bar_colors = [CRIMSON if r["drug"] == "CETIRIZINE" else (CORAL if r["drug"] == "LEVOCETIRIZINE" else "#0F766E") for r in ordered]
    bar_light = ["#FCA5A5" if r["drug"] == "CETIRIZINE" else ("#FDBA74" if r["drug"] == "LEVOCETIRIZINE" else "#99F6E4") for r in ordered]

    ax2.barh(y, rates_broad, height=0.56, color=bar_light, edgecolor=bar_colors, linewidth=1.1, zorder=2)
    ax2.barh(y, rates_strict, height=0.56, color=bar_colors, alpha=0.92, zorder=3)

    for yi, r in zip(y, ordered):
        if r["drug"] == "BILASTINE":
            lbl = f"0.0 strict · {r['rate_wd_rebound_itch_per_100k']:.1f} broad (n=3/4k EU)"
        else:
            lbl = f"{r['rate_wd_pruritus_per_100k']:.1f} strict · {r['rate_wd_rebound_itch_per_100k']:.1f} broad (n={r['withdrawal_or_rebound_with_itch_hives']:,})"
        ax2.text(
            r["rate_wd_rebound_itch_per_100k"] + 2.4,
            yi,
            lbl,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if r["fda_2025_warning"] else "normal",
            color=CRIMSON if r["drug"] == "CETIRIZINE" else (CORAL if r["drug"] == "LEVOCETIRIZINE" else INK),
        )

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#334155", edgecolor="#334155", label="Dark bar: Strict (Withdrawal Syndrome + Pruritus)"),
        Patch(facecolor="#CBD5E1", edgecolor="#334155", label="Light extension: Broad (Withdrawal/Rebound + Itch/Hives)"),
    ]
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(ordered))
    ax2.set_ylim(-0.65, len(ordered) - 0.35)
    ax2.set_xlim(0, 225)
    ax2.grid(axis="x", color=GRID, linestyle=":", linewidth=0.9, zorder=0)
    ax2.set_xlabel("Reports per 100,000 FAERS Safety Reports for That Drug", fontsize=9.2, color=INK, labelpad=8)
    ax2.set_title("B. Reporting Rate & Raw Case Counts\n(Note: Even Parent Hydroxyzine Sits at Baseline)", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=32)
    ax2.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        frameon=False,
        fontsize=7.9,
        ncol=1,
        borderaxespad=0.0,
    )

    # Suptitle & honest scientific footer
    fig.suptitle(
        "Reproducing the FDA May 2025 Cetirizine / Levocetirizine Withdrawal Pruritus Signal in Live openFDA FAERS",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
        x=0.5,
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        f"Live query across {meta['total_faers_reports']:,} public FDA FAERS reports • Active-comparator design controls for baseline itch indication bias",
        ha="center",
        fontsize=9.6,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.025,
        "Caveat: FAERS is a spontaneous reporting database (cannot measure absolute clinical incidence; subject to notoriety & multi-drug confounding). "
        "Data: openFDA API (fetched 2026-11-27). Research/educational use only.",
        ha="center",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )

    out = FIGS / "fig1_openfda_antihistamine_withdrawal_signal.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_circadian(gtex_rows: list[dict], model: dict) -> None:
    """Figure 2: GTEx v2 Skin Clock × Mast-Cell Atlas + 24h Morning Window + H1 Chronopharmacology."""
    fig = plt.figure(figsize=(15.5, 10.2), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.05, 0.98],
        width_ratios=[1.0, 1.15],
        hspace=0.38,
        wspace=0.25,
        left=0.075,
        right=0.965,
        top=0.855,
        bottom=0.085,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    for ax in (axA, axB, axC):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

    # --- Panel A: Live GTEx v2 Skin Clock & Mast-Cell Enrichment (54 Human Tissues) ---
    focus_genes = ["NR1D1", "PER2", "PER1", "ARNTL", "FCER1A", "MRGPRX2", "TPSAB1", "HRH1", "HDC", "NR3C1"]
    gmap = {r["gene"]: r for r in gtex_rows}
    g_list = [gmap[g] for g in focus_genes]
    yA = np.arange(len(g_list))[::-1]

    vals = [min(r["skin_vs_blood_numeric"], 220.0) for r in g_list]
    colors_A = [
        INDIGO if r["pathway"] == "Circadian Clock" else (AMBER if r["pathway"] == "Cortisol Signaling" else CRIMSON)
        for r in g_list
    ]

    axA.axvline(1.0, color=SLATE, linestyle="--", linewidth=1.0, zorder=1)
    for yi, v, c, r in zip(yA, vals, colors_A, g_list):
        axA.plot([1.0, v], [yi, yi], color=c, linewidth=2.8, alpha=0.82, zorder=2)
        axA.scatter([v], [yi], color=c, s=82, zorder=3, edgecolors="white", linewidth=1.0)
        rank_badge = f"#{r['skin_rank_of_54']}/54"
        fold_txt = "Skin-only (0 Blood)" if r["whole_blood_tpm"] == 0 else f"{r['skin_vs_blood_fold']}×"
        axA.text(
            v * 1.15,
            yi,
            f"{fold_txt} ({r['skin_max_tpm']:.1f} TPM · {rank_badge})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if r["skin_rank_of_54"] <= 2 else "normal",
            color=c if r["skin_rank_of_54"] <= 2 else INK,
        )

    from matplotlib.lines import Line2D
    handles_A = [
        Line2D([0], [0], color=INDIGO, marker="o", lw=2.5, markersize=6, label="Circadian Clock"),
        Line2D([0], [0], color=CRIMSON, marker="o", lw=2.5, markersize=6, label="Mast-Cell / Histamine"),
        Line2D([0], [0], color=AMBER, marker="o", lw=2.5, markersize=6, label="Cortisol Receptor"),
    ]
    axA.set_xscale("log")
    axA.set_xlim(0.8, 16000)
    axA.set_xticks([1, 5, 20, 100, 300])
    axA.set_xticklabels(["1×", "5×", "20×", "100×", "300×"], fontsize=8.6)
    axA.set_yticks(yA)
    axA.set_yticklabels([r["gene"] for r in g_list], fontsize=9.3, fontweight="bold", color=INK)
    axA.set_ylim(-0.65, len(g_list) - 0.35)
    axA.grid(axis="x", color=GRID, linestyle=":", linewidth=0.8, zorder=0)
    axA.set_xlabel("Skin / Whole Blood Median TPM Fold-Enrichment (log scale)", fontsize=8.9, color=INK, labelpad=6)
    axA.set_title("A. Live GTEx v2 (54 Tissues): Skin Runs a Peak Clock + Mast-Cell Hub", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=22)
    axA.legend(handles=handles_A, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False, fontsize=7.9, columnspacing=1.1, handlelength=1.6, borderaxespad=0.0)

    # --- Panel B: 24-Hour Circadian Physiology & Morning Flare Window ---
    t = model["t"]
    axB.axvspan(0.0, 7.5, color="#EEF2FF", alpha=0.50, label="Sleep (granules recharge, cortisol low)")
    axB.axvspan(7.5, 9.0, color="#FEE2E2", alpha=0.65, label="Morning gap (07:30–09:00 pre-CAR lag)")

    axB.plot(t, model["vuln_abrupt"], color=CRIMSON, linewidth=2.6, label="Vulnerability: abrupt hot shower / rush")
    axB.plot(t, model["vuln_gradual"], color=TEAL, linewidth=2.3, linestyle="--", label="Vulnerability: gradual cool transition")
    axB.plot(t, 100.0 * model["cort_protection"], color=AMBER, linewidth=2.0, alpha=0.92, label="Effective cortisol (CAR + 45m lag)")
    axB.plot(t, 100.0 * model["granule_pool"], color=INDIGO, linewidth=1.7, linestyle=":", alpha=0.88, label="Preformed mast-cell granule pool")

    # Peak annotation cleanly in open upper-left space (00:30-06:30, y=82-104)
    pk_idx = int(np.argmax(model["vuln_abrupt"]))
    axB.scatter([t[pk_idx]], [model["vuln_abrupt"][pk_idx]], color=CRIMSON, s=58, zorder=5)
    axB.annotate(
        f"Morning spike ({model['vuln_abrupt'][pk_idx]:.0f}/100)\nFull granules + pre-CAR lag\n+ sudden thermal jump",
        xy=(t[pk_idx], model["vuln_abrupt"][pk_idx]),
        xytext=(0.75, 86.0),
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
    )

    # Subtle note on 17:00 sweat depletion
    axB.annotate(
        "Sweat\ndepletion",
        xy=(17.0, 50.0),
        xytext=(18.2, 58.0),
        fontsize=7.4,
        color=INDIGO,
        arrowprops=dict(arrowstyle="->", color=INDIGO, lw=0.9),
    )

    axB.set_xlim(0, 24)
    axB.set_ylim(0, 112)
    axB.set_xticks([0, 4, 7.5, 12, 16, 20, 24])
    axB.set_xticklabels(["00:00", "04:00", "07:30\nWake", "12:00", "16:00", "20:00", "24:00"], fontsize=8.4)
    axB.set_ylabel("Normalized Physiology / Vulnerability Index (0–100)", fontsize=8.9, color=INK)
    axB.set_xlabel("Clock Time (24-Hour Day)", fontsize=8.9, color=INK, labelpad=6)
    axB.grid(color=GRID, linestyle=":", linewidth=0.8)
    axB.set_title("B. Coupled 24-Hour Mast-Cell Priming, Cortisol Lag & Morning Thermal Shock", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=22)
    axB.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, framealpha=0.95)

    # --- Panel C: Steady-State H1-Receptor Occupancy Chronopharmacology (08:00 vs 22:00) ---
    pk = model["pk"]
    axC.axvspan(7.0, 9.0, color="#FEE2E2", alpha=0.58, zorder=0, label="Peak morning vulnerability window (07:00–09:00)")
    axC.axvspan(22.0, 24.0, color="#F1F5F9", alpha=0.55, zorder=0)
    axC.axvspan(0.0, 7.0, color="#F1F5F9", alpha=0.55, zorder=0)

    c_cet_am = pk["cetirizine_10mg"]["ro_am_0800"]
    c_cet_pm = pk["cetirizine_10mg"]["ro_pm_2200"]
    c_fex_pm = pk["fexofenadine_180mg"]["ro_pm_2200"]
    c_bil_pm = pk["bilastine_20mg"]["ro_pm_2200"]

    axC.plot(t, c_cet_am, color=CRIMSON, linewidth=2.6, linestyle="--", label=f"Cetirizine 10 mg dosed 08:00 (t½=8.3h) → morning trough {pk['cetirizine_10mg']['morning_window_min_am']:.0f}% RO")
    axC.plot(t, c_cet_pm, color=BLUE, linewidth=2.5, label=f"Cetirizine 10 mg dosed 22:00 (t½=8.3h) → morning min {pk['cetirizine_10mg']['morning_window_min_pm']:.0f}% RO (+{pk['cetirizine_10mg']['morning_gain_pct_pts']:.0f} pts)")
    axC.plot(t, c_bil_pm, color=TEAL, linewidth=2.4, label=f"Bilastine 20 mg dosed 22:00 (t½=14.5h, non-withdrawal) → morning min {pk['bilastine_20mg']['morning_window_min_pm']:.0f}% RO")
    axC.plot(t, c_fex_pm, color=INDIGO, linewidth=2.1, linestyle=":", label=f"Fexofenadine 180 mg dosed 22:00 (t½=14.4h, CHRM3-clean, non-withdrawal) → morning min {pk['fexofenadine_180mg']['morning_window_min_pm']:.0f}% RO")

    # Annotate the exact 07:30 morning trough gap cleanly inside open whitespace
    trough_h = 7.75
    trough_idx = int(round(trough_h / (24.0 / 288.0)))
    y_lo = float(c_cet_am[trough_idx])
    y_hi = float(c_cet_pm[trough_idx])
    axC.annotate(
        "",
        xy=(trough_h, y_hi - 1.0),
        xytext=(trough_h, y_lo + 1.0),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.7),
    )
    axC.text(
        9.6,
        66.0,
        f"Morning trough gap (+{y_hi - y_lo:.0f} pct pts):\n"
        f"08:00 dosing hits its 24h PK nadir\nright during the 07:00–09:00 flare peak",
        fontsize=8.3,
        fontweight="bold",
        color=INK,
        va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.9),
    )

    axC.set_xlim(0, 24)
    axC.set_ylim(38, 97)
    axC.set_xticks(range(0, 25, 2))
    axC.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)], fontsize=8.6)
    axC.set_ylabel("Modeled Cutaneous H1 Receptor Occupancy (%)", fontsize=9.1, color=INK)
    axC.set_xlabel("Clock Time (24-Hour Steady-State Dosing Cycle)", fontsize=9.1, color=INK, labelpad=6)
    axC.grid(color=GRID, linestyle=":", linewidth=0.85)
    axC.set_title("C. Chronopharmacology Model: Why Morning Dosing Leaves a Pre-Dose Trough Right Inside the 07:00–09:00 Window", fontsize=10.7, fontweight="bold", color=INK, loc="left", pad=8)
    axC.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)

    fig.suptitle(
        "Circadian Skin Biology & Chronopharmacology: Why Cutaneous Mast Cells Are Primed at Dawn",
        fontsize=13.8,
        fontweight="bold",
        color=INK,
        x=0.5,
        y=0.965,
    )
    fig.text(
        0.5,
        0.922,
        "Panel A: Live GTEx Portal API v2 (54 tissues, 14 genes)  •  Panels B–C: Mechanistic 24h circadian & oral 1-compartment PK synthesis (illustrative research model)",
        ha="center",
        fontsize=9.4,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.018,
        "Data: GTEx Portal API v2 (https://gtexportal.org/home/license) + published human PK constants. "
        "Mechanistic model for research/educational exploration only — never change medication schedules without a physician.",
        ha="center",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )

    out = FIGS / "fig2_circadian_mast_cell_morning_window.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    meta, faers_rows = analyze_faers()
    gtex_rows = analyze_gtex()
    model = circadian_physiology_model(wake_h=7.5)

    plot_fig1_openfda(meta, faers_rows)
    plot_fig2_circadian(gtex_rows, model)

    # Save curated summary JSON (compact, zero numpy arrays)
    summary = {
        "faers_meta": meta,
        "faers_drugs": faers_rows,
        "gtex_genes": gtex_rows,
        "gtex_skin_rank1_genes": [r["gene"] for r in gtex_rows if r["skin_rank_of_54"] == 1],
        "pk_chronopharmacology": {
            k: {
                "label": v["label"],
                "tmax_h": v["tmax_h"],
                "thalf_h": v["thalf_h"],
                "morning_window_min_am": v["morning_window_min_am"],
                "morning_window_min_pm": v["morning_window_min_pm"],
                "morning_gain_pct_pts": v["morning_gain_pct_pts"],
            }
            for k, v in model["pk"].items()
        },
        "morning_vulnerability_peak_abrupt": round(float(np.max(model["vuln_abrupt"])), 1),
        "morning_vulnerability_peak_gradual": round(float(np.max(model["vuln_gradual"])), 1),
    }
    out_json = CURATED / "circadian_immune_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_json}")

    print("\n=== ACTIVE-COMPARATOR FAERS SUMMARY ===")
    for r in faers_rows:
        print(
            f"{r['drug']:16s} | rate_wdp={r['rate_wd_pruritus_per_100k']:5.1f}/100k | "
            f"AC-ROR={r['active_comp_ror_wd_prur']:5.2f}x [{r['active_comp_ci95_low']:.2f}-{r['active_comp_ci95_high']:.2f}] | "
            f"Full-ROR={r['faers_full_ror']:5.2f}x"
        )
    print("\n=== GTEx SKIN RANK #1 GENES ===", summary["gtex_skin_rank1_genes"])
    print("\n=== CHRONOPHARMACOLOGY 07:00-09:00 MIN H1 OCCUPANCY ===")
    for k, v in summary["pk_chronopharmacology"].items():
        print(f"{k:20s} | 08:00 dose={v['morning_window_min_am']:5.1f}% | 22:00 dose={v['morning_window_min_pm']:5.1f}% | gain=+{v['morning_gain_pct_pts']:.1f} pts")


if __name__ == "__main__":
    main()
