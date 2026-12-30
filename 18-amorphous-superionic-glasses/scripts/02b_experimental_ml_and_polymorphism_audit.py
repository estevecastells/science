#!/usr/bin/env python3
"""
Module 02b — Zero-Leakage Experimental SSE Composition-ML & Polymorphism-Variance Audit.

Analyzes the strictly verified room-temperature (15-35 C, non-missing temperature)
experimental SSE measurements harvested in Module 01 (OBELiX 2026 + Iwakiri Dec 2026)
to answer two foundational questions:
  1. How predictable is room-temperature ionic conductivity from composition alone
     under strict zero-leakage GroupKFold by reduced formula AND by chemical system (chemsys),
     with 500x bootstrap 95% CIs and permuted-label nulls?
  2. What is the empirical "Polymorphism Ceiling" — how many orders of magnitude does
     real experimental room-temperature conductivity vary for the IDENTICAL chemical
     formula across crystalline vs. disordered/amorphous polymorphs?

This rigorously quantifies why static composition ML cannot discover amorphous superionic
glasses and motivates dynamic atomistic melt-quench MLIP-MD (Module 03).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
CURATED_DIR = ROOT / "data" / "curated"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

ANION_POL = {"F": 1.04, "O": 2.40, "Cl": 3.66, "Br": 4.77, "I": 7.10, "S": 6.50, "Se": 7.50, "N": 3.00, "H": 1.50}
MOBILE_IONS = {"Li", "Na", "K", "Mg", "Ca", "Zn", "Ag", "Cu"}


def featurize_formula(formula: str) -> dict[str, float]:
    """Deterministic Magpie-inspired elemental composition descriptors (zero structure leakage)."""
    comp = Composition(formula)
    fracs = comp.fractional_composition.get_el_amt_dict()
    masses, enegs, radii, rows, groups, mendeleevs, pols = [], [], [], [], [], [], []
    weights = []

    mobile_frac = 0.0
    halide_frac = 0.0
    oxide_frac = 0.0
    sulfide_frac = 0.0
    poly_former_frac = 0.0
    mean_anion_pol_num = 0.0
    anion_frac = 0.0

    for sym, f in fracs.items():
        el = Element(sym)
        w = float(f)
        weights.append(w)
        masses.append(float(el.atomic_mass))
        enegs.append(float(el.X) if el.X is not None and not math.isnan(el.X) else 1.8)
        rad = float(el.atomic_radius) if el.atomic_radius is not None else 1.4
        radii.append(rad)
        rows.append(float(el.row))
        groups.append(float(el.group))
        mendeleevs.append(float(el.mendeleev_no))
        p_val = ANION_POL.get(sym, 0.0)
        pols.append(p_val)

        if sym in MOBILE_IONS:
            mobile_frac += w
        if sym in {"F", "Cl", "Br", "I"}:
            halide_frac += w
        if sym == "O":
            oxide_frac += w
        if sym in {"S", "Se", "Te"}:
            sulfide_frac += w
        if sym in {"B", "P", "Si"}:
            poly_former_frac += w
        if sym in ANION_POL:
            anion_frac += w
            mean_anion_pol_num += w * ANION_POL[sym]

    w_arr = np.asarray(weights, dtype=float)
    w_arr /= np.sum(w_arr)

    def _stats(vals: list[float], prefix: str) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        mean = float(np.sum(w_arr * arr))
        var = float(np.sum(w_arr * (arr - mean) ** 2))
        return {
            f"{prefix}_mean": mean,
            f"{prefix}_std": math.sqrt(max(var, 0.0)),
            f"{prefix}_min": float(np.min(arr)),
            f"{prefix}_max": float(np.max(arr)),
            f"{prefix}_range": float(np.max(arr) - np.min(arr)),
        }

    feats = {
        "n_elements": float(len(fracs)),
        "mobile_frac": mobile_frac,
        "halide_frac": halide_frac,
        "oxide_frac": oxide_frac,
        "sulfide_frac": sulfide_frac,
        "poly_former_frac": poly_former_frac,
        "anion_frac": anion_frac,
        "mean_anion_pol": mean_anion_pol_num / anion_frac if anion_frac > 1e-6 else 0.0,
        "is_oxyhalide_or_mixed": float(halide_frac > 0 and oxide_frac > 0),
        "is_divalent_carrier": float(("Mg" in fracs) or ("Ca" in fracs) or ("Zn" in fracs)),
        "is_Na_carrier": float("Na" in fracs),
        "is_Li_carrier": float("Li" in fracs),
        "mixing_entropy": float(-np.sum(w_arr * np.log(np.clip(w_arr, 1e-12, 1.0)))),
    }
    feats.update(_stats(masses, "mass"))
    feats.update(_stats(enegs, "eneg"))
    feats.update(_stats(radii, "radius"))
    feats.update(_stats(rows, "row"))
    feats.update(_stats(groups, "group"))
    feats.update(_stats(mendeleevs, "mendeleev"))
    return feats


def bootstrap_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rhos, rmses, maes, aurocs = [], [], [], []
    y_bin = (y_true >= -3.0).astype(int)  # >= 1 mS/cm superionic threshold

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        r, _ = spearmanr(yt, yp)
        if not np.isnan(r):
            rhos.append(float(r))
        rmses.append(float(math.sqrt(mean_squared_error(yt, yp))))
        maes.append(float(mean_absolute_error(yt, yp)))
        yb = y_bin[idx]
        if len(np.unique(yb)) == 2:
            aurocs.append(float(roc_auc_score(yb, yp)))

    rho_pt, rho_p = spearmanr(y_true, y_pred)
    auroc_pt = float(roc_auc_score(y_bin, y_pred)) if len(np.unique(y_bin)) == 2 else float("nan")
    return {
        "spearman_rho": round(float(rho_pt), 4),
        "spearman_ci95": [round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)],
        "spearman_p": float(rho_p),
        "rmse_log10": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "rmse_ci95": [round(float(np.percentile(rmses, 2.5)), 4), round(float(np.percentile(rmses, 97.5)), 4)],
        "mae_log10": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "superionic_1mS_auroc": round(auroc_pt, 4),
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)] if aurocs else [None, None],
    }


def run_grouped_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, split_name: str) -> dict:
    gkf = GroupKFold(n_splits=5)
    models = {
        "RandomForest": lambda: RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "HistGBM": lambda: HistGradientBoostingRegressor(max_depth=6, max_iter=200, learning_rate=0.05, random_state=42),
    }
    oof_preds = {m: np.zeros_like(y, dtype=float) for m in models}
    for tr, te in gkf.split(X, y, groups):
        # Verify zero group leakage
        assert len(set(groups[tr]) & set(groups[te])) == 0
        for mname, factory in models.items():
            mdl = factory()
            mdl.fit(X[tr], y[tr])
            oof_preds[mname][te] = mdl.predict(X[te])

    ens = np.mean(np.vstack(list(oof_preds.values())), axis=0)
    oof_preds["Ensemble_Mean"] = ens

    # Permuted-label null test on the FULL 3-model Ensemble_Mean (strict anti-leakage sanity check!)
    rng_null = np.random.default_rng(777)
    y_perm = rng_null.permutation(y)
    oof_null_models = {m: np.zeros_like(y, dtype=float) for m in models}
    for tr, te in gkf.split(X, y_perm, groups):
        for mname, factory in models.items():
            mdl = factory()
            mdl.fit(X[tr], y_perm[tr])
            oof_null_models[mname][te] = mdl.predict(X[te])
    oof_null_ens = np.mean(np.vstack(list(oof_null_models.values())), axis=0)

    out = {"split": split_name, "n_samples": int(len(y)), "n_groups": int(len(np.unique(groups))), "models": {}}
    for mname, pred in oof_preds.items():
        out["models"][mname] = bootstrap_metrics(y, pred, n_boot=500, seed=42)
    out["permuted_null_Ensemble_Mean"] = bootstrap_metrics(y_perm, oof_null_ens, n_boot=200, seed=99)
    return out


def compute_polymorphism_ceiling(corpus: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """
    Measure empirical room-temperature conductivity spread for identical reduced formulas
    across polymorphs, disorder levels, and synthesis routes.
    """
    grp = corpus.groupby("reduced_formula").agg(
        n_meas=("log10_sigma_rt_S_cm", "count"),
        min_log10=("log10_sigma_rt_S_cm", "min"),
        median_log10=("log10_sigma_rt_S_cm", "median"),
        max_log10=("log10_sigma_rt_S_cm", "max"),
        std_log10=("log10_sigma_rt_S_cm", "std"),
        carrier_ion=("carrier_ion", "first"),
        anion_family=("anion_family", "first"),
    ).reset_index()
    grp["spread_decades"] = grp["max_log10"] - grp["min_log10"]
    multi = grp[grp["n_meas"] >= 2].sort_values("spread_decades", ascending=False).copy()

    # Exact Bayes-floor RMSE of any formula-only predictor on the full multi-measurement subset
    formula_means = corpus.groupby("reduced_formula")["log10_sigma_rt_S_cm"].transform("mean")
    residuals = corpus["log10_sigma_rt_S_cm"] - formula_means
    multi_mask = corpus.groupby("reduced_formula")["log10_sigma_rt_S_cm"].transform("count") >= 2
    irreducible_rmse_all = float(math.sqrt(np.mean(residuals ** 2)))
    irreducible_rmse_multi = float(math.sqrt(np.mean(residuals[multi_mask] ** 2)))

    # Sensitivity audit on strictly DOI-curated OBELiX_2026 subset alone
    ob = corpus[corpus["source_db"] == "OBELiX_2026"].copy()
    ob_multi_mask = ob.groupby("reduced_formula")["log10_sigma_rt_S_cm"].transform("count") >= 2
    ob_means = ob.groupby("reduced_formula")["log10_sigma_rt_S_cm"].transform("mean")
    ob_res = ob["log10_sigma_rt_S_cm"] - ob_means
    ob_rmse_multi = float(math.sqrt(np.mean(ob_res[ob_multi_mask] ** 2))) if ob_multi_mask.any() else float("nan")
    ob_grp = ob.groupby("reduced_formula")["log10_sigma_rt_S_cm"].agg(["count", "min", "max"])
    ob_grp = ob_grp[ob_grp["count"] >= 2]
    ob_spread = ob_grp["max"] - ob_grp["min"]

    summary = {
        "n_formulas_with_ge2_measurements": int(len(multi)),
        "median_within_formula_spread_decades": round(float(multi["spread_decades"].median()), 3),
        "p75_within_formula_spread_decades": round(float(multi["spread_decades"].quantile(0.75)), 3),
        "p90_within_formula_spread_decades": round(float(multi["spread_decades"].quantile(0.90)), 3),
        "n_formulas_spanning_ge2_decades": int((multi["spread_decades"] >= 2.0).sum()),
        "n_formulas_spanning_ge4_decades": int((multi["spread_decades"] >= 4.0).sum()),
        "irreducible_formula_only_rmse_all_rows_log10": round(irreducible_rmse_all, 4),
        "irreducible_formula_only_rmse_multi_rows_log10": round(irreducible_rmse_multi, 4),
        "obelix_only_n_formulas_ge2": int(len(ob_grp)),
        "obelix_only_median_spread_decades": round(float(ob_spread.median()), 3) if len(ob_spread) else None,
        "obelix_only_irreducible_rmse_multi_log10": round(ob_rmse_multi, 4),
        "top15_polymorph_spread_formulas": multi.head(15)[
            ["reduced_formula", "n_meas", "min_log10", "max_log10", "spread_decades", "carrier_ion", "anion_family"]
        ].to_dict(orient="records"),
    }
    return summary, multi


def main() -> None:
    corpus = pd.read_csv(CURATED_DIR / "experimental_sse_corpus.csv")
    print(f"[02b] Loaded experimental RT SSE corpus: {len(corpus)} rows, {corpus['reduced_formula'].nunique()} unique formulas")

    # 1. Polymorphism Ceiling Audit (exact empirical spread for identical formulas)
    poly_summary, poly_df = compute_polymorphism_ceiling(corpus)
    poly_df.to_csv(PROC_DIR / "experimental_polymorphism_spread.csv", index=False)

    # 2. Collapse to 1 median RT value per unique reduced formula for clean zero-leakage CV
    agg = corpus.groupby("reduced_formula").agg(
        log10_sigma_median=("log10_sigma_rt_S_cm", "median"),
        n_meas=("log10_sigma_rt_S_cm", "count"),
        carrier_ion=("carrier_ion", "first"),
        anion_family=("anion_family", "first"),
    ).reset_index()
    agg["chemsys"] = agg["reduced_formula"].apply(lambda f: "-".join(sorted(el.symbol for el in Composition(f).elements)))

    feat_rows = [featurize_formula(f) for f in agg["reduced_formula"]]
    feat_df = pd.DataFrame(feat_rows)
    X = feat_df.to_numpy(dtype=float)
    y = agg["log10_sigma_median"].to_numpy(dtype=float)

    cv_formula = run_grouped_cv(X, y, agg["reduced_formula"].to_numpy(), "GroupKFold_by_ReducedFormula")
    cv_chemsys = run_grouped_cv(X, y, agg["chemsys"].to_numpy(), "GroupKFold_by_ChemSys")

    # Score our 96-system library with the exact 3-model Ensemble_Mean (RF + ET + HistGBM)
    lib = pd.read_csv(CURATED_DIR / "amorphous_glass_library_96.csv")
    X_lib = pd.DataFrame([featurize_formula(f) for f in lib["reduced_formula"]]).to_numpy(dtype=float)
    et_full = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X, y)
    rf_full = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X, y)
    hgb_full = HistGradientBoostingRegressor(max_depth=6, max_iter=200, learning_rate=0.05, random_state=42).fit(X, y)
    pred_ens = (et_full.predict(X_lib) + rf_full.predict(X_lib) + hgb_full.predict(X_lib)) / 3.0
    lib["static_comp_ml_pred_log10_S_cm"] = np.round(pred_ens, 3)
    lib["static_comp_ml_pred_mS_cm"] = np.round(10.0 ** (lib["static_comp_ml_pred_log10_S_cm"] + 3.0), 5)
    lib[["candidate_id", "track", "reduced_formula", "phase_state", "static_comp_ml_pred_log10_S_cm", "static_comp_ml_pred_mS_cm"]].to_csv(
        PROC_DIR / "static_composition_ml_baseline_96.csv", index=False
    )

    # Specifically inspect what static ML predicts for c-NaTaOCl4 vs a-NaTaOCl4 (identical formula -> IDENTICAL blind prediction!)
    ntoc = lib[lib["candidate_id"].isin(["CAL_01_a_NaTaOCl4", "CAL_02_c_NaTaOCl4"])][
        ["candidate_id", "phase_state", "static_comp_ml_pred_mS_cm"]
    ].to_dict(orient="records")

    report = {
        "n_corpus_rt_records": int(len(corpus)),
        "n_unique_formulas": int(len(agg)),
        "n_unique_chemsys": int(agg["chemsys"].nunique()),
        "n_descriptors": int(feat_df.shape[1]),
        "descriptor_names": list(feat_df.columns),
        "polymorphism_ceiling": poly_summary,
        "cv_by_formula": cv_formula,
        "cv_by_chemsys": cv_chemsys,
        "anti_crystal_blindness_proof": ntoc,
    }
    out_json = PROC_DIR / "module02b_experimental_ml_audit.json"
    out_json.write_text(json.dumps(report, indent=2))

    print("\n=== Module 02b Experimental Polymorphism Ceiling & Zero-Leakage ML Audit ===")
    print(f"Descriptors: {feat_df.shape[1]} elemental composition features")
    print(f"Formulas with >=2 RT measurements: {poly_summary['n_formulas_with_ge2_measurements']} (OBELiX-only: {poly_summary['obelix_only_n_formulas_ge2']})")
    print(f"Within-formula RT conductivity spread: median = {poly_summary['median_within_formula_spread_decades']} decades | 90th pct = {poly_summary['p90_within_formula_spread_decades']} decades | >=2 decades: {poly_summary['n_formulas_spanning_ge2_decades']} formulas!")
    print(f"Irreducible formula-only RMSE on multi-meas rows: {poly_summary['irreducible_formula_only_rmse_multi_rows_log10']} log10 units (OBELiX-only: {poly_summary['obelix_only_irreducible_rmse_multi_log10']})")
    print(f"Zero-leakage Formula-CV Ensemble:  rho={cv_formula['models']['Ensemble_Mean']['spearman_rho']} (CI {cv_formula['models']['Ensemble_Mean']['spearman_ci95']}), AUROC={cv_formula['models']['Ensemble_Mean']['superionic_1mS_auroc']}, RMSE={cv_formula['models']['Ensemble_Mean']['rmse_log10']} | Null rho={cv_formula['permuted_null_Ensemble_Mean']['spearman_rho']}")
    print(f"Zero-leakage ChemSys-CV Ensemble:  rho={cv_chemsys['models']['Ensemble_Mean']['spearman_rho']} (CI {cv_chemsys['models']['Ensemble_Mean']['spearman_ci95']}), AUROC={cv_chemsys['models']['Ensemble_Mean']['superionic_1mS_auroc']}, RMSE={cv_chemsys['models']['Ensemble_Mean']['rmse_log10']} | Null rho={cv_chemsys['permuted_null_Ensemble_Mean']['spearman_rho']}")
    print(f"Anti-Crystal Blindness Proof (identical 3-model static ML prediction for 10^6x divergent pair): {ntoc}")


if __name__ == "__main__":
    main()
