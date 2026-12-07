#!/usr/bin/env python3
"""Step 11 (v0.3) — Head-to-Head Evaluation of Flexible Boltz-2 (MIT) 3D Co-Folding
& Affinity Prediction vs. Rigid AutoDock Vina on Human MRGPRX2 (Investigation 06).

Evaluates:
  1. Exact n=70 experimental ChEMBL MRGPRX2 benchmark (33 actives vs 37 inactives):
     ROC-AUC, PR-AUC, paired bootstrap delta-AUC (10,000 resamples), Mann-Whitney p-values,
     and Spearman correlation vs experimental pChEMBL.
  2. Flexible 3D co-folding audit of all 18 strict v0.1 Pareto repurposing candidates,
     4 literature coumarin/flavonoid antagonists, and the (R)-ZINC-3573 cryo-EM control.
  3. Generates Figure 6 (`fig6_boltz2_flexible_vs_vina.png`, 300 DPI), curated CSV/JSON
     tables, and compact flexible 3D PDB payloads for `docs/mrgprx2-screen/`.

Strict computational research software only — never clinical advice.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
FIGURES = ROOT / "figures"
WEB_DATA = REPO_ROOT / "docs" / "mrgprx2-screen" / "data"
CIF_DIR = ROOT / "data" / "structures" / "boltz2_cifs"
FIGURES.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        vals.append(float(roc_auc_score(yb, s[idx])))
    return auc, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_delta_auc(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    diff_obs = float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b))
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        diffs.append(float(roc_auc_score(yb, s_a[idx]) - roc_auc_score(yb, s_b[idx])))
    arr = np.asarray(diffs)
    p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "delta_auc": round(diff_obs, 4),
        "ci_lo": round(float(np.percentile(arr, 2.5)), 4),
        "ci_hi": round(float(np.percentile(arr, 97.5)), 4),
        "p_two_sided": round(min(1.0, p_two), 4),
    }


def mmcif_to_compact_pdb(cif_text: str) -> str:
    """Convert a Boltz-2 mmCIF complex (heavy atoms only) into compact PDB format for 3Dmol.js."""
    cols: list[str] = []
    in_loop = False
    out_lines: list[str] = []
    serial = 1
    for raw in cif_text.splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1])
            in_loop = True
            continue
        if in_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                in_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            elem = rec.get("type_symbol", "").upper()
            if elem == "H":
                continue
            group = rec.get("group_PDB", "ATOM")
            chain = rec.get("auth_asym_id", rec.get("label_asym_id", "A"))[:1]
            aname = rec.get("label_atom_id", rec.get("auth_atom_id", "CA")).strip('"')
            resname = rec.get("label_comp_id", rec.get("auth_comp_id", "LIG"))[:3]
            try:
                resseq = int(rec.get("auth_seq_id", rec.get("label_seq_id", "1")))
                x = float(rec["Cartn_x"])
                y = float(rec["Cartn_y"])
                z = float(rec["Cartn_z"])
                bfac = float(rec.get("B_iso_or_equiv", "50.0"))
            except ValueError:
                continue
            record = "HETATM" if (chain == "B" or group == "HETATM") else "ATOM  "
            # Keep full backbone (N,CA,C,O) for 3D ribbon, full sidechains for key MRGPRX2 pocket residues, and all ligand atoms
            if record == "ATOM  " and resseq not in (164, 170, 184, 243, 244, 247, 248) and aname not in ("N", "CA", "C", "O"):
                continue
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:<4s}"
            out_lines.append(
                f"{record}{serial:5d} {aname_fmt} {resname:>3s} {chain}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {elem:>2s}"
            )
            serial += 1
    out_lines.append("END")
    return "\n".join(out_lines)


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def main() -> None:
    setup_mpl()

    manifest = json.loads((CURATED / "boltz2_manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((CURATED / "boltz2_runtime_meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (CURATED / "boltz2_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["roles_str"] = df["roles"].apply(lambda r: "|".join(r))
    df.to_csv(CURATED / "boltz2_mrgprx2_all_results.csv", index=False)
    print(f"[load] Loaded {len(df)} Boltz-2 complexes (expected {manifest['n_unique_complexes']})")

    # 1. Head-to-Head on exact ChEMBL experimental MRGPRX2 benchmark
    bench = df[df["roles"].apply(lambda r: "chembl_exp_benchmark" in r)].dropna(subset=["exp_target", "vina_ens_mean", "boltz_pic50"]).copy()
    y = bench["exp_target"].astype(int).to_numpy()
    s_vina = -bench["vina_ens_mean"].to_numpy()
    s_prob = bench["affinity_probability_binary"].to_numpy()
    s_pic50 = bench["boltz_pic50"].to_numpy()
    s_iptm = bench["iptm"].to_numpy()
    # Rank-averaged consensus of Vina + Boltz-2 P(bind)
    r_vina = stats.rankdata(s_vina) / len(s_vina)
    r_boltz = stats.rankdata(s_prob) / len(s_prob)
    s_cons = 0.5 * (r_vina + r_boltz)

    metrics = {}
    for key, label, score in [
        ("vina_ensemble", "Rigid Vina Ensemble (7S8O+7VDH)", s_vina),
        ("boltz2_prob", "Flexible Boltz-2 P(bind)", s_prob),
        ("boltz2_pic50", "Flexible Boltz-2 pIC50", s_pic50),
        ("boltz2_iptm", "Flexible Boltz-2 ipTM", s_iptm),
        ("consensus_vina_boltz2", "Consensus (Vina + Boltz-2 Rank)", s_cons),
    ]:
        auc, lo, hi = bootstrap_auc(y, score)
        ap = float(average_precision_score(y, score))
        _, mw_p = stats.mannwhitneyu(score[y == 1], score[y == 0], alternative="greater")
        metrics[key] = {
            "label": label,
            "roc_auc": round(auc, 4),
            "roc_auc_ci95": [round(lo, 4), round(hi, 4)],
            "pr_auc": round(ap, 4),
            "mannwhitney_p_one_sided": float(mw_p),
            "active_median": round(float(np.median(score[y == 1])), 4),
            "inactive_median": round(float(np.median(score[y == 0])), 4),
        }
        print(f"  {label:36s}: AUC={auc:.4f} [{lo:.3f}, {hi:.3f}] | PR-AUC={ap:.3f} | MW p={mw_p:.4g}")

    delta_prob = paired_bootstrap_delta_auc(y, s_prob, s_vina)
    delta_pic50 = paired_bootstrap_delta_auc(y, s_pic50, s_vina)
    delta_cons = paired_bootstrap_delta_auc(y, s_cons, s_vina)
    print("  Paired dAUC (Boltz2 P(bind) - Vina):", delta_prob)
    print("  Paired dAUC (Boltz2 pIC50   - Vina):", delta_pic50)
    print("  Paired dAUC (Consensus      - Vina):", delta_cons)

    # Quantitative pChEMBL correlation among experimental compounds with measured pChEMBL
    act_p = bench.dropna(subset=["exp_pchembl"])
    rho_boltz_pchembl, p_boltz_pchembl = stats.spearmanr(act_p["exp_pchembl"], act_p["boltz_pic50"]) if len(act_p) >= 5 else (0.0, 1.0)
    rho_vina_pchembl, p_vina_pchembl = stats.spearmanr(act_p["exp_pchembl"], -act_p["vina_ens_mean"]) if len(act_p) >= 5 else (0.0, 1.0)
    print(f"  pChEMBL Spearman (n={len(act_p)}): Boltz-2 rho={rho_boltz_pchembl:+.3f} (p={p_boltz_pchembl:.3g}) vs Vina rho={rho_vina_pchembl:+.3f} (p={p_vina_pchembl:.3g})")

    # 2. Pareto 18 + Literature/Co-Crystal Scorecard
    pareto_df = df[df["roles"].apply(lambda r: "pareto_candidate" in r)].sort_values("pareto_rank").copy()
    lit_df = df[df["roles"].apply(lambda r: ("cocrystal_agonist" in r) or ("literature_antagonist" in r))].copy()

    # Check flexible pocket retention (any ligand atom <= 5.0 A from Glu164/Asp184 & ipTM >= 0.70)
    pareto_df["pocket_retained_5a"] = pareto_df["boltz_dist_any_dyad_a"].fillna(99.0) <= 5.0
    pareto_df["high_conf_iptm"] = pareto_df["iptm"] >= 0.70
    pareto_df.to_csv(CURATED / "boltz2_pareto18_scorecard.csv", index=False)

    # 3. Extract flexible 3D PDB payloads for browser 3Dmol.js viewer
    tar_path = CURATED / "boltz2_top_cifs.tar.gz"
    poses_3d: dict[str, Any] = {}
    if tar_path.exists():
        CIF_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(CIF_DIR)

        # Select co-crystal + top literature + top 8 Pareto candidates ranked by Boltz-2 P(bind)
        top_pareto_ids = pareto_df.sort_values("affinity_probability_binary", ascending=False)["boltz_id"].head(8).tolist()
        # Always include Dicumarol, Calcipotriene, Indapamide, Dolutegravir, Tucidinostat if present
        for must_name in ["DICUMAROL", "CALCIPOTRIENE", "INDAPAMIDE", "DOLUTEGRAVIR SODIUM", "TUCIDINOSTAT"]:
            m = pareto_df[pareto_df["pref_name"].str.upper() == must_name]["boltz_id"].tolist()
            for bid in m:
                if bid not in top_pareto_ids:
                    top_pareto_ids.append(bid)
        selected_ids = lit_df["boltz_id"].tolist() + top_pareto_ids[:10]
        by_bid = {r["boltz_id"]: r for r in rows}
        for bid in selected_ids:
            cif_file = CIF_DIR / f"{bid}_model_0.cif"
            if not cif_file.exists():
                continue
            r = by_bid[bid]
            pdb_str = mmcif_to_compact_pdb(cif_file.read_text(encoding="utf-8"))
            poses_3d[bid] = {
                "boltz_id": bid,
                "mol_id": r["mol_id"],
                "pref_name": r["pref_name"],
                "roles": r["roles"],
                "boltz_pic50": r["boltz_pic50"],
                "affinity_probability_binary": r["affinity_probability_binary"],
                "iptm": r["iptm"],
                "complex_plddt": r["complex_plddt"],
                "vina_ens_mean": r["vina_ens_mean"],
                "boltz_dist_any_dyad_a": r["boltz_dist_any_dyad_a"],
                "boltz_dist_N_dyad_a": r["boltz_dist_N_dyad_a"],
                "pdb": pdb_str,
            }
        (WEB_DATA / "boltz2_poses_3d.json").write_text(json.dumps(poses_3d), encoding="utf-8")
        print(f"[3d] Exported {len(poses_3d)} flexible 3D Boltz-2 complexes -> docs/mrgprx2-screen/data/boltz2_poses_3d.json")

    # 4. Generate Publication-Grade 300-DPI Figure 6
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), gridspec_kw={"width_ratios": [1.0, 1.05, 1.25]})

    # Panel A: Head-to-Head ROC Curves (n=70 experimental ChEMBL MRGPRX2)
    ax = axes[0]
    curves = [
        ("vina_ensemble", s_vina, "#7f8c8d", "--", 2.0),
        ("boltz2_prob", s_prob, "#c0392b", "-", 2.5),
        ("boltz2_pic50", s_pic50, "#e67e22", "-.", 2.0),
        ("consensus_vina_boltz2", s_cons, "#2980b9", "-", 2.3),
    ]
    for key, sc, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(y, sc)
        m = metrics[key]
        short = {
            "vina_ensemble": "Rigid Vina",
            "boltz2_prob": "Boltz-2 P(bind)",
            "boltz2_pic50": "Boltz-2 pIC50",
            "consensus_vina_boltz2": "Consensus (Vina+B2)",
        }[key]
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{short}: {m['roc_auc']:.3f} [{m['roc_auc_ci95'][0]:.2f}–{m['roc_auc_ci95'][1]:.2f}]")
    ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle=":", linewidth=1.1, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(
        f"A. ChEMBL MRGPRX2 Benchmark (n={len(bench)}, {int(y.sum())} Act)\n"
        f"ΔAUC (Boltz-2 P − Vina) = {delta_prob['delta_auc']:+.3f} (p = {delta_prob['p_two_sided']:.3f})"
    )
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel B: Rigid Vina vs Flexible Boltz-2 pIC50 across all 92 complexes
    ax = axes[1]
    inact = bench[bench["exp_target"] == 0]
    act = bench[bench["exp_target"] == 1]
    ax.scatter(inact["vina_ens_mean"], inact["boltz_pic50"], color="#95a5a6", alpha=0.65, s=34, label=f"ChEMBL Inactives (n={len(inact)})", zorder=2)
    ax.scatter(act["vina_ens_mean"], act["boltz_pic50"], color="#c0392b", alpha=0.82, s=42, edgecolors="white", linewidth=0.4, label=f"ChEMBL Actives (n={len(act)})", zorder=3)
    ax.scatter(pareto_df["vina_ens_mean"], pareto_df["boltz_pic50"], color="#2980b9", marker="D", s=46, edgecolors="black", linewidth=0.5, label=f"v0.1 Pareto Candidates (n={len(pareto_df)})", zorder=4)
    ax.scatter(lit_df["vina_ens_mean"], lit_df["boltz_pic50"], color="#27ae60", marker="^", s=68, edgecolors="black", linewidth=0.6, label=f"Lit Antag / 7S8O Ctrl (n={len(lit_df)})", zorder=5)

    # Annotate key landmarks cleanly in open whitespace (x-axis inverted: -5 left, -9.5 right)
    label_targets = [
        (lit_df[lit_df["boltz_id"] == "lit_zinc3573"], "(R)-ZINC-3573", (-5.95, 6.42)),
        (lit_df[lit_df["boltz_id"] == "lit_osthole"], "Osthole", (-5.75, 4.22)),
        (pareto_df.sort_values("boltz_pic50", ascending=False).head(1), None, (-8.45, 6.82)),
        (pareto_df[pareto_df["pref_name"].str.upper() == "CALCIPOTRIENE"], "Calcipotriene", (-8.52, 5.95)),
        (pareto_df[pareto_df["pref_name"].str.upper() == "DICUMAROL"], "Dicumarol", (-8.55, 5.02)),
    ]
    seen_lbl = set()
    for sub_df, forced_lbl, xy_txt in label_targets:
        if len(sub_df) == 0:
            continue
        r0 = sub_df.iloc[0]
        lbl = forced_lbl or r0["pref_name"].title().split()[0]
        if lbl in seen_lbl:
            continue
        seen_lbl.add(lbl)
        ax.annotate(
            lbl, (r0["vina_ens_mean"], r0["boltz_pic50"]),
            xytext=xy_txt, textcoords="data", fontsize=7.8, fontweight="bold",
            ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.9},
            color="#1a252f", arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.85},
            zorder=7,
        )
    ax.invert_xaxis()  # More negative kcal/mol = stronger Vina binding to the right
    ax.set_xlabel("Rigid Vina Ensemble Score (kcal/mol; → stronger)")
    ax.set_ylabel("Flexible Boltz-2 Predicted pIC50 (→ stronger)")
    r_vb, p_vb = stats.spearmanr(-df["vina_ens_mean"].dropna(), df.loc[df["vina_ens_mean"].notna(), "boltz_pic50"])
    ax.set_title(f"B. Rigid Docking vs. Flexible Co-Folding (n={len(df)})\nSpearman ρ = {r_vb:+.3f} (p = {p_vb:.3g})")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

    # Panel C: Flexible 3D Scorecard for all 18 Strict Pareto Candidates + Co-Crystal/Lit Controls
    ax = axes[2]
    sc_df = pd.concat([
        lit_df[["pref_name", "affinity_probability_binary", "boltz_pic50", "iptm", "boltz_dist_any_dyad_a", "roles_str"]],
        pareto_df[["pref_name", "affinity_probability_binary", "boltz_pic50", "iptm", "boltz_dist_any_dyad_a", "roles_str"]],
    ], ignore_index=True)
    sc_df["short_name"] = sc_df["pref_name"].apply(lambda s: s if "ZINC" in s else s.title().split()[0])
    sc_df = sc_df.sort_values("affinity_probability_binary", ascending=True).reset_index(drop=True)
    y_sc = np.arange(len(sc_df))
    colors_sc = [
        "#8e44ad" if "cocrystal" in r else ("#27ae60" if "literature" in r else "#2980b9")
        for r in sc_df["roles_str"]
    ]
    ax.barh(y_sc, sc_df["affinity_probability_binary"], color=colors_sc, alpha=0.82, height=0.68)
    for i, row in sc_df.iterrows():
        dy = row["boltz_dist_any_dyad_a"]
        dy_s = f"{dy:.1f}Å" if pd.notna(dy) else "n/a"
        ax.text(
            min(0.99, row["affinity_probability_binary"] + 0.015), i,
            f"pIC50={row['boltz_pic50']:.1f} | ipTM={row['iptm']:.2f} | {dy_s}",
            va="center", ha="left", fontsize=7.1, color="#2c3e50",
        )
    ax.set_yticks(y_sc)
    ax.set_yticklabels(sc_df["short_name"], fontsize=7.8)
    ax.set_xlim(0.0, 1.08)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Boltz-2 Binding Probability P(bind)")
    ax.set_title("C. 18 Pareto Candidates & Lit/7S8O Controls\n(Purple=7S8O Agonist, Green=Lit Antag, Blue=Pareto)")

    fig.suptitle(
        f"MRGPRX2 Virtual Screen v0.3 — Flexible Boltz-2 (v{meta['boltz_version']}, MIT) vs. Rigid AutoDock Vina ({meta['gpu_name']})",
        fontsize=11.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig6_path = FIGURES / "fig6_boltz2_flexible_vs_vina.png"
    fig.savefig(fig6_path, dpi=300)
    plt.close(fig)

    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            return None if not np.isfinite(obj) else float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj

    summary = _clean_json({
        "schema_version": "06-mrgprx2-boltz2-v0.3",
        "runtime": meta,
        "n_complexes_completed": len(df),
        "n_benchmark": len(bench),
        "n_benchmark_actives": int(y.sum()),
        "benchmark_metrics": metrics,
        "paired_delta_auc_vs_vina": {
            "boltz2_prob": delta_prob,
            "boltz2_pic50": delta_pic50,
            "consensus": delta_cons,
        },
        "pchembl_spearman": {
            "n": len(act_p),
            "boltz2_rho": round(float(rho_boltz_pchembl), 4),
            "boltz2_p": float(p_boltz_pchembl),
            "vina_rho": round(float(rho_vina_pchembl), 4),
            "vina_p": float(p_vina_pchembl),
        },
        "vina_vs_boltz2_all_spearman": {"rho": round(float(r_vb), 4), "p": float(p_vb)},
        "pareto18_pocket_retained_5a": int(pareto_df["pocket_retained_5a"].sum()),
        "pareto18_high_conf_iptm_0p70": int(pareto_df["high_conf_iptm"].sum()),
        "controls_and_pareto": sc_df.sort_values("affinity_probability_binary", ascending=False).to_dict(orient="records"),
        "benchmark_points": bench[
            ["boltz_id", "mol_id", "pref_name", "exp_target", "exp_pchembl", "vina_ens_mean", "boltz_pic50", "affinity_probability_binary", "iptm", "boltz_dist_any_dyad_a"]
        ].to_dict(orient="records"),
    })
    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    (CURATED / "boltz2_vs_vina_summary.json").write_text(summary_text, encoding="utf-8")
    (WEB_DATA / "boltz2_vs_vina_summary.json").write_text(summary_text, encoding="utf-8")
    print(f"[done] Saved boltz2_vs_vina_summary.json, Fig 6 ({fig6_path}), and web app payloads!")


if __name__ == "__main__":
    main()
