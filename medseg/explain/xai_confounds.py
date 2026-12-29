"""Are the audit findings explained by region size or by sampling noise?

Two things can make a subgroup or per-tissue pattern look real when it is not:

  * Region size. Deletion hides the top 10% and 30% of the image. If the explained region is
    smaller than that, both the map and the region-random baseline remove all of it and differ
    only in the background pixels that follow. Larger regions also give more stable maps, and
    dark tiles contain larger regions than bright ones.
  * Small groups. Each tissue has only a few dozen images, so its correlation with Dice moves
    around by chance.

This script runs the checks for both, from the saved per-image rows (no model or GPU needed):

    1  secondary measures   gain over fully random pixels, gain over region-random pixels in images
                            whose region covers at least 30% of the tile, median localization enrichment
    2  stain effect         dark minus bright: raw, adjusted for copying, and adjusted for copying and
                            region size (map stability); raw and adjusted for region size (LRP agreement)
    3  stain correlations   is the stability-Dice correlation different in dark and bright tiles?
                            (Fisher z test)
    4  tissue heterogeneity does a signal's correlation with Dice vary across tissues by more than
                            sampling error? (Cochran's Q on Fisher-transformed Spearman correlations)

Run:
    python -m medseg.explain.xai_confounds --root results --out results/replication
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from medseg.explain.xai_analysis import METHODS, boot_ci
from medseg.explain.xai_replication import STUDIES, load_study

LARGE_REGION = 0.30          # the largest deleted fraction: above it the baseline stays inside the region
SPEARMAN_VAR = 1.06          # variance of a Fisher-transformed Spearman rho is about 1.06 / (n - 3)
STABILITY, COPYING = "stab_rho|cam@dec", "agree_logit|cam@dec"

# The twelve label-free signals of the explorer.
SIGNALS = ("entropy_region", "stain_pred_dice", "stab_rho|hires@enc4", "stab_rho|cam@dec", "stab_rho|lrp",
           "agree|cam-hires", "agree|cam-gxi", "agree_logit|hires@dec", "agree_logit|lrp", "conc|hires@enc4",
           "del_gain_region|hires@enc4", "del_gain_region|lrp")


def secondary_measures(df: pd.DataFrame) -> pd.DataFrame:
    """One row per map: gain over fully random, gain in large-region images, median enrichment."""
    large = df[df["region_frac"] >= LARGE_REGION]
    rows = []
    for m in METHODS:
        if f"del_gain_region|{m}" not in df:
            continue
        r = {"method": m}
        for name, d, col in (("gain_vs_random", df, f"del_gain_global|{m}"),
                             ("gain_vs_region_random_large", large, f"del_gain_region|{m}")):
            ci = boot_ci(d[col])
            r.update({name: ci["mean"], f"{name}_lo": ci["lo"], f"{name}_hi": ci["hi"], f"{name}_n": ci["n"]})
        r["enrichment_median"] = float(df[f"loc_enrich|{m}"].median())
        rows.append(r)
    return pd.DataFrame(rows)


def dark_effect(df: pd.DataFrame, col: str, covariates: Sequence[str] = (), n: int = 1000,
                seed: int = 0) -> Optional[Dict[str, float]]:
    """Dark-minus-bright difference in `col` from least squares on [1, is_dark, *covariates]."""
    d = df[df["brightness"].isin(["dark", "bright"])][["brightness", col, *covariates]].dropna()
    dark = (d["brightness"] == "dark").astype(float).values
    if dark.sum() < 8 or dark.sum() == len(d):
        return None
    y = d[col].values.astype(float)
    X = np.column_stack([np.ones(len(d)), dark] + [d[c].values.astype(float) for c in covariates])

    def coef(idx):
        return np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][1]

    rng = np.random.RandomState(seed)
    bs = [coef(rng.randint(0, len(d), len(d))) for _ in range(n)]
    return {"effect": float(coef(np.arange(len(d)))), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n_dark": int(dark.sum()), "n_bright": int(len(d) - dark.sum())}


def fisher_z(x: pd.Series, y: pd.Series) -> Tuple[float, float, float]:
    """Spearman rho, its Fisher transform, and the sampling variance of the transform."""
    ok = x.notna() & y.notna()
    rho = float(stats.spearmanr(x[ok], y[ok])[0])
    return rho, float(np.arctanh(rho)), SPEARMAN_VAR / (int(ok.sum()) - 3)


def compare_stain_correlations(df: pd.DataFrame, col: str = STABILITY) -> Dict[str, float]:
    """Two-sided Fisher z test: is corr(col, Dice) the same in dark and in bright images?"""
    (rd, zd, vd), (rb, zb, vb) = (fisher_z(g[col], g["dice_c"]) for g in
                                  (df[df["brightness"] == "dark"], df[df["brightness"] == "bright"]))
    z = (zd - zb) / np.sqrt(vd + vb)
    return {"rho_dark": rd, "rho_bright": rb, "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def tissue_heterogeneity(df: pd.DataFrame, signals: Sequence[str] = SIGNALS, min_n: int = 12) -> pd.DataFrame:
    """Cochran's Q per signal. Small p: the correlation with Dice really differs between tissues."""
    signals = [s for s in signals if s in df]
    rows = []
    for s in signals:
        z, w, rho = [], [], {}
        for tissue, g in df.groupby("tissue"):
            if (g[s].notna() & g["dice_c"].notna()).sum() < min_n:
                continue
            r, zi, var = fisher_z(g[s], g["dice_c"])
            rho[tissue] = r; z.append(zi); w.append(1 / var)
        z, w = np.array(z), np.array(w)
        q = float((w * (z - (w * z).sum() / w.sum()) ** 2).sum())
        p = float(stats.chi2.sf(q, len(z) - 1))
        lo, hi = min(rho, key=rho.get), max(rho, key=rho.get)
        rows.append({"signal": s, "rho_all": fisher_z(df[s], df["dice_c"])[0], "n_tissues": len(z),
                     "rho_min": rho[lo], "tissue_min": lo, "rho_max": rho[hi], "tissue_max": hi,
                     "Q": q, "p": p, "p_bonferroni": min(1.0, p * len(signals))})
    return pd.DataFrame(rows)


def stain_checks(df: pd.DataFrame) -> Dict[str, object]:
    dark, bright = (df[df["brightness"] == b] for b in ("dark", "bright"))
    ok = df[df["brightness"].isin(["dark", "bright"])]
    return {
        "region_frac_median": {"dark": float(dark["region_frac"].median()), "bright": float(bright["region_frac"].median())},
        "rho_region_frac_stability": float(ok["region_frac"].corr(ok[STABILITY], method="spearman")),
        "stability_raw": dark_effect(df, STABILITY),
        "stability_adj_copying": dark_effect(df, STABILITY, [COPYING]),
        "stability_adj_copying_region": dark_effect(df, STABILITY, [COPYING, "region_frac"]),
        "lrp_agreement_mean": {"dark": float(dark["agree_logit|lrp"].mean()), "bright": float(bright["agree_logit|lrp"].mean())},
        "lrp_agreement_raw": dark_effect(df, "agree_logit|lrp"),
        "lrp_agreement_adj_region": dark_effect(df, "agree_logit|lrp", ["region_frac"]),
        "stability_dice_correlation": compare_stain_correlations(df),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results", help="folder that holds the run folders (results or outputs)")
    ap.add_argument("--out", default="results/replication")
    ap.add_argument("--studies", default="A,B,C,D")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tables, summary, frames = [], {}, {}
    for k in a.studies.split(","):
        spec = dict(STUDIES[k], run=str(Path(a.root) / Path(STUDIES[k]["run"]).name))
        df = load_study(spec)
        if df.empty:
            print(f"[confounds] study {k}: no rows under {spec['run']}, skipped")
            continue
        frames[k] = df
        tables.append(secondary_measures(df).assign(study=k))
        summary[k] = {"n": int(len(df)), "n_large_region": int((df["region_frac"] >= LARGE_REGION).sum()), **stain_checks(df)}
        s = summary[k]
        print(f"[confounds] {k}: n={s['n']} large={s['n_large_region']} dark effect on stability "
              + " -> ".join(f"{s[c]['effect']:+.3f} ({s[c]['lo']:+.3f}, {s[c]['hi']:+.3f})"
                            for c in ("stability_raw", "stability_adj_copying", "stability_adj_copying_region")))
    if not tables:
        raise SystemExit(f"No audit rows found under {a.root}")
    t = pd.concat(tables, ignore_index=True)
    t[["study"] + [c for c in t if c != "study"]].round(4).to_csv(out / "secondary_measures.csv", index=False)
    (out / "stain_confounds.json").write_text(json.dumps(summary, indent=2) + "\n")
    if "A" in frames:             # only Study A is large enough per tissue and shown in the explorer's atlas
        h = tissue_heterogeneity(frames["A"])
        h.round(4).to_csv(out / "tissue_heterogeneity.csv", index=False)
        print(h[["signal", "rho_all", "rho_min", "rho_max", "Q", "p", "p_bonferroni"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
