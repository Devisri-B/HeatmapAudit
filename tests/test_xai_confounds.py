"""Tests for the region-size and sampling-noise checks. Synthetic data with a known answer; no model needed."""
import numpy as np
import pandas as pd

from medseg.explain.xai_confounds import dark_effect, secondary_measures, tissue_heterogeneity


def _stain_frame(n=400, direct=0.0, seed=0):
    """Dark images have larger regions; stability depends on region size plus an optional direct stain effect."""
    rng = np.random.RandomState(seed)
    dark = np.arange(n) < n // 4
    size = np.where(dark, 0.4, 0.1) + rng.normal(0, 0.05, n)
    stab = 0.5 + size + direct * dark + rng.normal(0, 0.02, n)
    return pd.DataFrame({"brightness": np.where(dark, "dark", "bright"), "region_frac": size, "stab": stab})


def test_region_size_explains_a_gap_it_causes():
    df = _stain_frame(direct=0.0)
    raw, adj = dark_effect(df, "stab", n=200), dark_effect(df, "stab", ["region_frac"], n=200)
    assert raw["lo"] > 0.2                      # a clear raw gap
    assert adj["lo"] < 0 < adj["hi"]            # gone once region size is included


def test_direct_stain_effect_survives_the_adjustment():
    adj = dark_effect(_stain_frame(direct=0.1), "stab", ["region_frac"], n=200)
    assert adj["lo"] > 0 and abs(adj["effect"] - 0.1) < 0.03


def test_dark_effect_needs_enough_dark_images():
    df = _stain_frame()
    assert dark_effect(df[df["brightness"] == "bright"], "stab", n=10) is None


def _tissue_frame(slopes, n=60, seed=0):
    rng = np.random.RandomState(seed)
    parts = []
    for i, b in enumerate(slopes):
        x = rng.normal(size=n)
        parts.append(pd.DataFrame({"tissue": f"t{i}", "entropy_region": x, "dice_c": b * x + rng.normal(size=n)}))
    return pd.concat(parts, ignore_index=True)


def test_cochran_q_separates_real_from_chance_variation():
    same = tissue_heterogeneity(_tissue_frame([0.8] * 10)).iloc[0]
    mixed = tissue_heterogeneity(_tissue_frame([1.5, -1.5] * 5)).iloc[0]
    assert same["p"] > 0.01 and same["n_tissues"] == 10
    assert mixed["p"] < 1e-6 and mixed["rho_min"] < 0 < mixed["rho_max"]


def test_large_region_gain_uses_only_large_regions():
    df = pd.DataFrame({"region_frac": [0.1, 0.2, 0.3, 0.5], "del_gain_region|lrp": [9.0, 9.0, -1.0, -3.0],
                       "del_gain_global|lrp": [1.0, 1.0, 1.0, 1.0], "loc_enrich|lrp": [1.0, 2.0, 3.0, 4.0]})
    r = secondary_measures(df).iloc[0]
    assert r["gain_vs_region_random_large"] == -2.0 and r["gain_vs_region_random_large_n"] == 2
    assert r["enrichment_median"] == 2.5
