import numpy as np
import pytest

from stintlab.cleaning import clean_laps
from stintlab.cliff import detect_cliff
from stintlab.degradation import fit_race_model, fit_stints
from stintlab.evaluate import holdout_eval, summarize_eval
from stintlab.fuel import FuelModel, add_fuel_corrected
from tests.conftest import make_synthetic_race

TRUE_DEG = {"SOFT": 0.12, "HARD": 0.05}
# FuelModel(100 kg, 0.03 s/kg) over 50 laps = 0.06 s/lap, matching the synthetic generator
FUEL = FuelModel(start_fuel_kg=100, sensitivity_s_per_kg=0.03)


def _prepared(seed=0, **kw):
    laps = make_synthetic_race(TRUE_DEG, seed=seed, **kw)
    return add_fuel_corrected(clean_laps(laps), FUEL)


def test_fuel_correction_removes_known_trend():
    laps = make_synthetic_race({"SOFT": 0.0, "HARD": 0.0}, noise=0.0)
    corrected = add_fuel_corrected(laps, FUEL)
    per_driver = corrected.groupby(["driver", "stint"])["fuel_corrected_s"].agg(np.ptp)
    assert per_driver.max() == pytest.approx(0.0, abs=1e-9)
    assert FUEL.seconds_per_lap(50) == pytest.approx(0.06)


def test_race_model_recovers_true_degradation():
    model = fit_race_model(_prepared())
    est = model.compound_deg.set_index("compound")
    for comp, true in TRUE_DEG.items():
        assert est.loc[comp, "deg_s_per_lap"] == pytest.approx(true, abs=0.01)
        assert est.loc[comp, "ci_low"] < true < est.loc[comp, "ci_high"]


def test_confidence_intervals_are_calibrated():
    """Across many simulated races the 95% CI should contain the truth most of the time."""
    hits = []
    for seed in range(40):
        est = fit_race_model(_prepared(seed=seed)).compound_deg.set_index("compound")
        hits.append(est.loc["SOFT", "ci_low"] <= TRUE_DEG["SOFT"] <= est.loc["SOFT", "ci_high"])
    assert np.mean(hits) >= 0.85


def test_stint_fits_recover_slopes():
    fits = fit_stints(_prepared())
    by_comp = fits.groupby("compound")["deg_s_per_lap"].median()
    assert by_comp["SOFT"] == pytest.approx(0.12, abs=0.02)
    assert by_comp["HARD"] == pytest.approx(0.05, abs=0.02)


def test_without_fuel_correction_degradation_is_underestimated():
    laps = clean_laps(make_synthetic_race(TRUE_DEG))
    raw = add_fuel_corrected(laps, FuelModel(start_fuel_kg=0))
    est = fit_race_model(raw).compound_deg.set_index("compound")
    assert est.loc["SOFT", "deg_s_per_lap"] < 0.08  # fuel burn hides ~0.06 s/lap


def test_cliff_detection():
    rng = np.random.default_rng(1)
    age = np.arange(1, 26, dtype=float)
    linear = 90 + 0.05 * age + rng.normal(0, 0.05, age.size)
    cliff = 90 + 0.05 * age + 0.4 * np.maximum(0, age - 18) + rng.normal(0, 0.05, age.size)
    assert detect_cliff(age, linear)[0] is False
    has, k, before, after, _ = detect_cliff(age, cliff)
    assert has and 16 <= k <= 20
    assert after > before + 0.3


def test_holdout_model_beats_naive_baselines():
    summary = summarize_eval(holdout_eval(_prepared()))
    assert summary.iloc[0]["model"] == "degradation_model"


def test_real_race_end_to_end(real_laps):
    from stintlab.pipeline import analyze_laps
    from tests.conftest import KEY

    a = analyze_laps(KEY, real_laps)
    assert set(a.race_model.compound_deg["compound"]) == {"SOFT", "HARD"}
    assert (a.race_model.compound_deg["deg_s_per_lap"] > 0).all()
    assert len(a.stints) == 6  # VER and LEC each ran three stints


def test_compound_with_few_stints_is_flagged_unreliable():
    laps = _prepared()
    # keep only one SOFT stint in the whole race
    soft = laps[laps["compound"] == "SOFT"]
    first = soft[["driver", "stint"]].drop_duplicates().iloc[0]
    drop = (laps["compound"] == "SOFT") & ~(
        (laps["driver"] == first["driver"]) & (laps["stint"] == first["stint"])
    )
    est = fit_race_model(laps[~drop]).compound_deg.set_index("compound")
    assert not est.loc["SOFT", "reliable"]
    assert est.loc["HARD", "reliable"]
