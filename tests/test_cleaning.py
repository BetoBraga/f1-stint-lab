import pandas as pd

from stintlab.cleaning import CleaningConfig, _is_green, clean_laps, cleaning_report


def test_track_status_parsing():
    assert _is_green("1")
    assert _is_green(None)
    assert not _is_green("12")
    assert not _is_green("4")
    assert not _is_green("2671")


def test_rules_on_real_race(real_laps):
    c = clean_laps(real_laps)
    reasons = c.set_index(["driver", "lap"])["exclude_reason"]
    assert reasons[("VER", 1)] == "first_lap"
    pit_in = c[c["pit_in"]]
    assert (pit_in["exclude_reason"] == "pit_in_lap").all()
    assert c["is_clean"].sum() > 0.7 * len(c)
    # every excluded lap is explained
    assert c.loc[~c["is_clean"], "exclude_reason"].notna().all()


def test_report_counts_add_up(real_laps):
    c = clean_laps(real_laps)
    rep = cleaning_report(c)
    assert rep["laps"].sum() == len(c)


def test_outlier_detection_keeps_degrading_laps():
    # a steadily degrading stint plus one traffic lap: only the traffic lap goes
    rows = []
    for i in range(1, 21):
        t = 95 + 0.1 * i + (2.5 if i == 10 else 0.0)
        rows.append(
            {
                "driver": "X",
                "lap": i + 1,
                "stint": 1,
                "tyre_life": i,
                "lap_time_s": t,
                "pit_in": False,
                "pit_out": False,
                "track_status": "1",
                "deleted": False,
                "compound": "SOFT",
                "rainfall": False,
            }
        )
    c = clean_laps(pd.DataFrame(rows), CleaningConfig(drop_first_lap=False))
    assert c.loc[~c["is_clean"], "lap"].tolist() == [11]
    assert c.loc[c["lap"] == 21, "is_clean"].item()  # slowest (most worn) lap is kept
