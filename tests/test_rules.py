from app import rules


def check(data, building, metric):
    return rules.evaluate(data, [building], metric, data.start, data.end)


def test_the_four_incidents(data):
    chw, = check(data, "GIFT-D1", "chw_supply_temp_c")
    assert (chw["priority"], chw["team"], chw["peak"], chw["hours"]) == ("P1", "HVAC-Critical", 11.2, 4)
    water, = check(data, "GIFT-T2", "water_kl")
    assert (water["priority"], water["team"], water["peak"], water["hours"]) == ("P1", "PLB-1", 3.49, 6)
    air, = check(data, "GIFT-R1", "pm25_ugm3")
    assert (air["priority"], air["team"], air["peak"], air["hours"]) == ("P2", "HVAC-South", 151, 5)
    energy, = check(data, "GIFT-T1", "energy_kwh")
    assert (energy["priority"], energy["team"], energy["hours"]) == ("P3", "HVAC-North", 10)
    assert "85%" in energy["text"]


def test_advisories_need_no_work_order(data):
    assert check(data, "GIFT-T2", "chw_supply_temp_c")[0]["priority"] is None  # one hour at 8.4 °C
    assert check(data, "GIFT-T1", "pm25_ugm3")[0]["priority"] is None  # one hour at 88


def test_exclusions(data):
    assert check(data, "GIFT-R1", "water_kl") == []
    assert check(data, "GIFT-D1", "energy_kwh") == []


def test_steady_night_flow_at_the_data_centre_is_flagged_for_review(data):
    found = check(data, "GIFT-D1", "water_kl")
    assert len(found) == 7 and all("steady" in f["caution"] for f in found)


def test_overnight_run_is_not_cut_at_midnight(data):
    from datetime import timedelta
    ten_dec = data.start + timedelta(days=3)
    found = rules.evaluate(data, ["GIFT-T1"], "energy_kwh", ten_dec, ten_dec + timedelta(hours=23))
    assert found[0]["hours"] == 10


def test_thresholds_in_code_match_the_sop_files(settings):
    def sop(name):
        return (settings.data_dir / "sops" / name).read_text(encoding="utf-8")
    assert f"above **{rules.WATER_NIGHT_MAX} kl/h**" in sop("water-leak.md")
    assert f"**{rules.WATER_HOURS} or more consecutive" in sop("water-leak.md")
    assert f"above {rules.WATER_ISOLATE} kl/h" in sop("water-leak.md")
    assert f"**{rules.CHW_NORMAL_MAX} to {rules.CHW_CRITICAL} °C**" in sop("chiller.md")
    assert f"lasts {rules.CHW_LONG_HOURS} hours or more" in sop("chiller.md")
    assert f"**{rules.PM_ADVISORY} to {rules.PM_BREACH}**" in sop("indoor-air.md")
    assert f"Above {rules.PM_BREACH} for {rules.PM_HOURS} or more" in sop("indoor-air.md")
    assert f"Above {rules.PM_NOTIFY} in any hour" in sop("indoor-air.md")
    assert f"**{rules.ENERGY_FRACTION:.0%}**" in sop("after-hours-energy.md")
    assert f"{rules.ENERGY_HOURS} or more consecutive" in sop("after-hours-energy.md")
