import csv

import pytest

from app.rules import evaluate


def test_building_by_id_or_name(run_tool):
    for name in ("GIFT-D1", "data centre", "Data Center 1", "gift d1"):
        result = run_tool("get_building", {"building": name})
        assert result.ok and "Vikram Desai" in result.text and "data centre" in result.text


def test_total_matches_the_csv(run_tool, settings):
    with open(settings.data_dir / "readings.csv") as f:
        total = sum(float(r["value"]) for r in csv.DictReader(f) if r["building_id"] == "GIFT-T2"
                    and r["metric"] == "water_kl" and r["timestamp"].startswith("2026-12-11"))
    result = run_tool("query_readings", {"building": "Tower 2", "metric": "water_kl", "start_date": "2026-12-11"})
    assert f"total {total:.2f} kl" in result.text and "24 hourly readings" in result.text


def test_worst_air_quality_across_buildings(run_tool):
    text = run_tool("query_readings", {"building": "all", "metric": "pm25_ugm3"}).text
    assert text.startswith("Highest indoor PM2.5: Riverfront Residences (GIFT-R1), 151 µg/m³ at 9 Dec 2026 20:00")


def test_temperature_is_never_totalled(run_tool):
    assert "total" not in run_tool("query_readings", {"building": "GIFT-D1", "metric": "chw_supply_temp_c"}).text


@pytest.mark.parametrize("arguments, message, expected", [
    ({"building": "GIFT-X9", "metric": "pm25_ugm3"}, "", "no building called GIFT-X9"),
    # The model swaps in a real building or date. The user's own words win.
    ({"building": "GIFT-T1", "metric": "pm25_ugm3"}, "PM2.5 at GIFT-X9 on 9 December?", "no building called GIFT-X9"),
    ({"building": "GIFT-T1", "metric": "energy_kwh", "start_date": "2026-12-07"},
     "Tower 1 energy on 1 December?", "no readings for 1 Dec 2026"),
    ({"building": "GIFT-T1", "metric": "energy_kwh", "start_date": "2026-12-01"}, "", "no readings for 1 Dec 2026"),
    ({"building": "GIFT-T1", "metric": "humidity"}, "", "no sensor called 'humidity'"),
    ({"building": "GIFT-T1"}, "", "metric: Field required"),
    ({"building": "GIFT-T1", "metric": "energy_kwh", "start_date": "someday"}, "", "not a date"),
    ("GIFT-T1", "", "must be a JSON object"),
])
def test_bad_requests_explain_themselves(run_tool, arguments, message, expected):
    result = run_tool("query_readings", arguments, message)
    assert not result.ok and expected in result.text


def test_unknown_tool_suggests_a_real_one(run_tool):
    result = run_tool("query_reading", {})
    assert not result.ok and "Did you mean query_readings?" in result.hint


def test_results_stay_small(run_tool):
    for metric in ("energy_kwh", "water_kl", "chw_supply_temp_c", "pm25_ugm3"):
        for tool in ("query_readings", "check_sop_rules"):
            assert len(run_tool(tool, {"building": "all", "metric": metric}).for_model()) < 2400


@pytest.mark.parametrize("query, sop", [
    ("chilled water too warm", "SOP-H02"), ("water leak at night", "SOP-W01"), ("PM2.5 air quality", "SOP-A03"),
    ("equipment left on overnight energy", "SOP-E04"), ("SOP-H02", "SOP-H02")])
def test_sop_search(run_tool, query, sop):
    assert run_tool("search_sops", {"query": query}).text.startswith(f"# {sop}")


def test_sop_search_without_a_match(run_tool, data):
    assert not run_tool("search_sops", {"query": "fire alarm"}).ok
    # A vague follow-up falls back to the incident being discussed.
    findings = evaluate(data, ["GIFT-D1"], "chw_supply_temp_c", data.start, data.end)
    assert run_tool("search_sops", {"query": "what should we do about it"}, findings=findings).text.startswith("# SOP-H02")


def test_work_order_is_filled_in_from_the_sop(run_tool):
    args = {"building": "GIFT-D1", "issue": "chw_supply_temp_c"}
    result = run_tool("create_work_order", args, "Raise a work order for the data centre chiller")
    assert result.ok
    for fact in ("WO-0001", "P1", "HVAC-Critical", "peak 11.2 °C", "4 hours above 9.0 °C"):
        assert fact in result.text
    again = run_tool("create_work_order", args, "Raise a work order for the data centre chiller")
    assert "WO-0001 already exists" in again.text


@pytest.mark.parametrize("message, building, expected", [
    ("Was the data centre too warm?", "GIFT-D1", "has not asked"),
    ("Raise a work order for Tower 2", "GIFT-D1", "asked about Tower 2"),
    ("Raise a work order", "GIFT-D1", "Which building"),
    ("Raise a work order for Tower 1", "GIFT-T1", "raises a work order for"),
])
def test_work_order_refusals(run_tool, message, building, expected):
    result = run_tool("create_work_order", {"building": building, "issue": "chw_supply_temp_c"}, message)
    assert not result.ok and expected in result.text
    assert "no work orders" in run_tool("list_work_orders", {}).text


def test_other_work_order_uses_the_users_words(run_tool):
    message = "Create a P2 ticket for Tower 1, the lobby pump is noisy"
    result = run_tool("create_work_order", {"building": "GIFT-T1", "issue": "other", "team": "plumbing"}, message)
    assert result.ok and "P2" in result.text and "PLB-1" in result.text
    assert "lobby pump is noisy" in result.text
