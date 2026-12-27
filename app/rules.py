"""The four SOP rules as code.

A 3B model cannot reliably scan 168 readings for "4 consecutive hours above 45% of the
weekday daytime average", so that arithmetic is done here and the model only reads the outcome.
tests/test_rules.py checks that every threshold below still appears in the SOP files.
"""
from datetime import datetime, timedelta

from .data import METRICS, OpsData, fmt

SOP_FOR_METRIC = {"chw_supply_temp_c": "SOP-H02", "water_kl": "SOP-W01",
                  "pm25_ugm3": "SOP-A03", "energy_kwh": "SOP-E04"}
CHW_NORMAL_MAX, CHW_CRITICAL, CHW_LONG_HOURS = 7.5, 9.0, 3
WATER_NIGHT_MAX, WATER_ISOLATE, WATER_HOURS = 1.0, 3.0, 2
PM_ADVISORY, PM_BREACH, PM_NOTIFY, PM_HOURS = 60, 100, 150, 2
ENERGY_FRACTION, ENERGY_HOURS = 0.45, 4


def runs(points, predicate):
    """Group consecutive hourly points that satisfy predicate."""
    groups, current = [], []
    for t, v in points:
        if predicate(t, v):
            if current and t - current[-1][0] != timedelta(hours=1):
                groups.append(current)
                current = []
            current.append((t, v))
        elif current:
            groups.append(current)
            current = []
    return groups + [current] if current else groups


def hours_text(n: int) -> str:
    return f"{n} hourly reading{'' if n == 1 else 's'}"


def _finding(data: OpsData, building_id, metric, run, priority, team, what, action, note="", key=()):
    peak_at, peak = max(run, key=lambda p: p[1])
    b = data.buildings[building_id]
    text = (f"{data.label(building_id)}: {what}, from {fmt(run[0][0])} to {fmt(run[-1][0])} "
            f"({hours_text(len(run))}), peak {peak:g} {METRICS[metric]['unit']} at {fmt(peak_at)}. ")
    sop = SOP_FOR_METRIC[metric]
    if priority:
        text += f"{sop} calls for a {priority} work order to {b[team]}. {action}"
    else:
        text += f"Advisory only under {sop}: no work order needed. {action}"
    if note:
        text += f" Caution: {note}"
    return {"building_id": building_id, "metric": metric, "sop_id": sop, "priority": priority,
            "team": b[team], "start": run[0][0].isoformat(), "end": run[-1][0].isoformat(),
            "hours": len(run), "peak": peak, "key_values": [peak, *key], "text": text.strip(), "caution": note}


def _chilled_water(data, bid, points):
    b = data.buildings[bid]
    for run in runs(points, lambda t, v: v > CHW_NORMAL_MAX):
        critical = sum(v > CHW_CRITICAL for _, v in run)
        what = f"chilled-water supply temperature above {CHW_NORMAL_MAX} °C"
        if critical:
            what += f", including {critical} hour{"" if critical == 1 else "s"} above {CHW_CRITICAL} °C"
            if b["type"] == "data centre":
                yield _finding(data, bid, "chw_supply_temp_c", run, "P1", "hvac_team", what,
                               f"Notify facility manager {b['facility_manager']} immediately. Check the "
                               "standby chiller and start it if the duty chiller has tripped.")
            else:
                yield _finding(data, bid, "chw_supply_temp_c", run, "P2", "hvac_team", what, "")
        elif len(run) >= CHW_LONG_HOURS:
            yield _finding(data, bid, "chw_supply_temp_c", run, "P3", "hvac_team", what, "")
        else:
            yield _finding(data, bid, "chw_supply_temp_c", run, None, "hvac_team", what,
                           "Log it and keep monitoring.")


def _water(data, bid, points):
    b = data.buildings[bid]
    if b["type"] == "residential":
        return
    day = [v for t, v in points if t.hour >= 6]
    day_avg = sum(day) / len(day)
    for run in runs(points, lambda t, v: t.hour < 6 and v > WATER_NIGHT_MAX):
        if len(run) < WATER_HOURS:
            continue
        peak = max(v for _, v in run)
        action = (f"Ask facility manager {b['facility_manager']} to check the meter readings for each "
                  "floor within 4 hours.")
        if peak > WATER_ISOLATE:
            action += " Flow is above 3.0 kl/h, so isolate the riser valves floor by floor."
        night_avg = sum(v for _, v in run) / len(run)
        # GIFT-D1 uses ~1.6 kl/h around the clock, so the literal rule fires every single night.
        note = ("flow at this building is about the same day and night, so this may be a steady "
                "process load and not a leak. Confirm with the facility manager."
                if abs(night_avg - day_avg) < 0.2 * day_avg else "")
        yield _finding(data, bid, "water_kl", run, "P1", "plumbing_team",
                       f"night-time water flow above {WATER_NIGHT_MAX} kl/h", action, note)


def _air(data, bid, points):
    b = data.buildings[bid]
    for run in runs(points, lambda t, v: v >= PM_ADVISORY):
        high = max(runs(run, lambda t, v: v > PM_BREACH), key=len, default=[])
        notify = (f"Also notify facility manager {b['facility_manager']} and tell occupants to keep "
                  "windows closed." if max(v for _, v in run) > PM_NOTIFY else "")
        if len(high) >= PM_HOURS:
            yield _finding(data, bid, "pm25_ugm3", high, "P2", "hvac_team",
                           f"indoor PM2.5 above {PM_BREACH} µg/m³",
                           ("Inspect the AHU filters and fresh-air dampers. " + notify).strip())
        else:
            yield _finding(data, bid, "pm25_ugm3", run, None, "hvac_team",
                           f"indoor PM2.5 at or above {PM_ADVISORY} µg/m³",
                           ("Mention it in the daily report. " + notify).strip())


def _energy(data, bid, points):
    if data.buildings[bid]["type"] != "commercial office":
        return
    day = [v for t, v in points if t.weekday() < 5 and 8 <= t.hour < 20]
    baseline = sum(day) / len(day)
    limit = ENERGY_FRACTION * baseline
    for run in runs(points, lambda t, v: (t.hour >= 20 or t.hour < 6) and v > limit):
        if len(run) < ENERGY_HOURS:
            continue
        avg = sum(v for _, v in run) / len(run)
        what = (f"after-hours energy averaged {avg:.1f} kWh per hour, {100 * avg / baseline:.0f}% of the "
                f"weekday daytime average of {baseline:.1f} kWh (limit 45%)")
        yield _finding(data, bid, "energy_kwh", run, "P3", "hvac_team", what,
                       "Check the BMS schedules and equipment left running.",
                       key=(round(avg, 1), round(100 * avg / baseline)))


_RULES = {"chw_supply_temp_c": _chilled_water, "water_kl": _water, "pm25_ugm3": _air, "energy_kwh": _energy}


def applies(data: OpsData, building_id: str, metric: str) -> bool:
    kind = data.buildings[building_id]["type"]
    return not (metric == "water_kl" and kind == "residential"
                or metric == "energy_kwh" and kind != "commercial office")


def evaluate(data: OpsData, building_ids, metric: str, start: datetime, end: datetime) -> list[dict]:
    """Findings that overlap [start, end], most urgent first.

    Rules run on the full series, then filter, so an overnight run is not cut at midnight.
    """
    found = [f for bid in building_ids for f in _RULES[metric](data, bid, data.series[bid, metric])
             if datetime.fromisoformat(f["end"]) >= start and datetime.fromisoformat(f["start"]) <= end]
    return sorted(found, key=lambda f: (bool(f["caution"]), f["priority"] or "P9", -f["peak"]))
