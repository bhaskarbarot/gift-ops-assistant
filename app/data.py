"""Read-only access to the starter-kit data: buildings, readings and name/date parsing."""
import csv
import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))

METRICS = {
    "energy_kwh": {"unit": "kWh", "label": "electricity use", "summable": True},
    "water_kl": {"unit": "kl", "label": "water flow", "summable": True},
    "chw_supply_temp_c": {"unit": "°C", "label": "chilled-water supply temperature", "summable": False},
    "pm25_ugm3": {"unit": "µg/m³", "label": "indoor PM2.5", "summable": False},
}

# Small models often write the plain name instead of the column name.
METRIC_ALIASES = {
    "energy": "energy_kwh", "electricity": "energy_kwh", "power": "energy_kwh", "kwh": "energy_kwh",
    "water": "water_kl", "waterflow": "water_kl", "waterleak": "water_kl", "kl": "water_kl",
    "chilledwater": "chw_supply_temp_c", "chw": "chw_supply_temp_c", "chiller": "chw_supply_temp_c",
    "chilledwatertemperature": "chw_supply_temp_c", "chwsupplytemp": "chw_supply_temp_c",
    "pm25": "pm25_ugm3", "airquality": "pm25_ugm3", "indoorairquality": "pm25_ugm3", "air": "pm25_ugm3",
}

BUILDING_ALIASES = {
    "GIFT-T1": r"gift[- ]?t1|t1|tower (?:1|one)",
    "GIFT-T2": r"gift[- ]?t2|t2|tower (?:2|two)",
    "GIFT-R1": r"gift[- ]?r1|r1|riverfront(?: residences?)?|residences|residential(?: building| tower)?",
    "GIFT-D1": r"gift[- ]?d1|d1|data ?cent(?:re|er)(?: 1| one)?(?! ?\d)|dc ?1",
}
ALL_WORDS = {"all", "any", "every", "allbuildings", "everybuilding", "*", "each"}
OFFICE_WORDS = {"office", "offices", "officetower", "officetowers", "towers", "commercialoffice",
                "commercialoffices", "officebuildings", "alloffices", "allofficetowers"}

MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_MONTH = (r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
          r"(?:uary|ruary|ch|il|e|y|ust|t|tember|ober|ember)?\b")
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})"), lambda m, y: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH}\.?,?(?: (\d{{4}}))?", re.I),
     lambda m, y: (int(m[3] or y), MONTHS[m[2].lower()], int(m[1]))),
    (re.compile(rf"\b{_MONTH}\.? (\d{{1,2}})(?!\d)(?:st|nd|rd|th)?,?(?: (\d{{4}}))?", re.I),
     lambda m, y: (int(m[3] or y), MONTHS[m[1].lower()], int(m[2]))),
]


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9*]", "", text.lower())


def fmt(ts: datetime) -> str:
    return f"{ts.day} {ts:%b %Y %H:%M}"


class OpsData:
    def __init__(self, data_dir: Path) -> None:
        self.buildings = {b["building_id"]: b for b in
                          json.loads((data_dir / "buildings.json").read_text(encoding="utf-8"))}
        self.series: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)
        with open(data_dir / "readings.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.series[row["building_id"], row["metric"]].append(
                    (datetime.fromisoformat(row["timestamp"]), float(row["value"])))
        for points in self.series.values():
            points.sort()
        stamps = [t for points in self.series.values() for t, _ in points]
        self.start, self.end = min(stamps), max(stamps)

    @property
    def coverage(self) -> str:
        return f"{self.start.day} {self.start:%b %Y} to {self.end.day} {self.end:%b %Y}"

    def label(self, building_id: str) -> str:
        return f"{self.buildings[building_id]['name']} ({building_id})"

    # --- names -----------------------------------------------------------------
    def resolve_buildings(self, text: str) -> list[str]:
        """'Tower 2' -> ['GIFT-T2'], 'office towers' -> both offices, unknown -> []."""
        squashed = _squash(text)
        if squashed in ALL_WORDS:
            return list(self.buildings)
        if squashed in OFFICE_WORDS:
            return [b for b, info in self.buildings.items() if info["type"] == "commercial office"]
        if self.unknown_buildings(text):
            return []
        return self.mentioned_buildings(text)

    def mentioned_buildings(self, text: str) -> list[str]:
        return [b for b, pattern in BUILDING_ALIASES.items()
                if re.search(rf"\b(?:{pattern})\b", text, re.I)]

    def unknown_buildings(self, text: str) -> list[str]:
        """Building-like names that are not in buildings.json, e.g. GIFT-X9 or Tower 7."""
        found = re.findall(r"\bGIFT-[A-Z]*\d+\b|\btower \d+\b|\bdata ?cent(?:re|er) \d+\b", text, re.I)
        return [name for name in found if not self.mentioned_buildings(name)]

    @staticmethod
    def resolve_metric(text: str) -> str | None:
        if text.strip().lower() in METRICS:
            return text.strip().lower()
        return METRIC_ALIASES.get(_squash(text))

    # --- dates -----------------------------------------------------------------
    def find_dates(self, text: str) -> list[date]:
        """Explicit calendar dates in free text. A missing year means the data's year."""
        dates = []
        for pattern, build in _DATE_PATTERNS:
            for match in pattern.finditer(text):
                try:
                    dates.append(date(*build(match, self.start.year)))
                except ValueError:
                    continue
        return dates

    def covers(self, day: date) -> bool:
        return self.start.date() <= day <= self.end.date()

    # --- readings --------------------------------------------------------------
    def points(self, building_id: str, metric: str, start: datetime, end: datetime):
        return [(t, v) for t, v in self.series[building_id, metric] if start <= t <= end]
