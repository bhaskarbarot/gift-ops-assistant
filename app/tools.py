"""The six tools the model can call.

Contract: every tool returns a ToolResult whose `text` is short, complete English. The model
reads it, the grounding check uses it as evidence, and the agent falls back to it verbatim if
the model cannot write a grounded answer. `hint` is extra guidance only the model sees.
"""
import difflib
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import rules
from .data import IST, METRICS, OpsData, fmt
from .guards import asked_about_work_order, plain, wants_work_order
from .sops import SopIndex
from .store import Store

MAX_RESULT_CHARS = 2400


@dataclass
class ToolResult:
    ok: bool
    text: str
    hint: str = ""
    brief: str = ""  # shorter version for the user, if text is long
    findings: list[dict] = field(default_factory=list)

    def for_model(self) -> str:
        text = self.text if self.ok else f"ERROR: {self.text}"
        return (text + (f"\nHINT: {self.hint}" if self.hint else ""))[:MAX_RESULT_CHARS]


@dataclass
class TurnContext:
    """What the tools may know about the current turn. Used for safety checks, not by the model."""
    session_id: str
    message: str
    last_answer: str = ""
    last_message: str = ""
    findings: list[dict] = field(default_factory=list)

    @property
    def request(self) -> str:
        """The user's words, plus the previous message when this one only answers a question about it."""
        if asked_about_work_order(self.last_answer) and len(self.message.split()) <= 8:
            return f"{self.last_message} {self.message}".strip()
        return self.message


class ToolError(Exception):
    def __init__(self, text: str, hint: str = "") -> None:
        super().__init__(text)
        self.text, self.hint = text, hint


# --- arguments ---------------------------------------------------------------------
class Args(BaseModel):
    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True, str_strip_whitespace=True)


class BuildingArgs(Args):
    building: str = Field(min_length=1, description="Building ID or name, or 'all'")


class ReadingArgs(Args):
    building: str = Field(min_length=1, description="Building ID or name, 'all', or 'offices'")
    metric: str = Field(min_length=1, description="Which sensor", json_schema_extra={"enum": list(METRICS)})
    start_date: str | None = Field(None, description="YYYY-MM-DD, or YYYY-MM-DDTHH:MM. Leave out for the whole week")
    end_date: str | None = Field(None, description="Same format, inclusive. Leave out for a single day")


class SopArgs(Args):
    query: str = Field(min_length=1, description="Topic, for example 'chilled water too warm'")


class WorkOrderArgs(Args):
    building: str = Field(min_length=1, description="Building ID or name")
    issue: str = Field(min_length=1, description="Sensor the problem is about, or 'other'",
                       json_schema_extra={"enum": [*METRICS, "other"]})
    date: str | None = Field(None, description="YYYY-MM-DD of the incident, if there were several")
    team: Literal["hvac", "plumbing"] | None = Field(None, description="Only for issue 'other'")


class ListArgs(Args):
    building: str | None = Field(None, description="Building ID or name. Leave out for all")


class Toolbox:
    def __init__(self, data: OpsData, sops: SopIndex, store: Store) -> None:
        self.data, self.sops, self.store = data, sops, store
        self.tools = {
            "get_building": (self.get_building, BuildingArgs,
                             "Look up a building: type, size, facility manager, HVAC and plumbing teams."),
            "query_readings": (self.query_readings, ReadingArgs,
                               "Total, average, minimum and maximum of one sensor. With building 'all' it also "
                               "says which building is worst. Use for how much, how high, when, which building."),
            "check_sop_rules": (self.check_sop_rules, ReadingArgs,
                                "Check one sensor against the SOP limits and list incidents. Use for: was "
                                "anything wrong, leaks, overheating, equipment left running overnight."),
            "search_sops": (self.search_sops, SopArgs,
                            "Get the text of the standard operating procedure for a topic. Use for: what does "
                            "the SOP say, what should we do."),
            "create_work_order": (self.create_work_order, WorkOrderArgs,
                                  "Create a work order. Only when the user explicitly asks for one. Priority and "
                                  "team are filled in from the SOP."),
            "list_work_orders": (self.list_work_orders, ListArgs, "List the stored work orders."),
        }

    def schemas(self) -> list[dict]:
        """Tool definitions for the model, generated from the argument classes."""
        out = []
        for name, (_, model, description) in self.tools.items():
            schema = model.model_json_schema()
            props = {}
            for key, prop in schema["properties"].items():
                source = next((p for p in prop.get("anyOf", []) if p.get("type") != "null"), prop)
                props[key] = {k: v for k, v in {**source, "description": prop["description"]}.items()
                              if k in ("type", "enum", "description")}
            out.append({"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": props,
                               "required": schema.get("required", [])}}})
        return out

    def run(self, name: str, arguments, ctx: TurnContext) -> ToolResult:
        """Never raises: every failure becomes a message the model can act on."""
        if name not in self.tools:
            close = difflib.get_close_matches(name, self.tools, n=1)
            return ToolResult(False, f"There is no tool called '{name}'.",
                              (f"Did you mean {close[0]}? " if close else "")
                              + f"Available tools: {', '.join(self.tools)}.")
        func, model, _ = self.tools[name]
        if not isinstance(arguments, dict):
            return ToolResult(False, f"The arguments for {name} must be a JSON object.",
                              f"Expected fields: {', '.join(model.model_fields)}.")
        # Small models write null, "" or "null" for "not given".
        arguments = {k: plain(v) if isinstance(v, str) else v for k, v in arguments.items()
                     if v is not None and str(v).strip().lower() not in ("", "null", "none")}
        try:
            return func(model.model_validate(arguments), ctx)
        except ValidationError as error:
            detail = "; ".join(f"{e['loc'][0] if e['loc'] else 'arguments'}: {e['msg']}" for e in error.errors())
            return ToolResult(False, f"Wrong arguments for {name}. {detail}.",
                              f"Expected fields: {', '.join(model.model_fields)}. Fix them and call again.")
        except ToolError as error:
            return ToolResult(False, error.text, error.hint)

    # --- argument parsing ------------------------------------------------------
    def _buildings(self, text: str, ctx: TurnContext) -> list[str]:
        valid = ", ".join(self.data.label(b) for b in self.data.buildings)
        # If the user named only a building that does not exist, do not let the model swap in a real one.
        unknown = self.data.unknown_buildings(ctx.message)
        if unknown and not self.data.mentioned_buildings(ctx.message):
            raise ToolError(f"There is no building called {unknown[0]}. The buildings are {valid}.",
                            "Tell the user this. Do not use another building instead.")
        found = self.data.resolve_buildings(text)
        if not found:
            raise ToolError(f"There is no building called {text}. The buildings are {valid}.",
                            "If the user meant one of these, call again with its ID. Otherwise tell the user.")
        return found

    def _metric(self, text: str) -> str:
        metric = self.data.resolve_metric(text)
        if not metric:
            raise ToolError(f"There is no sensor called '{text}'. The sensors are {', '.join(METRICS)}.",
                            "Call again with one of these, or tell the user it is not measured.")
        return metric

    def _bound(self, text: str, last: bool) -> datetime:
        days = self.data.find_dates(text)
        if not days:
            raise ToolError(f"'{text}' is not a date I can read.", "Use YYYY-MM-DD.")
        clock = re.search(r"[T ](\d{1,2}):(\d{2})", text)
        if clock and int(clock[1]) < 24 and int(clock[2]) < 60:
            at = time(int(clock[1]), int(clock[2]))
        else:
            at = time(23, 59) if last else time(0, 0)
        return datetime.combine(days[0], at, IST)

    def _period(self, start: str | None, end: str | None, ctx: TurnContext) -> tuple[datetime, datetime]:
        asked = self.data.find_dates(ctx.message)
        # If every date the user gave is outside the data, do not let the model swap in a covered one.
        if asked and not any(self.data.covers(d) for d in asked):
            raise ToolError(f"There are no readings for {asked[0].day} {asked[0]:%b %Y}. "
                            f"The data only covers {self.data.coverage}.",
                            "Tell the user this. Do not use other dates instead.")
        if not start and not end:
            return self.data.start, self.data.end
        lo = self._bound(start or end, last=False)
        hi = self._bound(end or start, last=True)
        if lo > hi:
            raise ToolError("start_date is after end_date.", "Swap them and call again.")
        if hi < self.data.start or lo > self.data.end:
            raise ToolError(f"There are no readings for {lo.day} {lo:%b %Y}. "
                            f"The data only covers {self.data.coverage}.",
                            "If the user did not ask for this date, call again with the right one.")
        return max(lo, self.data.start), min(hi, self.data.end)

    # --- tools -----------------------------------------------------------------
    def get_building(self, args: BuildingArgs, ctx: TurnContext) -> ToolResult:
        lines = []
        for bid in self._buildings(args.building, ctx):
            b = self.data.buildings[bid]
            lines.append(f"{self.data.label(bid)}: {b['type']}, {b['floors']} floors, {b['gross_area_m2']} m², "
                         f"commissioned {b['commissioned']}. Facility manager: {b['facility_manager']}. "
                         f"HVAC team: {b['hvac_team']}. Plumbing team: {b['plumbing_team']}.")
        return ToolResult(True, "\n".join(lines))

    def query_readings(self, args: ReadingArgs, ctx: TurnContext) -> ToolResult:
        buildings, metric = self._buildings(args.building, ctx), self._metric(args.metric)
        start, end = self._period(args.start_date, args.end_date, ctx)
        info, unit = METRICS[metric], METRICS[metric]["unit"]
        lines, peaks = [], []
        for bid in buildings:
            points = self.data.points(bid, metric, start, end)
            if not points:
                raise ToolError(f"There are no {info['label']} readings in that period.", "Use a longer period.")
            values = [v for _, v in points]
            low, high = min(points, key=lambda p: p[1]), max(points, key=lambda p: p[1])
            peaks.append((high[1], high[0], bid))
            total = f"total {sum(values):.2f} {unit}, " if info["summable"] else ""
            lines.append(f"{self.data.label(bid)} {info['label']}, {fmt(points[0][0])} to {fmt(points[-1][0])}, "
                         f"{rules.hours_text(len(points))}: {total}average {sum(values) / len(values):.2f} {unit}, "
                         f"lowest {low[1]:g} {unit} at {fmt(low[0])}, highest {high[1]:g} {unit} at {fmt(high[0])}.")
            if len(buildings) == 1 and len(points) <= 6:
                lines.append("Hourly: " + ", ".join(f"{fmt(t)} = {v:g}" for t, v in points) + ".")
        if len(buildings) > 1:
            value, at, bid = max(peaks)
            lines.insert(0, f"Highest {info['label']}: {self.data.label(bid)}, {value:g} {unit} at {fmt(at)}.")
        findings = [f for f in rules.evaluate(self.data, buildings, metric, start, end)
                    if f["priority"] and not f["caution"]]
        if findings:
            lines.append("SOP incident in this period: " + findings[0]["text"])
        return ToolResult(True, "\n".join(lines), findings=findings)

    def check_sop_rules(self, args: ReadingArgs, ctx: TurnContext) -> ToolResult:
        buildings, metric = self._buildings(args.building, ctx), self._metric(args.metric)
        start, end = self._period(args.start_date, args.end_date, ctx)
        sop, label = rules.SOP_FOR_METRIC[metric], METRICS[metric]["label"]
        checked = [b for b in buildings if rules.applies(self.data, b, metric)]
        skipped = [b for b in buildings if b not in checked]
        lines = [f"Checked {label} against {sop}, {fmt(start)} to {fmt(end)}."]
        findings = rules.evaluate(self.data, checked, metric, start, end)
        # One entry per building and priority: the most severe, plus a count of the others.
        groups: dict[tuple, list[dict]] = {}
        for f in findings:
            groups.setdefault((f["building_id"], f["priority"]), []).append(f)
        for same in groups.values():
            more = f" The rule fired {len(same)} times in this period; this is the worst." if len(same) > 1 else ""
            lines.append(same[0]["text"] + more)
        clear = [self.data.label(b) for b in checked if b not in {f["building_id"] for f in findings}]
        if clear:
            lines.append("No problem found at: " + ", ".join(clear) + ".")
        if skipped:
            lines.append(f"{sop} does not apply to: " + ", ".join(self.data.label(b) for b in skipped) + ".")
        return ToolResult(True, "\n".join(lines), findings=[same[0] for same in groups.values() if same[0]["priority"]])

    def search_sops(self, args: SopArgs, ctx: TurnContext) -> ToolResult:
        current = ctx.findings[0]["sop_id"] if ctx.findings else None
        doc = self.sops.search(args.query) or (self.sops.docs[current] if current else None)
        if not doc:
            return ToolResult(False, f"No SOP matches '{args.query}'. The SOPs are: {self.sops.titles}.",
                              "Search again with one of these topics, or tell the user there is no SOP for it.")
        related = [f for f in ctx.findings if f["sop_id"] == doc["id"]]
        if not related:
            return ToolResult(True, doc["text"])
        # The SOP has branches (data centre or other building). State which one applies here.
        return ToolResult(True, f"{doc['text']}\n\nWhat this means for the current incident: {related[0]['text']}",
                          brief=f"{doc['title']}. {related[0]['text']}")

    def create_work_order(self, args: WorkOrderArgs, ctx: TurnContext) -> ToolResult:
        # Enforced here and not in the prompt, so a confused or manipulated model cannot get past it.
        if not wants_work_order(ctx.message, ctx.last_answer):
            raise ToolError("No work order was created, because the user has not asked for one.",
                            "Answer the question. You may offer to raise a work order.")
        buildings = self._buildings(args.building, ctx)
        if len(buildings) != 1:
            raise ToolError("A work order needs exactly one building.", "Call once per building.")
        bid = buildings[0]
        building = self.data.buildings[bid]
        named = self.data.mentioned_buildings(ctx.request)
        discussed = {f["building_id"] for f in ctx.findings}
        if named and bid not in named:
            raise ToolError(f"The user asked about {self.data.label(named[0])}, not {self.data.label(bid)}.",
                            "Call again with the building the user named.")
        if not named and discussed != {bid}:
            options = ", ".join(self.data.label(b) for b in sorted(discussed) or self.data.buildings)
            raise ToolError(f"Which building is the work order for? Options: {options}.", "Ask the user.")

        if re.sub(r"\W", "", args.issue.lower()) == "other":
            return self._create_other(args, ctx, bid, building)
        metric = self._metric(args.issue)
        period = self._period(args.date, None, ctx) if args.date else (self.data.start, self.data.end)
        found = rules.evaluate(self.data, [bid], metric, *period)
        # Prefer the incident already discussed in this session.
        starts = {f["start"] for f in ctx.findings if f["building_id"] == bid and f["metric"] == metric}
        found.sort(key=lambda f: f["start"] not in starts)
        actionable = [f for f in found if f["priority"]]
        if not actionable:
            raise ToolError(f"No work order was created. The {METRICS[metric]['label']} readings at "
                            f"{self.data.label(bid)} show nothing that {rules.SOP_FOR_METRIC[metric]} "
                            "raises a work order for.",
                            "Tell the user. If they still want one, use issue 'other' with a team.")
        f = actionable[0]
        return self._store(ctx, f"{bid}|{metric}|{f['start']}", building_id=bid, issue=metric,
                           sop_id=f["sop_id"], priority=f["priority"], team=f["team"], description=f["text"])

    def _create_other(self, args: WorkOrderArgs, ctx: TurnContext, bid: str, building: dict) -> ToolResult:
        if not args.team:
            raise ToolError("Should the work order go to the HVAC or the plumbing team?", "Ask the user.")
        # Priority and text come from the user's own words, so the model cannot invent either.
        stated = re.search(r"\bP([1-4])\b", ctx.request, re.I)
        digest = hashlib.sha256(f"{ctx.session_id}|{ctx.request}".encode()).hexdigest()[:16]
        return self._store(ctx, f"{bid}|other|{digest}", building_id=bid, issue="other", sop_id=None,
                           priority=f"P{stated[1]}" if stated else "P3", team=building[f"{args.team}_team"],
                           description=f"Requested by operator, no SOP incident: {ctx.request}")

    def _store(self, ctx: TurnContext, key: str, **fields) -> ToolResult:
        order, created = self.store.create_work_order(dedupe_key=key, session_id=ctx.session_id, **fields)
        status = ("Work order {id} created" if created else
                  "Work order {id} already exists for this incident, so no new one was created")
        return ToolResult(True, (status + ": {priority}, assigned to {team}, for {where}. {description}").format(
            where=self.data.label(order["building_id"]), **order))

    def list_work_orders(self, args: ListArgs, ctx: TurnContext) -> ToolResult:
        bid = self._buildings(args.building, ctx) if args.building else []
        orders = self.store.list_work_orders(bid[0] if len(bid) == 1 else None)
        if not orders:
            return ToolResult(True, "There are no work orders stored.")
        lines = [f"{o['id']}: {o['priority']}, {o['team']}, {self.data.label(o['building_id'])}, "
                 f"{o['issue']}, {o['status']}, created {o['created_at'][:16]}." for o in orders[-10:]]
        return ToolResult(True, f"{len(orders)} work orders stored. Most recent:\n" + "\n".join(lines))
