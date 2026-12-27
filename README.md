# GIFT City Ops Assistant

An assistant that answers operators' questions about four GIFT City buildings. It runs on a local 3B model, reads real data through tools, and raises work orders on request.

## Run it

You need Docker with Compose, about 10 GB of free disk, and internet access for the first start only. The host needs 16 GB RAM. No GPU is used.

```bash
docker compose up --build -d      # first start downloads the 2.1 GB model
docker compose logs -f model-pull # optional: watch the download
curl http://localhost:8000/health # "status": "ok" means the model is loaded
```

Ask something:

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Was anything wrong with the chilled water at the data centre this week?"}'

curl http://localhost:8000/work-orders
```

On Windows it is easier to use the form at <http://localhost:8000/docs>.

| Task | Command |
| --- | --- |
| Run the 10 sample queries and write `transcript.md` | `python scripts/run_transcript.py` |
| Run the tests in Docker | `docker build --target test -t gift-ops-test . && docker run --rm gift-ops-test` |
| Run the tests locally (tested on Python 3.13) | `pip install -r requirements-dev.txt && python -m pytest` |
| Stop, keeping work orders and the model | `docker compose down` |
| Stop and delete everything | `docker compose down -v` |
| Use another port or model | `API_PORT=8080 MODEL=qwen3.5:2b MODEL_THINK=false docker compose up -d` |

## API

| Endpoint | Returns |
| --- | --- |
| `POST /chat` with `{"session_id", "message"}` | `answer`; `tool_calls` (name, arguments, ok, result); `steps`; `grounding` |
| `GET /work-orders` | All stored work orders |
| `GET /health` | Whether the model server is up and the model is downloaded and loaded. 200 when loaded, 503 until then |

`grounding` says how the answer was produced: `verified` (the model's first answer passed the checks), `repaired` (it passed after one correction) or `fallback` (the model failed twice, so the tool output is returned as it is).

## Architecture

```
POST /chat -> agent loop <-> Ollama (granite4.1:3b)
                 |
                 +-- tools: buildings, readings, SOP rules, SOP search, work orders
                 +-- checks: numbers grounded? claims true? order requested?
                 +-- SQLite volume: work orders, conversation turns, current incident
```

| File | Role |
| --- | --- |
| `app/agent.py` | The loop, context budget and answer checks |
| `app/tools.py` | The six tools and their argument validation |
| `app/rules.py` | The four SOP rules as code |
| `app/guards.py` | Work-order intent, number grounding, false-claim checks |
| `app/llm.py` | Ollama client and recovery of badly formatted tool calls |
| `app/data.py`, `app/sops.py`, `app/store.py` | Readings, SOP search, SQLite |

No agent framework is used. The loop is about 70 lines in `Agent.run`:

1. Send the system prompt, recent history, the question and the tool list to the model.
2. If it asks for tools, validate and run them, add the results and go back to 1.
3. If it answers, check the answer. If a check fails, tell the model what was wrong and let it try once more.
4. After 6 steps, or two repeated calls, stop offering tools. If there is still no good answer, return the tool output.

### Tools

| Tool | Purpose |
| --- | --- |
| `get_building(building)` | Type, size, manager, teams |
| `query_readings(building, metric, start_date, end_date)` | Total, average, lowest, highest, and the worst building |
| `check_sop_rules(building, metric, start_date, end_date)` | Incidents that break an SOP limit |
| `search_sops(query)` | The matching SOP |
| `create_work_order(building, issue, date, team)` | One work order, filled in from the SOP |
| `list_work_orders(building)` | Stored work orders |

The model never sees raw rows. A tool reads the 168 hourly values and returns one or two sentences. There is no delete tool, so no prompt can delete a work order.

**Why the SOP rules are code.** "Four consecutive hours above 45% of the weekday daytime average" needs arithmetic over a whole week, which a 3B model cannot do reliably. The model decides what to check, and the code does the maths. The cost is that the limits exist in both the SOP files and the code, so a test fails if they stop matching.

### How small-model failures are handled

| Failure | Response |
| --- | --- |
| Tool call typed as text, or Python-style quotes | Parsed anyway |
| Special spaces and hyphens that look normal | Converted to plain characters before any check |
| Broken JSON | The model is told and tries again |
| Unknown tool | Error with the closest real name |
| Wrong or missing arguments | Error naming the field; plain names such as "Tower 2" are accepted |
| Same call repeated | Not run again; after two repeats, tools are withdrawn |
| Too many steps | Limit of 6 model calls |
| Real building or date swapped in for one that does not exist | Blocked, because the user's own words are checked |
| Number not in any tool result | One correction, then the tool output is returned |
| Says "work order created" when it was not | Same |
| Creates an order nobody asked for | Refused in code, whatever the model says |

## Model choice

`granite4.1:3b` (IBM, Apache 2.0), served by Ollama.

- **Within the limit.** `qwen3.5:4b` is popular for this job, but Ollama lists it at 4.21B parameters, over the 4B limit.
- **Good at the two skills needed.** IBM reports 60.8 on BFCL v3 (tool calling) and 82.3 on IFEval (following instructions) for the 3B model.
- **Fits the laptop.** It is a 2.1 GB download. It has no thinking phase, which would be slow on CPU.
- **Why Ollama.** It gives one container, a model download command, native tool calling and a way to ask whether the model is loaded.

Temperature is 0. Any Ollama model with tool support can be swapped in with `MODEL`.

## Context strategy

The window is set to 8,192 tokens, although the model supports more, because reading a prompt on CPU is slow.

1. **Old tool results are not kept.** Only questions and final answers go into history.
2. **History has its own budget** of about 1,500 tokens. The oldest turns drop out first.
3. **The current incident is stored separately** and added to each new question. "Raise the work order" still works after the original question has dropped out.
4. **Every request is measured before it is sent.** If it is too big, history is dropped, then older tool results are shortened. The estimate uses 3 characters per token, which is deliberately high.
5. **Fixed text comes first.** The system prompt and tools never change, so Ollama can reuse its cache for them.

## Grounding

Each number and code in an answer (such as `P1` or `HVAC-Critical`) must appear in a tool result, in an earlier checked answer of the session, or be a date the user typed. Rounding is allowed. New calculations are not.

## Decisions worth knowing

- **Data centre water.** Read literally, SOP-W01 raises a P1 at GIFT-D1 on all seven nights, because the building uses about 1.6 kl/h around the clock. The assistant reports it with a caution that it may be a steady load. The SOP probably needs an exception.
- **Duplicates.** The same incident never gets two work orders. A second request returns the first one.
- **Work orders outside the SOPs** use the operator's own words as the description, with P3 unless they state a priority.
- **"This week"** means 7 to 13 December 2026, the period the data covers.

## Results

In GitHub Codespaces (CPU only), the 10 sample queries took 7 to 56 seconds each. All 10 contained the expected facts: 9 answers passed the checks first time and 1 was repaired. See [transcript.md](transcript.md).

The first run also gave 10 correct replies, but 7 were fallbacks. The model writes special Unicode spaces and hyphens, and the number check rejected them. Converting them to plain characters fixed it.

## Known limitations

- Wording can still mislead. In query 7 the model says the incident "triggered a P3 work order". The SOP calls for one, but none was created. The false-claim check looks for words such as "created" and "raised", and missed this.
- The number check proves that a value came from a tool, not that it is attached to the right thing. Numbers written as words ("four hours") are not checked, and neither are statements without numbers.
- Work-order intent uses English patterns. Unusual wording may be refused, and the operator has to rephrase.
- Dates such as `09/12/2026` in a question are left to the model to interpret.
- Work orders cannot be closed or edited. There is no login or rate limit.
- SOP search is by keyword. It suits four files, not hundreds.
- One question is processed at a time, because the model runs on CPU.

## With another day

1. Build a set of about 50 questions with expected tool calls, and compare two or three models on it.
2. Check that each number is linked to the right building and time.
3. Stream answers, so that operators see progress on a slow CPU.
4. Read SOP limits from a structured block in the SOP files, so they exist in one place.
5. Add closing and editing of work orders, with user accounts and an audit trail.

## How AI was used

Claude (Anthropic) analysed the starter kit, designed the system, and wrote the code, tests and documentation.

I ran the service in GitHub Codespaces and ran the 10 sample queries twice. The output of the first run showed 7 fallback answers. Claude traced them to the special characters described under Results and fixed the code, and I ran everything again to confirm the fix.

## Time log

See [TIME_LOG.md](TIME_LOG.md).
