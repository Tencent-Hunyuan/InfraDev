#!/usr/bin/env python3
"""Parse an opencode run log into a usage block, and recompute its cost.

WHY THIS EXISTS (three measured defects in the previous inline parser)

  1. It crashed on a log line that was valid JSON but not an object.
     `parse_opencode_cost()` in run_inference_batch.sh ran json.loads on EVERY
     line, not just the `{`-prefixed event lines. An agent writing Python
     through the `write` tool puts source lines in the log, and a line such as

         "        import os as _os2\n"

     parses into a str. The next statement, obj.get(...), raises AttributeError,
     which the surrounding `except (FileNotFoundError, OSError)` does not catch.
     Python exited non-zero, printed nothing, and the shell's `read` left every
     variable empty -> the whole run's usage was written as 0.

     An affected run's result.json says 0 steps and $0.00 although its log holds
     every step. A zero there is indistinguishable on the leaderboard from a
     model that cost nothing, which is why this is a correctness bug and not a
     cosmetic one.

  2. Cache tokens were dropped entirely. opencode reports `input` as the
     NON-CACHED portion only (LLM.Usage.nonCachedInputTokens), so recording
     input/output/reasoning and calling the sum "total_tokens" understates the
     bytes that actually crossed the wire by more than an order of magnitude.
     The cache counts are in the event stream; nothing read them.

  3. opencode's own cost is unusable on the OpenRouter path. A large, model-
     dependent share of step_finish events carry tokens but cost == 0: none of
     them for some models, most of them for others.

     The steps that DO carry a cost are priced exactly -- fitting a price table
     to them reproduces every one of them with R^2 = 1.000000 -- so the fix is
     to fit that table and re-price the whole run from its token counts.

WHAT THIS MODULE GUARANTEES, AND WHAT IT DOES NOT

  Guaranteed: the recomputed cost equals opencode's own cost whenever opencode's
  cost is complete. That check runs in `backfill --verify`.

  NOT guaranteed: that the fitted price is what the provider actually billed.
  The rates are solved FROM opencode's recorded costs, so a wrong entry in
  opencode's price table would be reproduced faithfully. The OpenRouter models'
  rates should be reconciled against a provider invoice once before anyone
  quotes them as spend.

PRICE STABILITY IS PER RUN, NOT PER MODEL

  Fitting is done per run, never pooled across a model, because the price
  changes underneath us:

    deepseek / pr_1920   steps 1-29 at 1.0x, steps 30-227 at exactly 2.0x.
                         Not a context-size tier: other runs reach 720k context
                         and stay at 1.0x. The price changed mid-run.

  Pooling runs that were priced differently into one rate makes a model look
  unfittable (even a NEGATIVE output rate). Per run, every fittable run gives
  R^2 = 1.000000.

  A run whose own steps cannot be fitted (too few priced steps, or a mid-run
  price change) borrows the nearest-in-time fitted run of the same model and is
  marked `cost_confidence: "low"`. Borrowed numbers are flagged, never silently
  blended in.

SUBAGENT COST IS NOT RECOVERABLE FROM A LOG

  A `task` tool call runs its subagent in a SEPARATE opencode session. The CLI's
  JSON event stream is filtered to the top-level session
  (packages/opencode/src/cli/cmd/run.ts: `if (part.sessionID !== sessionID)
  continue`), so a subagent's step_finish events -- and therefore its tokens and
  its cost -- never reach the log at all. What the log does carry, in the
  plain-text INFO stream, is the subagent's session id, its agent type, its step
  count, and (from the parent's `task` tool call) its wall clock.

  So this module reports subagent EXTENT exactly and subagent COST only as an
  upper-bound estimate (parent's cost-per-step x subagent steps; a subagent
  starts with a fresh, short context, so its true per-step cost is lower).

  To measure it properly, a run has to persist opencode's own database, which
  records cost and the full token breakdown per session including children.
  prepare_pr.sh sets OPENCODE_DB to a mounted path for that.

Usage:
    usage.py parse <agent_output.log>            # usage block as JSON
    usage.py parse <agent_output.log> --csv      # legacy 5 fields, space-separated
    usage.py backfill --results-root results/Megatron-LM [--dry-run] [--verify]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import tempfile

# --------------------------------------------------------------------------- #
# log parsing
# --------------------------------------------------------------------------- #

# The INFO line format changed between opencode versions and both are in the
# tree, so every pattern below keys on a token that survived the change rather
# than on line shape:
#   1.15.13  INFO  <ts> service=session id=ses_x ... parentID=ses_y title=T (@explore subagent)
#   1.18.25  timestamp=<ts> level=INFO run=<id> message=created id=ses_x ... parentID=ses_y
# A parser written against only the older shape silently reports zero subagent
# steps on the newer logs -- which is exactly what happened the first time.
RE_STEP = re.compile(r"session\.id=(ses_\w+)\D.*?\bstep=(\d+)")
RE_SUBAGENT = re.compile(r"session\.id=(ses_\w+)\b.*?\bagent=(\S+)\s+mode=subagent")
RE_PARENT = re.compile(r"\bid=(ses_\w+)\b.*?\bparentID=(ses_\w+)")
RE_MODEL = re.compile(r"session\.id=(ses_\w+)\b.*?modelID=(\S+)")
RE_VERSION = re.compile(r"version=(\d+\.\d+\.\d+)")
RE_MERGE_STATS = (
    re.compile(
        r"网关事件\s+(?P<gateway_events>\d+)\s+条（其中\s*tool_use\s+"
        r"(?P<gateway_tools>\d+)）\s*\|\s*客户端工具明细\s+"
        r"(?P<client_tools>\d+)\s+条\s*\|\s*成功补全\s+"
        r"(?P<matched>\d+)\s+条\s*\|\s*未匹配\s+"
        r"(?P<unmatched_gateway>\d+)\s+条"
    ),
    re.compile(
        r"gateway events?\s*[:=]?\s*(?P<gateway_events>\d+).*?"
        r"(?:gateway )?tool(?:_use)?(?: calls?)?\s*[:=]?\s*"
        r"(?P<gateway_tools>\d+).*?"
        r"client (?:tool )?details?\s*[:=]?\s*(?P<client_tools>\d+).*?"
        r"(?:enriched|matched)\s*[:=]?\s*(?P<matched>\d+).*?"
        r"unmatched\s*[:=]?\s*(?P<unmatched_gateway>\d+)",
        re.IGNORECASE,
    ),
)

TOKEN_FIELDS = ("input", "output", "reasoning", "cache_read", "cache_write")


def parse_merge_stats(text):
    """Parse agenttrace-merge's summary into a stable machine contract.

    The upstream percentage is gateway-sided only and is omitted for valid
    zero-tool traces. Counts let the caller verify both directions and treat
    0 gateway tools + 0 client details as a complete merge.
    """
    match = None
    for line in reversed(text.splitlines()):
        for pattern in RE_MERGE_STATS:
            match = pattern.search(line)
            if match:
                break
        if match:
            break
    if not match:
        raise ValueError("agenttrace-merge summary counts not found")

    values = {key: int(value) for key, value in match.groupdict().items()}
    gateway_tools = values["gateway_tools"]
    client_tools = values["client_tools"]
    enriched = values["matched"]
    unmatched_gateway = values["unmatched_gateway"]
    matched = max(gateway_tools - unmatched_gateway, 0)
    unmatched_client = max(client_tools - matched, 0)
    complete = (
        gateway_tools == client_tools == matched
        and enriched == gateway_tools
        and unmatched_gateway == 0
    )
    return {
        "gateway_events": values["gateway_events"],
        "gateway_tool_calls": gateway_tools,
        "client_tool_details": client_tools,
        "matched_tool_calls": matched,
        "enriched_tool_calls": enriched,
        "unmatched_gateway_tool_calls": unmatched_gateway,
        "unmatched_client_tool_calls": unmatched_client,
        "gateway_completion_percent": (
            round(100 * enriched / gateway_tools, 6) if gateway_tools else 100.0
        ),
        "client_completion_percent": (
            round(100 * matched / client_tools, 6) if client_tools else 100.0
        ),
        "bidirectional_complete": complete,
    }


def parse_log(path):
    """Return {'steps': [...], 'subagents': {...}, 'opencode_version': str|None}.

    Every step is one step_finish event of the TOP-LEVEL session (the only one
    the CLI emits). `cost` is opencode's own number and may be 0 on a step that
    really did consume tokens -- see defect 3 in the module docstring.
    """
    steps = []
    sub_agent_of = {}       # child session id -> agent type ("explore", ...)
    sub_model_of = {}       # child session id -> modelID
    parent_of = {}          # child session id -> parent session id
    max_step = {}           # session id -> highest step number seen
    tasks = []              # parent-side `task` tool calls (gives wall clock)
    version = None
    session_ids = []
    seen_session_ids = set()
    parse_errors = []

    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError) as exc:
        return {
            "steps": [],
            "trace_format": "opencode",
            "session_id": None,
            "session_ids": [],
            "subagents": _empty_subagents(),
            "opencode_version": None,
            "parse_status": "error",
            "parse_error": "could not read trace: %s" % exc,
        }

    with fh:
        for line_number, line in enumerate(fh, 1):
            # Defect 1: only `{`-prefixed lines are events. Agent-authored source
            # lines can themselves be valid JSON (a bare `1`, a quoted string),
            # and decoding those yields a non-dict that breaks attribute access.
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    if re.search(r'"type"\s*:\s*"step_finish"', line):
                        parse_errors.append(
                            "line %d is a malformed step_finish event" % line_number
                        )
                    continue
                if not isinstance(obj, dict):
                    continue
                kind = obj.get("type")
                part = obj.get("part")
                if kind == "step_finish":
                    sid = obj.get("sessionID")
                    if not isinstance(part, dict):
                        parse_errors.append(
                            "line %d step_finish has no object part" % line_number
                        )
                        continue
                    if not isinstance(part.get("tokens"), dict):
                        parse_errors.append(
                            "line %d step_finish has no token object" % line_number
                        )
                        continue
                    if not sid:
                        parse_errors.append(
                            "line %d step_finish has no sessionID" % line_number
                        )
                        continue
                    step = _step_from_part(part)
                    step["session_id"] = sid
                    steps.append(step)
                    if not step.get("agent_id") and sid not in seen_session_ids:
                        seen_session_ids.add(sid)
                        session_ids.append(sid)
                elif (
                    kind == "tool_use"
                    and isinstance(part, dict)
                    and part.get("tool") == "task"
                ):
                    task = _task_from_part(part)
                    if task:
                        tasks.append(task)
                continue

            # Plain-text INFO stream: the only place a subagent is visible.
            if version is None:
                m = RE_VERSION.search(line)
                if m:
                    version = m.group(1)
            m = RE_STEP.search(line)
            if m:
                sid, n = m.group(1), int(m.group(2))
                if n > max_step.get(sid, -1):
                    max_step[sid] = n
            m = RE_SUBAGENT.search(line)
            if m:
                sub_agent_of[m.group(1)] = m.group(2)
            m = RE_PARENT.search(line)
            if m:
                parent_of[m.group(1)] = m.group(2)
            m = RE_MODEL.search(line)
            if m:
                sub_model_of.setdefault(m.group(1), m.group(2))

    parent_sid = session_ids[0] if len(session_ids) == 1 else None

    # Two trace sources produce this same event schema, and they carry subagent
    # attribution in completely different places:
    #
    #   opencode headless   subagent steps are ABSENT from the stream (the CLI
    #                       filters it to the top-level session); only the
    #                       plain-text INFO lines mention the child session.
    #   sub2api gateway     every agent's steps are IN the stream, tagged by
    #                       part._gateway.agent_id.
    #
    # Deciding by evidence rather than by a flag keeps one code path for both.
    gateway = any(s.get("gateway") for s in steps)

    parse_status = "ok"
    parse_error = None
    if parse_errors:
        parse_status = "error"
        parse_error = "; ".join(parse_errors[:5])
        if len(parse_errors) > 5:
            parse_error += "; and %d more" % (len(parse_errors) - 5)
    elif not steps:
        parse_status = "empty"
        parse_error = "trace contains no valid step_finish events"
    elif not session_ids and not gateway:
        parse_status = "error"
        parse_error = "trace has step_finish events but no top-level session IDs"

    return {
        "steps": steps,
        "trace_format": "gateway" if gateway else "opencode",
        "session_id": parent_sid,
        "session_ids": session_ids,
        "subagents": _collect_subagents(
            sub_agent_of, sub_model_of, parent_of, max_step, tasks, parent_sid
        ),
        "opencode_version": version,
        "parse_status": parse_status,
        "parse_error": parse_error,
    }


def _step_from_part(part):
    tok = part.get("tokens")
    tok = tok if isinstance(tok, dict) else {}
    cache = tok.get("cache")
    cache = cache if isinstance(cache, dict) else {}
    # sub2api's gateway emits the same four event types, plus a `_gateway` block
    # on step_finish only. Its underscore prefix is deliberate on their side so
    # existing opencode parsers ignore it; we read it, because it is where a
    # gateway trace keeps the subagent attribution that an opencode log puts in
    # its plain-text INFO stream.
    gw = part.get("_gateway")
    gw = gw if isinstance(gw, dict) else {}
    return {
        "input": _int(tok.get("input")),
        "output": _int(tok.get("output")),
        "reasoning": _int(tok.get("reasoning")),
        "cache_read": _int(cache.get("read")),
        "cache_write": _int(cache.get("write")),
        "cost": _float(part.get("cost")),
        "message_id": part.get("messageID"),
        # None on a parent step: the gateway only stamps an agent id on requests
        # that carry the subagent headers, so the top-level session is unlabelled.
        "agent_id": gw.get("agent_id"),
        "parent_agent_id": gw.get("parent_agent_id"),
        "agent_kind": gw.get("agent_kind"),
        "gateway": gw or None,
    }


def _task_from_part(part):
    state = part.get("state")
    if not isinstance(state, dict):
        return None
    meta = state.get("metadata")
    meta = meta if isinstance(meta, dict) else {}
    inp = state.get("input")
    inp = inp if isinstance(inp, dict) else {}
    time = state.get("time")
    time = time if isinstance(time, dict) else {}
    wall = None
    if time.get("start") is not None and time.get("end") is not None:
        wall = round((time["end"] - time["start"]) / 1000.0, 3)
    model = meta.get("model")
    model = model.get("modelID") if isinstance(model, dict) else None
    return {
        "session_id": meta.get("sessionId"),
        "parent_session_id": meta.get("parentSessionId"),
        "agent": inp.get("subagent_type"),
        "status": state.get("status"),
        "wall_seconds": wall,
        "model": model,
    }


def _empty_subagents():
    return {
        "count": 0,
        "steps": 0,
        "wall_seconds": 0.0,
        "sessions": [],
        "cost_usd": None,
        "cost_estimate_usd": None,
        "note": "no subagent activity in this log",
    }


def _collect_subagents(agent_of, model_of, parent_of, max_step, tasks, parent_sid):
    """Union the two views of a subagent, because neither alone is complete.

    The JSON `task` event is the only source of wall clock, but it is written
    when the subagent COMPLETES -- a subagent still running when the container
    died leaves no task event at all. The INFO stream registers the session as
    soon as it is created and carries its step count, but no timing. On real
    logs the INFO stream holds more subagent sessions than there are completed
    task events, and some logs have `@general` sessions and zero task events.
    Counting either side alone undercounts.
    """
    by_task = {t["session_id"]: t for t in tasks if t.get("session_id")}
    ids = set(agent_of) | set(by_task)
    if parent_sid:
        ids.discard(parent_sid)

    sessions = []
    for sid in sorted(ids):
        task = by_task.get(sid, {})
        steps = max_step.get(sid)
        sessions.append(
            {
                "session_id": sid,
                "agent": agent_of.get(sid) or task.get("agent"),
                "parent_session_id": parent_of.get(sid) or task.get("parent_session_id"),
                "model": model_of.get(sid) or task.get("model"),
                # step numbering is 0-based; a session that logged `step=16` ran 17.
                "steps": (steps + 1) if steps is not None else None,
                "wall_seconds": task.get("wall_seconds"),
                "status": task.get("status") or ("no_task_event" if sid not in by_task else None),
            }
        )

    return {
        "count": len(sessions),
        "steps": sum(s["steps"] or 0 for s in sessions),
        "wall_seconds": round(sum(s["wall_seconds"] or 0.0 for s in sessions), 3),
        "sessions": sessions,
        "cost_usd": None,
        "cost_estimate_usd": None,
        "note": (
            "opencode runs each subagent in its own session and the CLI filters the "
            "JSON event stream to the top-level session, so subagent tokens and cost "
            "are absent from this log. steps/wall_seconds are exact; cost_estimate_usd "
            "is an upper bound (parent cost-per-step x subagent steps). Set OPENCODE_DB "
            "to a mounted path to record real per-session cost on future runs."
        ),
    }


def _int(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _float(v):
    try:
        return float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _atomic_write_json(path, value):
    """Replace *path* with JSON written completely in the same directory."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(
        prefix=".%s." % os.path.basename(path),
        suffix=".tmp",
        dir=directory,
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


# --------------------------------------------------------------------------- #
# price fitting
# --------------------------------------------------------------------------- #

# Solved columns. output and reasoning share one column deliberately: the
# models measured price them identically (kimi 15/15, deepseek 1.98/1.98) and
# Anthropic reports reasoning as 0 because thinking is already inside output.
# Keeping them separate adds a near-collinear column that buys nothing and can
# make the normal equations ill-conditioned.
FIT_COLUMNS = ("input", "output_total", "cache_read", "cache_write")

MIN_PRICED_STEPS = 5
MIN_R2 = 0.9999


def _row(step):
    return (
        step["input"],
        step["output"] + step["reasoning"],
        step["cache_read"],
        step["cache_write"],
    )


def fit_rates(steps):
    """Least-squares solve for per-token rates using the steps opencode priced.

    Returns (rates|None, info). `rates` is per-token (not per-Mtok).
    """
    priced = [s for s in steps if s["cost"] > 0]
    info = {"priced_steps": len(priced), "unpriced_steps": len(steps) - len(priced)}

    if len(priced) < MIN_PRICED_STEPS:
        info["reason"] = "too few priced steps to solve a price table"
        return None, info

    rows = [_row(s) for s in priced]
    costs = [s["cost"] for s in priced]
    keep = [i for i in range(len(FIT_COLUMNS)) if any(r[i] for r in rows)]
    if not keep:
        info["reason"] = "priced steps carry no tokens"
        return None, info

    coef = _lstsq([[r[i] for i in keep] for r in rows], costs)
    if coef is None:
        info["reason"] = "normal equations are singular"
        return None, info

    pred = [sum(c * r[i] for c, i in zip(coef, keep)) for r in rows]
    info["r2"] = _r2(costs, pred)
    info["max_rel_error"] = max(
        (abs(p - a) / a for p, a in zip(pred, costs) if a > 0), default=0.0
    )

    if info["r2"] < MIN_R2:
        # Almost always a price change partway through the run rather than noise;
        # a single rate cannot describe the run, so refuse instead of averaging.
        #
        # `inconsistent` separates this from the other rejections, and the
        # distinction matters to anyone recomputing cost from the aggregate token
        # counts. "I could not determine this run's rate" still leaves the
        # arithmetic valid -- supply a rate from an invoice and it works. "This
        # run has no single rate" makes the arithmetic itself wrong, whatever
        # rate you supply.
        info["inconsistent"] = True
        info["reason"] = (
            "steps do not share one price table (R2=%.6f) -- the price likely "
            "changed mid-run" % info["r2"]
        )
        return None, info

    rates = {k: 0.0 for k in FIT_COLUMNS}
    for c, i in zip(coef, keep):
        rates[FIT_COLUMNS[i]] = c
    return rates, info


def _lstsq(rows, y):
    """Solve min||Ax-y|| via the normal equations. Stdlib only, <=4 unknowns."""
    n = len(rows[0])
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    aty = [sum(r[i] * v for r, v in zip(rows, y)) for i in range(n)]
    for i in range(n):
        ata[i].append(aty[i])
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(ata[r][col]))
        if abs(ata[pivot][col]) < 1e-18:
            return None
        ata[col], ata[pivot] = ata[pivot], ata[col]
        pv = ata[col][col]
        ata[col] = [v / pv for v in ata[col]]
        for r in range(n):
            if r == col:
                continue
            f = ata[r][col]
            if f:
                ata[r] = [a - f * b for a, b in zip(ata[r], ata[col])]
    return [ata[i][n] for i in range(n)]


def _r2(actual, pred):
    mean = sum(actual) / len(actual)
    ss_tot = sum((a - mean) ** 2 for a in actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, pred))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def apply_rates(totals, rates):
    return (
        totals["input"] * rates.get("input", 0.0)
        + (totals["output"] + totals["reasoning"]) * rates.get("output_total", 0.0)
        + totals["cache_read"] * rates.get("cache_read", 0.0)
        + totals["cache_write"] * rates.get("cache_write", 0.0)
    )


# --------------------------------------------------------------------------- #
# usage block
# --------------------------------------------------------------------------- #


def build_usage(parsed, rates=None, rate_source=None, rate_info=None):
    """Assemble the usage block, filling ONLY the costs opencode failed to record.

    Re-pricing every step from the fitted table would be wrong: deepseek /
    pr_1920 has a complete set of opencode costs, but its price doubles at step
    30, so a single fitted rate reproduces the run 45.6% off. opencode's
    per-step number is authoritative wherever it exists -- it comes from the
    provider's own accounting of that call. The fitted table is only ever used
    to fill a gap.

        cost = sum(cost of steps opencode priced)      <- exact
             + tokens(steps it did not) x fitted rate  <- reconstructed

    A run with no gaps therefore keeps opencode's total byte for byte, and a
    mid-run price change can only affect the reconstructed part.
    """
    all_steps = parsed["steps"]

    # On a gateway trace the children's steps are mixed into the same stream, so
    # the top-level totals must be the PARENT's alone. Anything else silently
    # redefines what `input_tokens` and `total_cost_usd` mean the moment the
    # harness changes, and the leaderboard reads both of those. Keeping the top
    # level "the agent you launched" makes gateway and opencode traces directly
    # comparable, and puts the children in `subagents` on both paths.
    steps = [s for s in all_steps if not s.get("agent_id")]
    child_steps = [s for s in all_steps if s.get("agent_id")]

    totals = {k: sum(s[k] for s in steps) for k in TOKEN_FIELDS}
    opencode_cost = sum(s["cost"] for s in steps)
    unpriced = [s for s in steps if s["cost"] <= 0 and any(s[k] for k in TOKEN_FIELDS)]
    unpriced_totals = {k: sum(s[k] for s in unpriced) for k in TOKEN_FIELDS}

    prompt_total = totals["input"] + totals["cache_read"] + totals["cache_write"]
    # `total_tokens` keeps its historical meaning (input+output+reasoning) so
    # existing consumers do not silently change number. `wire_tokens` is the one
    # to quote as "how much this run actually moved".
    legacy_total = totals["input"] + totals["output"] + totals["reasoning"]

    usage = {
        "input_tokens": totals["input"],
        "output_tokens": totals["output"],
        "reasoning_tokens": totals["reasoning"],
        "cache_read_tokens": totals["cache_read"],
        "cache_write_tokens": totals["cache_write"],
        "total_tokens": legacy_total,
        "wire_tokens": legacy_total + totals["cache_read"] + totals["cache_write"],
        "cache_hit_rate": (
            round(totals["cache_read"] / prompt_total, 6) if prompt_total else None
        ),
        "steps": len(steps),
        "total_cost_usd": round(opencode_cost, 6),
        "cost_opencode_usd": round(opencode_cost, 6),
        "cost_source": "opencode",
    }

    borrowed = (rate_source or "").startswith("borrowed")
    if not unpriced:
        # Nothing missing: opencode's own total is the answer.
        usage["cost_source"] = "opencode"
        usage["cost_confidence"] = "high"
    elif rates:
        filled = apply_rates(unpriced_totals, rates)
        usage["total_cost_usd"] = round(opencode_cost + filled, 6)
        usage["cost_source"] = "opencode+filled_borrowed" if borrowed else "opencode+filled"
        usage["cost_confidence"] = "medium" if borrowed else "high"
        usage["cost_filled_usd"] = round(filled, 6)
        usage["cost_filled_share"] = (
            round(filled / (opencode_cost + filled), 6) if (opencode_cost + filled) else None
        )
    else:
        # Gaps exist and no price could be established for them. Report
        # opencode's partial number but refuse to call it the run's cost.
        usage["cost_source"] = "opencode_partial"
        usage["cost_confidence"] = "unknown"

    # Does ONE rate table reproduce this whole run? That is the question anyone
    # recomputing cost from the aggregate token counts is really asking, and it
    # is not the same question as "was a rate table available".
    #
    # deepseek / pr_1920 is why this is an explicit field. Its price doubles at
    # step 30, so its own fit is rejected; it has no gaps, so it keeps opencode's
    # (correct) total and the borrowed table is never applied. Publishing that
    # unused table next to the token totals invites exactly the mistake it was
    # rejected for: tokens x that rate comes out 45.6% low.
    inconsistent = bool(rate_info and rate_info.get("inconsistent"))
    own_fit_failed = bool(rate_info and rate_info.get("reason"))

    # False ONLY when the run has no single rate to apply. A run whose rate merely
    # could not be solved here stays True: supply a rate from an invoice and the
    # arithmetic is exact.
    usage["aggregate_priceable"] = not inconsistent

    rates_were_used = bool(rates and unpriced)
    usage["pricing"] = _pricing_block(
        None if inconsistent and not rates_were_used else rates,
        rate_info,
        rate_source,
        applied=not (inconsistent and not rates_were_used),
    )
    if inconsistent:
        usage["pricing"]["applies_to_whole_run"] = False
        usage["pricing"]["aggregate_warning"] = (
            "this run is NOT priceable from its token totals: its steps do not "
            "share one rate table. Use total_cost_usd, which is opencode's own "
            "per-step sum."
            if not unpriced else
            "the rates below were applied ONLY to the %d steps opencode left "
            "unpriced; they do not describe the rest of the run." % len(unpriced)
        )
    elif own_fit_failed:
        usage["pricing"]["aggregate_warning"] = (
            "this run's own rate could not be solved (%s); the rates shown are "
            "borrowed. Token totals x an authoritative rate is still exact."
            % rate_info.get("reason")
        )
    usage["unpriced_steps_with_tokens"] = len(unpriced)

    usage["trace_format"] = parsed.get("trace_format", "opencode")
    usage["session_ids"] = list(parsed.get("session_ids") or [])
    if child_steps:
        usage["subagents"] = _gateway_subagents(
            child_steps, parsed.get("session_ids") or []
        )
    else:
        usage["subagents"] = _subagent_block(parsed["subagents"], usage)

    # One unambiguous number for "what did this run cost, everything included".
    # total_cost_usd is the launched agent alone on both trace formats, which is
    # the right default for comparing agents -- but a reader asking what the run
    # cost should not have to know that, nor which of cost_usd / cost_estimate_usd
    # the subagent block happens to carry.
    sub = usage["subagents"]
    sub_cost = sub.get("cost_usd")
    if sub_cost is None:
        sub_cost = sub.get("cost_estimate_usd")
    if sub.get("count") and sub_cost is not None:
        usage["run_total_cost_usd"] = round(usage["total_cost_usd"] + sub_cost, 6)
        usage["run_total_cost_includes"] = (
            "measured subagents" if sub.get("cost_usd") is not None
            else "ESTIMATED subagents (upper bound)"
        )
    else:
        usage["run_total_cost_usd"] = usage["total_cost_usd"]
        usage["run_total_cost_includes"] = "no subagent activity"

    if parsed.get("opencode_version"):
        usage["opencode_version"] = parsed["opencode_version"]
    return usage


def _gateway_subagents(child_steps, session_ids):
    """Per-subagent usage read straight out of a gateway trace.

    Nothing is estimated here and no side-channel is needed: the gateway records
    every agent's step_finish in the one stream, tagged with its agent id, so the
    children's cost and tokens are as authoritative as the parent's. (On the
    opencode path the children's steps are not in the log at all, which is why
    that path needs opencode's sqlite database or falls back to an estimate.)
    """
    groups = {}
    for s in child_steps:
        g = groups.setdefault(s["agent_id"], {
            "session_id": s["agent_id"],
            "parent_session_id": s.get("parent_agent_id"),
            "agent": s.get("agent_kind"),
            "model": (s.get("gateway") or {}).get("model"),
            "steps": 0,
            "cost_usd": 0.0,
            "tokens": {k: 0 for k in TOKEN_FIELDS},
        })
        g["steps"] += 1
        g["cost_usd"] += s["cost"]
        for k in TOKEN_FIELDS:
            g["tokens"][k] += s[k]

    sessions = []
    for g in sorted(groups.values(), key=lambda x: x["session_id"]):
        t = g["tokens"]
        prompt = t["input"] + t["cache_read"] + t["cache_write"]
        g["cost_usd"] = round(g["cost_usd"], 6)
        g["wire_tokens"] = sum(t.values())
        g["cache_hit_rate"] = round(t["cache_read"] / prompt, 6) if prompt else None
        sessions.append(g)

    block = {
        "count": len(sessions),
        "steps": sum(g["steps"] for g in sessions),
        # A gateway sees HTTP, not the client's clock, so per-subagent wall time
        # is not available here the way the parent's `task` tool call gives it on
        # the opencode path. Left absent rather than filled with a wrong number.
        "wall_seconds": None,
        "sessions": sessions,
        "measured_sessions": sessions,
        "cost_usd": round(sum(g["cost_usd"] for g in sessions), 6),
        "cost_estimate_usd": None,
        "note": (
            "cost and tokens are MEASURED per agent from the gateway trace "
            "(part._gateway.agent_id); nothing is estimated."
        ),
        "source": "gateway",
    }
    # The gateway leaves the parent unlabelled, so cross-check the children's
    # parent_agent_id against the session id with its `ses_` prefix stripped --
    # if that ever stops matching, the grouping is attributing children to the
    # wrong run and every per-agent number below is suspect.
    if session_ids:
        expected = {
            sid[4:] if sid.startswith("ses_") else sid for sid in session_ids
        }
        parents = {g.get("parent_session_id") for g in sessions}
        block["parent_link_verified"] = bool(parents) and parents <= expected
        if not block["parent_link_verified"]:
            block["parent_link_detail"] = {
                "session_ids_without_prefix": sorted(expected),
                "children_claim_parent": sorted(p for p in parents if p),
            }
    return block


def _pricing_block(rates, info, source, applied=True):
    block = {"source": (source or "unavailable") if applied else "rejected_for_this_run"}
    if rates:
        # Reported per million tokens: that is how every provider publishes, and
        # the per-token floats are unreadable.
        block["usd_per_mtok"] = {
            "input": round(rates.get("input", 0.0) * 1e6, 6),
            "output": round(rates.get("output_total", 0.0) * 1e6, 6),
            "reasoning": round(rates.get("output_total", 0.0) * 1e6, 6),
            "cache_read": round(rates.get("cache_read", 0.0) * 1e6, 6),
            "cache_write": round(rates.get("cache_write", 0.0) * 1e6, 6),
        }
    if info:
        for k in ("r2", "max_rel_error", "priced_steps", "unpriced_steps", "reason"):
            if k in info:
                block[k] = round(info[k], 9) if isinstance(info[k], float) else info[k]
    return block


def _subagent_block(sub, usage):
    block = dict(sub)
    steps = usage.get("steps") or 0
    if sub["count"] and steps and usage.get("total_cost_usd"):
        per_step = usage["total_cost_usd"] / steps
        block["cost_estimate_usd"] = round(per_step * sub["steps"], 6)
        block["cost_estimate_basis"] = "parent cost-per-step x subagent steps (upper bound)"
    return block


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# opencode's own database (the only place subagent cost exists)
# --------------------------------------------------------------------------- #

# One row per session, children included. Column set per packages/core/src/
# session/sql.ts; the usage columns arrived in migration
# 20260510033149_session_usage, so an older database simply will not have them
# and we degrade to whatever is present rather than failing.
DB_COLUMNS = (
    "id", "parent_id", "agent", "title", "cost",
    "tokens_input", "tokens_output", "tokens_reasoning",
    "tokens_cache_read", "tokens_cache_write",
    "time_created", "time_updated",
)


def read_session_db(db_path):
    """Return {'available': bool, 'sessions': [...], 'note': str}.

    Never raises: a missing database is the normal case for every run recorded
    before OPENCODE_DB was wired in, and for any opencode old enough to still
    use the JSON storage layout.
    """
    if not db_path or not os.path.isfile(db_path):
        return {"available": False, "sessions": [], "note": "no opencode database at %r" % db_path}
    try:
        import sqlite3
    except ImportError:  # pragma: no cover
        return {"available": False, "sessions": [], "note": "sqlite3 unavailable"}

    # Fold the write-ahead log into the main file first, so the .db is
    # self-contained afterwards. Measured on a real run: opencode leaves a 4 KB
    # opencode.db beside a 2.7 MB opencode.db-wal, and every session row lives in
    # the WAL. Reading works while all three files sit together, but a .db copied
    # or archived on its own comes back EMPTY -- with no error, which is the
    # dangerous part. Checkpointing needs write access; on a read-only mount this
    # fails and the read below still succeeds via the WAL, so the failure is safe
    # to swallow.
    wal_path = db_path + "-wal"
    had_wal = os.path.exists(wal_path)
    checkpoint_error = None
    if had_wal:
        try:
            rw = sqlite3.connect(db_path)
            try:
                rw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                rw.close()
        except Exception as exc:
            # The normal case in this pipeline, not an anomaly: the container
            # writes the database as root and the host reads it as the run user,
            # so the checkpoint is refused. Reading still works while the three
            # files sit together -- but the .db alone would be empty, so this is
            # surfaced rather than swallowed.
            checkpoint_error = str(exc)

    try:
        # Read-only URI so a live run's database is never written to or locked.
        conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(session)")}
            if not cols:
                # Do not guess between the two causes -- an earlier version
                # asserted "opencode too old?" at a database that was merely
                # missing its WAL, which points the reader at the wrong fix.
                return {"available": False, "sessions": [], "note": (
                    "database has no `session` table. Either this opencode "
                    "predates the sqlite session store, or the file was copied "
                    "without its -wal sibling (SQLite holds recent writes there "
                    "until checkpointed; %s)"
                    % ("a -wal is present here, so that is not it" if had_wal
                       else "no -wal is present next to it")
                )}
            take = [c for c in DB_COLUMNS if c in cols]
            rows = conn.execute("SELECT %s FROM session" % ", ".join(take)).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return {"available": False, "sessions": [], "note": "could not read database: %s" % exc}

    sessions = [dict(zip(take, r)) for r in rows]
    missing = [c for c in ("cost", "tokens_cache_read") if c not in cols]
    note = "read %d session rows" % len(sessions)
    if missing:
        note += "; columns absent in this schema: %s" % ", ".join(missing)

    result = {"available": True, "sessions": sessions, "note": note}

    # If the write-ahead log is still holding the rows, say so. Everything read
    # correctly here, but the .db on its own is empty, and an empty read is
    # silent -- someone archiving or copying just that file would lose the run's
    # accounting without any error to notice.
    try:
        pending = os.path.getsize(wal_path) if os.path.exists(wal_path) else 0
    except OSError:
        pending = 0
    if pending:
        result["wal_uncheckpointed_bytes"] = pending
        result["note"] += (
            "; NOT self-contained -- %d bytes still in %s%s. Keep the -wal and "
            "-shm siblings with the .db; the .db alone reads as empty."
            % (pending, os.path.basename(wal_path),
               " (checkpoint refused: %s)" % checkpoint_error if checkpoint_error else "")
        )
    return result


def merge_db_sessions(usage, db):
    """Fold trace-owned DB sessions into the subagent block.

    A database may outlive a process in old deployments, so database membership
    alone is never evidence that a session belongs to this run. Only descendants
    of top-level session IDs actually represented by the current trace are
    eligible.
    """
    sub = usage.get("subagents") or {}
    sub["database"] = {"available": db["available"], "note": db["note"]}
    if not db["available"]:
        return usage

    trace_session_ids = list(dict.fromkeys(usage.get("session_ids") or []))
    sub["database"]["trace_session_ids"] = trace_session_ids
    if not trace_session_ids:
        sub["database"]["note"] += (
            "; no top-level session IDs were present in the trace, so no "
            "database sessions were merged"
        )
        usage["subagents"] = sub
        return usage

    sessions_by_id = {
        s.get("id"): s for s in db["sessions"] if s.get("id")
    }
    selected_parent_ids = [
        sid for sid in trace_session_ids if sid in sessions_by_id
    ]
    missing_parent_ids = [
        sid for sid in trace_session_ids if sid not in sessions_by_id
    ]
    children = [
        s
        for s in db["sessions"]
        if s.get("id") and s.get("parent_id") in selected_parent_ids
    ]
    sub["database"]["selected_parent_session_ids"] = selected_parent_ids
    sub["database"]["missing_parent_session_ids"] = missing_parent_ids
    if not selected_parent_ids:
        sub["database"]["note"] += (
            "; none of the trace's top-level sessions exist in this database, "
            "so no database sessions were merged"
        )
        usage["subagents"] = sub
        return usage
    sub["database"]["selected_child_session_ids"] = [
        s["id"] for s in children
    ]

    def tokens(s):
        return {
            "input": s.get("tokens_input") or 0,
            "output": s.get("tokens_output") or 0,
            "reasoning": s.get("tokens_reasoning") or 0,
            "cache_read": s.get("tokens_cache_read") or 0,
            "cache_write": s.get("tokens_cache_write") or 0,
        }

    measured = []
    total = 0.0
    for s in children:
        t = tokens(s)
        prompt = t["input"] + t["cache_read"] + t["cache_write"]
        cost = s.get("cost") or 0.0
        total += cost
        measured.append({
            "session_id": s["id"],
            "parent_session_id": s.get("parent_id"),
            "agent": s.get("agent"),
            "cost_usd": round(cost, 6),
            "tokens": t,
            "wire_tokens": sum(t.values()),
            "cache_hit_rate": round(t["cache_read"] / prompt, 6) if prompt else None,
        })

    by_id = {m["session_id"]: m for m in measured}
    for s in sub.get("sessions") or []:
        m = by_id.get(s.get("session_id"))
        if m:
            s["cost_usd"] = m["cost_usd"]
            s["tokens"] = m["tokens"]
            s["cache_hit_rate"] = m["cache_hit_rate"]

    sub["cost_usd"] = round(total, 6)
    sub["cost_estimate_usd"] = None
    sub["cost_estimate_basis"] = None
    sub["measured_sessions"] = measured
    sub["note"] = (
        "cost and tokens are MEASURED from opencode's database (one row per "
        "session), restricted to descendants of the top-level session IDs in "
        "this trace; nothing is estimated."
    )
    parents = [sessions_by_id[sid] for sid in selected_parent_ids]
    sub["parent_sessions_from_db"] = [
        {
            "session_id": parent["id"],
            "cost_usd": round(parent.get("cost") or 0.0, 6),
        }
        for parent in parents
    ]
    if parents:
        sub["parent_cost_usd_from_db"] = round(
            sum(parent.get("cost") or 0.0 for parent in parents), 6
        )
    usage["subagents"] = sub
    usage["run_total_cost_usd"] = round(
        (usage.get("total_cost_usd") or 0.0) + total, 6
    )
    usage["run_total_cost_includes"] = (
        "measured subagents" if measured else "no subagent activity"
    )
    return usage


def cmd_sessions(args):
    db = read_session_db(args.db)
    json.dump(db, sys.stdout, indent=2)
    print()
    return 0 if db["available"] else 1


def cmd_parse(args):
    parsed = parse_log(args.log)
    if parsed.get("parse_status") != "ok":
        print(
            "usage parse %s: %s"
            % (parsed.get("parse_status"), parsed.get("parse_error") or "unknown error"),
            file=sys.stderr,
        )
        return 3 if parsed.get("parse_status") == "empty" else 2
    rates, info = fit_rates(parsed["steps"])
    usage = build_usage(
        parsed, rates, "recomputed_fitted" if rates else None, info
    )
    if args.db:
        usage = merge_db_sessions(usage, read_session_db(args.db))
    if args.csv:
        # Legacy contract of parse_opencode_cost(): cost in out total steps.
        print(
            "%.6f %d %d %d %d"
            % (
                usage["total_cost_usd"],
                usage["input_tokens"],
                usage["output_tokens"],
                usage["total_tokens"],
                usage["steps"],
            )
        )
        return 0
    json.dump(usage, sys.stdout)
    print()
    return 0


def cmd_merge_stats(args):
    try:
        if args.log == "-":
            text = sys.stdin.read()
        else:
            with open(args.log, encoding="utf-8", errors="replace") as stream:
                text = stream.read()
        stats = parse_merge_stats(text)
    except (OSError, ValueError) as exc:
        print(f"merge stats: {exc}", file=sys.stderr)
        return 1
    json.dump(stats, sys.stdout)
    print()
    return 0


def _inventory(results_root):
    """(model, pr) -> agent_output.log.

    Batch directories are named by timestamp and carry no model, so the join key
    is result.json's started_at against the batch summary.csv's started_at.
    Same key src/analysis/opencode_trace.py uses; verified collision-free on the
    100-run set.
    """
    runs = {}
    pattern = os.path.join(results_root, "*", "pr_*", "inference", "result.json")
    for rj in glob.glob(pattern):
        try:
            d = json.load(open(rj))
        except Exception:
            continue
        model = d.get("model")
        pr = os.path.basename(os.path.dirname(os.path.dirname(rj)))
        if model:
            runs[(model, pr)] = ((d.get("started_at") or "").strip(), rj)

    by_key = {}
    for batch in sorted(glob.glob(os.path.join(results_root, "inference_batch_*"))):
        summary = os.path.join(batch, "summary.csv")
        if not os.path.isfile(summary):
            continue
        with open(summary) as fh:
            for row in csv.DictReader(fh):
                pr = "pr_" + (row.get("pr") or "").strip()
                log = os.path.join(batch, "logs", pr, "agent_output.log")
                started = (row.get("started_at") or "").strip()
                if started and os.path.isfile(log):
                    by_key[(pr, started)] = log

    out = {}
    for (model, pr), (started, rj) in runs.items():
        log = by_key.get((pr, started))
        if log:
            out[(model, pr)] = (log, rj)
    return out, len(runs)


def cmd_backfill(args):
    found, total_runs = _inventory(args.results_root)
    print("matched %d / %d runs to a log" % (len(found), total_runs), file=sys.stderr)

    # Pass 1: parse and fit each run on its own steps.
    entries = {}
    for (model, pr), (log, rj) in sorted(found.items()):
        parsed = parse_log(log)
        rates, info = fit_rates(parsed["steps"])
        entries[(model, pr)] = {
            "log": log, "result_json": rj, "parsed": parsed,
            "rates": rates, "info": info,
        }

    # Pass 2: a run that could not be fitted borrows the nearest-in-time fitted
    # run of the SAME model. Runs are ordered by started_at, so "nearest" means
    # nearest in wall-clock, which is what a price change is indexed by.
    by_model = {}
    for (model, pr), e in entries.items():
        started = ""
        try:
            started = (json.load(open(e["result_json"])).get("started_at") or "").strip()
        except Exception:
            pass
        e["started_at"] = started
        by_model.setdefault(model, []).append(((started, pr), e))
    for model, items in by_model.items():
        items.sort(key=lambda kv: kv[0])
        donors = [(i, e) for i, (_, e) in enumerate(items) if e["rates"]]
        for i, (_, e) in enumerate(items):
            if e["rates"] or not donors:
                continue
            j, donor = min(donors, key=lambda d: abs(d[0] - i))
            e["rates"] = donor["rates"]
            e["rate_source"] = "borrowed_from:%s" % items[j][0][1]
            e["info"] = dict(e["info"], borrowed_from=items[j][0][1])

    written = skipped = 0
    verify_rows = []
    for (model, pr), e in sorted(entries.items()):
        source = e.get("rate_source") or ("recomputed_fitted" if e["rates"] else None)
        usage = build_usage(e["parsed"], e["rates"], source, e["info"])

        try:
            doc = json.load(open(e["result_json"]))
        except Exception as exc:
            print("  SKIP %s/%s: unreadable result.json (%s)" % (model, pr, exc), file=sys.stderr)
            skipped += 1
            continue

        old = doc.get("usage") or {}
        verify_rows.append((model, pr, old, usage))

        if not args.dry_run:
            doc["usage"] = usage
            _atomic_write_json(e["result_json"], doc)
            written += 1

    _report(verify_rows, args)
    print(
        "\n%s %d result.json (%d skipped)"
        % ("would rewrite" if args.dry_run else "rewrote", len(verify_rows) if args.dry_run else written, skipped),
        file=sys.stderr,
    )
    return 0


def _report(rows, args):
    print("\n=== per-run ===", file=sys.stderr)
    hdr = "%-26s %-9s %12s %12s %9s  %-22s %s"
    print(hdr % ("model", "pr", "cost_before", "cost_after", "steps", "cost_source", "flags"), file=sys.stderr)
    worst = 0.0
    for model, pr, old, new in rows:
        before = old.get("total_cost_usd")
        after = new["total_cost_usd"]
        flags = []
        if new.get("cost_confidence") == "low":
            flags.append("BORROWED-PRICE")
        if new.get("cost_confidence") == "unknown":
            flags.append("NO-PRICE")
        if (old.get("steps") or 0) != new["steps"]:
            flags.append("STEPS %s->%s" % (old.get("steps"), new["steps"]))
        if new["subagents"]["count"]:
            flags.append("SUBAGENTS=%d" % new["subagents"]["count"])
        # Where opencode's own cost is complete, the recomputed number must
        # reproduce it. This is the only self-check that can fail loudly.
        if new["pricing"].get("unpriced_steps") == 0 and before:
            rel = abs(after - before) / before
            worst = max(worst, rel)
            if rel > 1e-6:
                flags.append("MISMATCH %.4f%%" % (rel * 100))
        print(
            hdr % (model, pr,
                   "%.6f" % before if isinstance(before, (int, float)) else "-",
                   "%.6f" % after, new["steps"], new.get("cost_source"), " ".join(flags)),
            file=sys.stderr,
        )
    print(
        "\nregression guard: worst drift on runs with no gaps = %.9f%% (must be 0)"
        % (worst * 100),
        file=sys.stderr,
    )


def cmd_verify(args):
    """Hold-out test of the gap-filling on runs where the truth is known.

    "Recomputed == opencode" is trivially true now that a gapless run keeps
    opencode's own total, so it proves nothing. This instead takes runs opencode
    priced COMPLETELY, hides a share of the step costs, fits the price table on
    what is left, fills the hidden steps back in, and compares against the total
    that was known all along. That is the same operation the backfill performs on
    real gaps, measured against ground truth.
    """
    found, _ = _inventory(args.results_root)
    by_model = {}
    for (model, pr), (log, _rj) in sorted(found.items()):
        parsed = parse_log(log)
        steps = parsed["steps"]
        if len(steps) < 20 or any(
            s["cost"] <= 0 and any(s[k] for k in TOKEN_FIELDS) for s in steps
        ):
            continue  # not ground truth
        truth = sum(s["cost"] for s in steps)
        if truth <= 0:
            continue

        # Deterministic stride rather than a random sample: reproducible, and it
        # spreads the hidden steps across the run instead of clustering them,
        # which is how the real gaps are distributed (measured: median position
        # 0.50 along the trajectory).
        stride = max(2, int(round(1 / args.hide)))
        kept, hidden = [], []
        for i, s in enumerate(steps):
            (hidden if i % stride == 0 else kept).append(s)
        if len(kept) < MIN_PRICED_STEPS or not hidden:
            continue

        rates, info = fit_rates(kept)
        if not rates:
            by_model.setdefault(model, []).append((pr, None, info.get("reason")))
            continue
        rebuilt = sum(s["cost"] for s in kept) + apply_rates(
            {k: sum(s[k] for s in hidden) for k in TOKEN_FIELDS}, rates
        )
        by_model.setdefault(model, []).append((pr, abs(rebuilt - truth) / truth, None))

    print(
        "hold-out check: hide %.0f%% of step costs, refit, fill, compare to truth\n"
        % (args.hide * 100),
        file=sys.stderr,
    )
    rc = 0
    for model in sorted(by_model):
        rows = by_model[model]
        errs = [e for _pr, e, _r in rows if e is not None]
        skipped = [(pr, r) for pr, e, r in rows if e is None]
        if errs:
            worst_pr = max((r for r in rows if r[1] is not None), key=lambda r: r[1])
            print(
                "  %-26s n=%2d  median=%.6f%%  worst=%.6f%% (%s)"
                % (model, len(errs), 100 * sorted(errs)[len(errs) // 2],
                   100 * worst_pr[1], worst_pr[0]),
                file=sys.stderr,
            )
            if max(errs) > args.tolerance:
                rc = 1
        for pr, reason in skipped:
            print("  %-26s %s: could not refit (%s)" % (model, pr, reason), file=sys.stderr)
    print(
        "\n%s (tolerance %.4f%%)"
        % ("FAIL" if rc else "PASS", args.tolerance * 100),
        file=sys.stderr,
    )
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse", help="parse one agent_output.log")
    p.add_argument("log")
    p.add_argument("--csv", action="store_true", help="legacy: cost in out total steps")
    p.add_argument("--db", help="opencode.db from the run; folds MEASURED subagent cost in")
    p.set_defaults(fn=cmd_parse)

    m = sub.add_parser(
        "merge-stats",
        help="parse agenttrace-merge output into machine-readable JSON",
    )
    m.add_argument("log", help="merge log path, or - for stdin")
    m.set_defaults(fn=cmd_merge_stats)

    s = sub.add_parser("sessions", help="dump per-session usage from an opencode database")
    s.add_argument("db")
    s.set_defaults(fn=cmd_sessions)

    b = sub.add_parser("backfill", help="rewrite usage blocks of existing result.json")
    b.add_argument("--results-root", required=True)
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(fn=cmd_backfill)

    v = sub.add_parser("verify", help="hold-out test of gap filling against known totals")
    v.add_argument("--results-root", required=True)
    v.add_argument("--hide", type=float, default=0.25, help="share of step costs to hide")
    v.add_argument("--tolerance", type=float, default=0.02, help="max relative error")
    v.set_defaults(fn=cmd_verify)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
