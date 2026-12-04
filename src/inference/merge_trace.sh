#!/usr/bin/env bash
# Merge a sub2api gateway trace with the harness's own client log.
#
# WHY A WRAPPER AND NOT A BARE CALL
#
# The gateway is an HTTP observer, so two things it can never see are how long a
# tool took and what exit code it returned; those live only in the client's own
# log. `agenttrace-merge` folds them in. It reports a completion rate, and the
# handbook says anything under 100% needs investigating -- but nothing enforces
# that, and the failure is quiet:
#
#   Measured: pointing -client at a directory that also
#   held the gateway JSONL and a previous merged output produced a summary of
#   0 tool calls enriched, 7 unmatched and a 0.0% completion rate,
#   and still exited 0, still wrote a valid-looking merged.jsonl. Every tool in
#   it had no timing and no exit code. Re-running against a directory holding
#   only the rollout files gave 100% and output byte-identical to the reference
#   merge. So the whole difference between a correct trace and a silently
#   gutted one is which files happen to sit in that directory.
#
# This wrapper therefore: refuses a client directory that contains anything but
# client logs, and treats the completion rate as a hard gate.
#
# Usage:
#   merge_trace.sh --gateway <gateway.jsonl> --client <file|dir> --out <merged.jsonl>
#                  [--stats-out <stats.json>] [--allow-partial]
#
# Binary resolution, in order:
#   $AGENTTRACE_MERGE_BIN        an explicit path
#   $XDG_CACHE_HOME/infradev/agenttrace-merge/agenttrace-merge
#                               a locally cached build
#   ./tools/agenttrace-merge     a legacy prebuilt binary beside the pipeline
#   $SUB2API_DIR/backend         built on demand with `go build` (needs Go >= 1.27)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

GATEWAY=""
CLIENT=""
OUT=""
STATS_OUT=""
ALLOW_PARTIAL=false

usage() {
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gateway)         GATEWAY="$2"; shift 2 ;;
        --client)          CLIENT="$2"; shift 2 ;;
        --out)             OUT="$2"; shift 2 ;;
        --stats-out)       STATS_OUT="$2"; shift 2 ;;
        --allow-partial)   ALLOW_PARTIAL=true; shift ;;
        -h|--help)         usage 0 ;;
        *) echo "Unknown option: $1" >&2; usage 1 ;;
    esac
done

[[ -n "$GATEWAY" && -n "$CLIENT" && -n "$OUT" ]] || {
    echo "Error: --gateway, --client and --out are all required" >&2; usage 1; }
[[ -f "$GATEWAY" ]] || { echo "Error: gateway trace not found: $GATEWAY" >&2; exit 1; }
[[ -e "$CLIENT" ]]  || { echo "Error: client log not found: $CLIENT" >&2; exit 1; }

# --- resolve the binary -----------------------------------------------------

resolve_binary() {
    if [[ -n "${AGENTTRACE_MERGE_BIN:-}" ]]; then
        [[ -x "$AGENTTRACE_MERGE_BIN" ]] || {
            echo "Error: AGENTTRACE_MERGE_BIN is set but not executable: $AGENTTRACE_MERGE_BIN" >&2
            exit 1; }
        echo "$AGENTTRACE_MERGE_BIN"; return
    fi
    local cache_root="${XDG_CACHE_HOME:-${HOME}/.cache}/infradev/agenttrace-merge"
    local cached="${cache_root}/agenttrace-merge"
    if [[ -x "$cached" ]]; then echo "$cached"; return; fi
    local prebuilt="${PROJECT_ROOT}/tools/agenttrace-merge"
    if [[ -x "$prebuilt" ]]; then echo "$prebuilt"; return; fi
    if [[ -n "${SUB2API_DIR:-}" && -d "${SUB2API_DIR}/backend" ]]; then
        mkdir -p "$cache_root"
        echo "Building agenttrace-merge from ${SUB2API_DIR} ..." >&2
        ( cd "${SUB2API_DIR}/backend" && go build -o "$cached" ./cmd/agenttrace-merge ) >&2
        echo "$cached"; return
    fi
    cat >&2 <<'EOF'
Error: cannot find agenttrace-merge.

Give it one of these:
  AGENTTRACE_MERGE_BIN=/path/to/agenttrace-merge
  SUB2API_DIR=/path/to/sub2api        (built on demand; needs Go >= 1.27)
  $XDG_CACHE_HOME/infradev/agenttrace-merge/agenttrace-merge
  tools/agenttrace-merge              (legacy prebuilt next to the pipeline)

To cross-build one for the evaluation host from a sub2api checkout:
  cd <sub2api>/backend
  GOOS=linux GOARCH=amd64 go build -o ~/.cache/infradev/agenttrace-merge/agenttrace-merge \
      ./cmd/agenttrace-merge
EOF
    exit 1
}

BIN="$(resolve_binary)"

# --- guard the client directory ---------------------------------------------
#
# The merge matches by tool callID across every file it is given, so a gateway
# JSONL or an earlier merged output sitting in the same directory wins the match
# with its own (timing-free) copy of the call and the real client log never gets
# a look in. Refusing is better than warning: the resulting file is valid JSON
# and looks finished.
if [[ -d "$CLIENT" ]]; then
    bad=()
    while IFS= read -r f; do
        # A gateway trace is recognisable by the block only it writes.
        if head -c 200000 "$f" | grep -q '"_gateway"'; then bad+=("$(basename "$f")"); fi
    done < <(find "$CLIENT" -maxdepth 1 -name '*.jsonl' -type f)
    if (( ${#bad[@]} )); then
        echo "Error: --client directory holds gateway/merged traces, not just client logs:" >&2
        printf '         %s\n' "${bad[@]}" >&2
        echo "       Those shadow the real client log by callID and the merge silently" >&2
        echo "       completes 0% of the tool calls. Point --client at a directory that" >&2
        echo "       contains only the harness's own session logs." >&2
        exit 1
    fi
fi

# --- merge ------------------------------------------------------------------

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
[[ -n "$STATS_OUT" ]] && rm -f "$STATS_OUT"
merge_log="$(mktemp)"
trap 'rm -f "$merge_log"' EXIT

set +e
"$BIN" -gateway "$GATEWAY" -client "$CLIENT" -o "$OUT" 2>&1 | tee "$merge_log"
rc=${PIPESTATUS[0]}
set -e
if (( rc != 0 )); then
    echo "Error: agenttrace-merge exited $rc" >&2
    exit "$rc"
fi

# --- gate on bidirectional completeness -------------------------------------
#
# The merger's historical "completion rate" is one-way:
#
#     enriched gateway tool calls / gateway tool calls
#
# That catches a gateway call with no client detail, but not the opposite. A
# stale client state directory can contain seven old calls while this gateway
# trace contains only the three calls from the current rerun; all three gateway
# calls match, so the old check says 100% even though the inputs are mixed.
#
# Parse all counts from the merger's summary and require an exact bijection by
# default. A genuine no-tool run is valid: the merger intentionally omits its
# percentage line when the gateway tool count is zero, so the counts, not the
# percentage line, are the source of truth.
base_stats="$(python3 "${SCRIPT_DIR}/usage.py" merge-stats "$merge_log" 2>/dev/null || true)"
if [[ -z "$base_stats" ]]; then
    echo "Error: could not parse gateway/client counts from agenttrace-merge output." >&2
    echo "       Its output format may have changed; refusing to vouch for $OUT." >&2
    rm -f "$OUT"
    exit 1
fi
read -r gateway_events gateway_tools client_tools matched enriched unmatched unmatched_client gateway_rate client_rate complete < <(
    python3 - "$base_stats" <<'PY'
import json, sys
s = json.loads(sys.argv[1])
print(
    s["gateway_events"], s["gateway_tool_calls"], s["client_tool_details"],
    s["matched_tool_calls"], s["enriched_tool_calls"],
    s["unmatched_gateway_tool_calls"], s["unmatched_client_tool_calls"],
    s["gateway_completion_percent"], s["client_completion_percent"],
    str(s["bidirectional_complete"]).lower(),
)
PY
)
accepted="$complete"
$ALLOW_PARTIAL && accepted=true

stats_json="$(python3 - "$base_stats" "$ALLOW_PARTIAL" "$accepted" <<'PY'
import json
import sys

stats = json.loads(sys.argv[1])
stats["allow_partial"] = sys.argv[2] == "true"
stats["accepted"] = sys.argv[3] == "true"
print(json.dumps(stats, separators=(",", ":")))
PY
)"
echo "trace-stats: $stats_json"
echo "completion: ${gateway_rate}% (gateway), client: ${client_rate}%"
if [[ -n "$STATS_OUT" ]]; then
    mkdir -p "$(dirname "$STATS_OUT")"
    printf '%s\n' "$stats_json" > "$STATS_OUT"
fi

if ! $complete; then
    if $ALLOW_PARTIAL; then
        echo "WARNING: gateway/client tool calls are not a complete bijection; continuing on --allow-partial." >&2
        echo "         gateway=${gateway_tools}, client=${client_tools}, matched=${matched}," >&2
        echo "         enriched=${enriched}," >&2
        echo "         unmatched_gateway=${unmatched}, unmatched_client=${unmatched_client}." >&2
    else
        cat >&2 <<EOF
Error: gateway/client tool calls are not a complete bidirectional match.

  gateway tool calls:            ${gateway_tools}
  client tool details:           ${client_tools}
  matched calls:                 ${matched}
  enriched calls:                ${enriched}
  unmatched gateway calls:       ${unmatched}
  unmatched client details:      ${unmatched_client}
  gateway completion:            ${gateway_rate}%
  client completion:             ${client_rate}%

Both sides must match completely. This catches not only missing client details,
but stale client sessions that a one-way 100% gateway completion rate misses.
Pass --allow-partial only when retaining an explicitly incomplete trace is
intentional.
EOF
        rm -f "$OUT"
        exit 1
    fi
fi

echo "merged -> $OUT"
