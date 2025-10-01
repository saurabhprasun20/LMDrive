#!/usr/bin/env bash
set -euo pipefail

# Resolve repo root from this script
REPO_ROOT="$(cd "$(dirname "$0")"/../.. && pwd)"

# Defaults that respect env overrides (do NOT clobber your TEAM_CONFIG)
ROUTES="${ROUTES:-$REPO_ROOT/langauto/benchmark_long.xml}"
SCENARIOS="${SCENARIOS:-$REPO_ROOT/leaderboard/data/official/all_towns_traffic_scenarios_public.json}"
TEAM_AGENT="${TEAM_AGENT:-$REPO_ROOT/leaderboard/team_code/lmdriver_agent.py}"
TEAM_CONFIG="${TEAM_CONFIG:-$REPO_ROOT/leaderboard/team_code/lmdriver_config.py}"
CHECKPOINT_ENDPOINT="${CHECKPOINT_ENDPOINT:-$REPO_ROOT/results/lmdrive_result.json}"
REPETITIONS="${REPETITIONS:-1}"
TRACK="${TRACK:-SENSORS}"
DEBUG_CHALLENGE="${DEBUG_CHALLENGE:-0}"

mkdir -p "$REPO_ROOT/logs" "$REPO_ROOT/results"

echo "[LMDrive] ROUTES   = $ROUTES"
echo "[LMDrive] SCENARIOS= $SCENARIOS"
echo "[LMDrive] AGENT    = $TEAM_AGENT"
echo "[LMDrive] CONFIG   = $TEAM_CONFIG"

# If a single ROUTE_ID is requested, create a temporary XML with only that route
if [[ -n "${ROUTE_ID:-}" ]]; then
  tmpxml="$REPO_ROOT/langauto/route_${ROUTE_ID}_$(tr -dc A-Za-z0-9 </dev/urandom | head -c 4).xml"
  python3 - <<PY
import xml.etree.ElementTree as ET, sys
src = "$ROUTES"
rid = str("$ROUTE_ID")
dst = "$tmpxml"

tree = ET.parse(src)
root = tree.getroot()

# New routes root, preserve attributes that exist on the original (e.g., town is per-route in benchmark_long.xml)
newroot = ET.Element(root.tag, root.attrib)
found = False
for r in root.findall(".//route"):
    if r.get("id") == rid:
        newroot.append(r)
        found = True
        break

if not found:
    sys.stderr.write(f"Route id {rid} not found in {src}\n")
    sys.exit(2)

ET.ElementTree(newroot).write(dst, encoding="utf-8", xml_declaration=True)
print(dst)
PY
  ROUTES="$tmpxml"
  echo "[LMDrive] Wrote single-route XML: $ROUTES"
  RESUME="False"
  CHECKPOINT="$REPO_ROOT/results/lmdrive_result_route${ROUTE_ID}.json"
else
  RESUME="${RESUME:-True}"
  CHECKPOINT="${CHECKPOINT_ENDPOINT:-$REPO_ROOT/results/lmdrive_result.json}"
fi

# Decide on ports: use existing env or spawn a random one (original behavior)
PORT="${PORT:-}"
TM_PORT="${TM_PORT:-}"

if [[ -z "$PORT" ]]; then
  PORT=$(( RANDOM % 1000 + 16000 ))
  TM_PORT=$(( PORT + 500 ))
  echo "[LMDrive] Using random PORT=$PORT TM_PORT=$TM_PORT"
else
  TM_PORT="${TM_PORT:-$(( PORT + 500 ))}"
  echo "[LMDrive] Using requested PORT=$PORT TM_PORT=$TM_PORT"
fi

SVLOG="$REPO_ROOT/logs/carla_$(date +%F_%H%M%S).log"

# Start CARLA
"$CARLA_ROOT/CarlaUE4.sh" -carla-rpc-port=${PORT} -quality-level=Low -opengl -nosound -prefernvidia > "$SVLOG" 2>&1 &
CARLA_PID=$!
echo "[LMDrive] Server log: $SVLOG"
trap 'kill -TERM $CARLA_PID 2>/dev/null || true' EXIT

# Wait up to ~45s for the server socket
for i in {1..45}; do
  if ss -ltn | grep -q ":${PORT} "; then
    echo "[LMDrive] CARLA is listening on ${PORT}"
    break
  fi
  sleep 1
done

if ! ss -ltn | grep -q ":${PORT} "; then
  echo "[LMDrive] ERROR: CARLA did not start on port ${PORT}. Tail of log:"
  tail -n 200 "$SVLOG"
  exit 1
fi

# Wait for server to be ready
python3 - <<PY
import time, sys
import carla
port=int("$PORT")
client=carla.Client("127.0.0.1", port)
client.set_timeout(1.0)
for i in range(120):
    try:
        client.get_server_version()
        print("READY")
        sys.exit(0)
    except Exception:
        time.sleep(0.5)
print("TIMEOUT")
sys.exit(1)
PY

# Run evaluator (absolute paths so cwd doesn’t matter) — conditional --resume and tee logs
EVAL_LOG="$REPO_ROOT/logs/eval_$(date +%F_%H%M%S).log"
CMD=( python3 -u "$REPO_ROOT/leaderboard/leaderboard/leaderboard_evaluator.py"
  --scenarios="$SCENARIOS"
  --routes="$ROUTES"
  --repetitions="$REPETITIONS"
  --track="$TRACK"
  --checkpoint="$CHECKPOINT"
  --agent="$TEAM_AGENT"
  --agent-config="$TEAM_CONFIG"
  --debug="$DEBUG_CHALLENGE"
  --port="$PORT"
  --trafficManagerPort="$TM_PORT"
)
# PASS A VALUE
CMD+=( --resume="${RESUME:-True}" )


set -x
"${CMD[@]}" 2>&1 | tee "$EVAL_LOG"
set +x

echo "[LMDrive] Logs:"
echo "  CARLA: $SVLOG"
echo "  Eval : $EVAL_LOG"

# Clean up server
kill "$CARLA_PID" >/dev/null 2>&1 || true
