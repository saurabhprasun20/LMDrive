# ---- LMDrive / CARLA 0.9.10.1 ----
# Source this:  source env.lmdrive.sh

export CARLA_ROOT="$HOME/software/carla_0.9.10.1"

# Repo root from this file’s location
LMDRIVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LMDRIVE_ROOT
export LEADERBOARD_ROOT="$LMDRIVE_ROOT/leaderboard"
export SCENARIO_RUNNER_ROOT="$LMDRIVE_ROOT/scenario_runner"

# Prefer your built Py3.10 egg, fall back to CARLA_ROOT’s dist if present
egg=""
for d in "$HOME/build/carla/PythonAPI/carla/dist" "$CARLA_ROOT/PythonAPI/carla/dist"; do
  e=$(ls "$d"/carla-*-py3.10-linux-x86_64.egg 2>/dev/null | head -n1 || true)
  [[ -n "$e" ]] && { egg="$e"; break; }
done

# Build PYTHONPATH with de-dup
_adds=(
  "$SCENARIO_RUNNER_ROOT"
  "$LEADERBOARD_ROOT"
  "$LMDRIVE_ROOT"
  "$LMDRIVE_ROOT/LAVIS"
  "$LMDRIVE_ROOT/vision_encoder"
  "$CARLA_ROOT/PythonAPI"          # <-- added
  "$CARLA_ROOT/PythonAPI/agents"   # <-- added
  "$CARLA_ROOT/PythonAPI/carla"
  ${egg:+$egg}
)

# start clean of any previous CARLA / repo paths
_clean=""
IFS=':' read -r -a parts <<< "${PYTHONPATH:-}"
for p in "${parts[@]}"; do
  if [[ -n "$p" && \
        "$p" != "$SCENARIO_RUNNER_ROOT" && \
        "$p" != "$LEADERBOARD_ROOT" && \
        "$p" != "$LMDRIVE_ROOT" && \
        "$p" != "$LMDRIVE_ROOT/LAVIS" && \
        "$p" != "$LMDRIVE_ROOT/vision_encoder" && \
        "$p" != "$CARLA_ROOT/PythonAPI" && \
        "$p" != "$CARLA_ROOT/PythonAPI/agents" && \
        "$p" != "$CARLA_ROOT/PythonAPI/carla" && \
        ! "$p" =~ [Cc][Aa][Rr][Ll][Aa].*\.egg$ ]]; then
    _clean="${_clean:+$_clean:}$p"
  fi
done
for a in "${_adds[@]}"; do
  [[ -n "$a" ]] && _clean="${_clean:+$_clean:}$a"
done
export PYTHONPATH="$_clean"

echo "[LMDrive] CARLA_ROOT=$CARLA_ROOT"
echo "[LMDrive] LB=$LEADERBOARD_ROOT  SR=$SCENARIO_RUNNER_ROOT"
echo "[LMDrive] EGG=${egg:-<none>}"
echo "[LMDrive] PYTHONPATH entries:"; echo "$PYTHONPATH" | tr ':' '\n' | nl -ba
