#!/usr/bin/env bash
set -u
ROOT="/home/sylva/rl5g-project/ns3-opt"
PY="/home/sylva/rl5g-project/.venv/bin/python"
cd "$ROOT" || exit 2
mkdir -p logs results/analysis
run_one() {
  local scenario="$1" name="$2" weights="$3" port="$4"
  local tag="val_${scenario}_${name}" log="logs/val_${scenario}_${name}.log"
  rm -f "logs/$tag"
  /usr/bin/time -f 'REAL_SECONDS=%e' -o "${log}.time" "$PY" python/const_action_client.py \
    --port "$port" --seed 3002 --scenario "$scenario" --tag "$tag" --weights "$weights" >"$log" 2>&1
  local rc=$?
  # ns3gym exits 0 when its port is busy: also require the FlowMonitor report.
  if [ "$rc" -eq 0 ] && [ ! -s "logs/$tag" ]; then rc=3; fi
  echo "$rc" >"${log}.exit"
  echo "${log}: EXIT=$rc $(cat "${log}.time")"
  return "$rc"
}
run_one 0 ai_ones 1,1,1,1,1 7420 || exit $?
run_one 0 ai_weighted 0.33,0.33,0.33,0.33,1.0 7421 || exit $?
run_one 1 ai_ones 1,1,1,1,1 7422 || exit $?
run_one 1 ai_weighted 0.33,0.33,0.33,0.33,1.0 7423 || exit $?

"$PY" python/parse_flowmon.py --duration 9.6 \
  logs/baseline_qos_seed3002 logs/baseline_qos_seed3002_medium \
  logs/val_0_ai_ones logs/val_0_ai_weighted logs/val_1_ai_ones logs/val_1_ai_weighted \
  > results/analysis/validation-table.md.tmp || exit $?
mv results/analysis/validation-table.md.tmp results/analysis/validation-table.md

"$PY" - <<'PY'
from pathlib import Path
import re
from python.parse_flowmon import parse
base = {0: Path('logs/baseline_qos_seed3002'), 1: Path('logs/baseline_qos_seed3002_medium')}
out = ['\n## Comparaison des flux AI constant / baseline QoS (octets reçus)\n', '| scénario | flux | QoS Rx bytes | AI constant Rx bytes | résultat |', '|---:|---:|---:|---:|---|']
for sc in (0, 1):
    bf, _, _ = parse(base[sc])
    af, _, _ = parse(Path(f'logs/val_{sc}_ai_ones'))
    b = {f['id']: int(f.get('rx_bytes', 0)) for f in bf}
    a = {f['id']: int(f.get('rx_bytes', 0)) for f in af}
    for fid in sorted(set(a) | set(b)):
        out.append(f"| {sc} | {fid} | {b.get(fid,0)} | {a.get(fid,0)} | {'identique' if a.get(fid)==b.get(fid) else f'écart {a.get(fid,0)-b.get(fid)}'} |")
Path('results/analysis/validation-table.md').write_text(Path('results/analysis/validation-table.md').read_text() + '\n' + '\n'.join(out) + '\n')
PY
