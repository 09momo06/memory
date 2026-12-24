#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
export DMEM_PROJECT=/home/lj/wtr/dmem
export RUN=/home/lj/wtr/dmem/runs/dmem_followup/20261206_232518
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache" TMPDIR="$RUN/tmp" HF_HOME="$DMEM_PROJECT/.cache/huggingface" TORCH_HOME="$DMEM_PROJECT/.cache/torch" XDG_CACHE_HOME="$DMEM_PROJECT/.cache"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
DMEM_PY="$DMEM_PROJECT/.conda/envs/dmem/bin/python"
has_pass() {
 "$DMEM_PY" - "$RUN" "$1" <<'PY'
import json,sys
from pathlib import Path
sys.exit(0 if any(json.loads(p.read_text())['status']=='PASS' for p in (Path(sys.argv[1])/sys.argv[2]).glob('*/status.json')) else 1)
PY
}
stage() {
 local name="$1" device="$2" variant="${3:-}" label="$1"
 if [[ -n "$variant" ]]; then label="${name}_${variant}"; fi
 if has_pass "$label"; then return; fi
 if [[ -n "$variant" ]]; then
  "$DMEM_PY" -m improvements.dmem_followup_20261206.run --stage "$name" --project-root "$DMEM_PROJECT" --run-dir "$RUN" --device "$device" --variant "$variant"
 else
  "$DMEM_PY" -m improvements.dmem_followup_20261206.run --stage "$name" --project-root "$DMEM_PROJECT" --run-dir "$RUN" --device "$device"
 fi
}
while ! has_pass section5_formal; do sleep 10; done
stage extra_vector_evaluate cuda:0
stage section6_slot_roundtrip cuda:0
DMEM_SLOT_PASS=$("$DMEM_PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
p=sorted((Path(sys.argv[1])/'section6_slot_roundtrip').glob('*/decision.json'))[-1]
print(int(json.loads(p.read_text())['compress_slot_training_allowed']))
PY
)
if [[ "$DMEM_SLOT_PASS" == 1 ]]; then
 stage section6_slot_encode cuda:0
 stage section6_slot_train cuda:0 SLOTS28
 stage section6_slot_evaluate cuda:0
fi
stage section6_layout_prepare cuda:0
DMEM_LAYOUT_TRIGGER=$("$DMEM_PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
p=sorted((Path(sys.argv[1])/'section6_layout_prepare').glob('*/trigger.json'))[-1]
print(int(json.loads(p.read_text())['trigger']))
PY
)
if [[ "$DMEM_LAYOUT_TRIGGER" == 1 ]]; then
 stage section6_layout_train cuda:0 BALANCED
 stage section6_layout_train cuda:0 SENSITIVE
 stage section6_layout_train cuda:0 RANDOM
 stage section6_layout_evaluate cuda:0
fi
stage section6_report cpu
