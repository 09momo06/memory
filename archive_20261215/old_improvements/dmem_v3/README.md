# DMEM v3 isolated experiments

The original project, datasets, weights and saved results remain unchanged. New implementation lives in this directory and outputs under `PROJECT/runs/dmem_v3/<id>`.

Use the existing `.conda/envs/dmem/bin/python`, explicitly confirm a free GPU, and set `CUDA_VISIBLE_DEVICES` to that physical GPU. All new code then uses `cuda:0`. No GPU reservations or keep-alive processes are used.

```bash
cd /home/lj/wtr/dmem
export DMEM_PROJECT=/home/lj/wtr/dmem
export DATA_ROOT="$DMEM_PROJECT/data"
export PYTHON_BIN="$DMEM_PROJECT/.conda/envs/dmem/bin/python"
export RUN="$DMEM_PROJECT/runs/dmem_v3/<new_unique_id>"
mkdir -p "$RUN/logs" "$RUN/cache" "$RUN/tmp"
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache"
export TMPDIR="$RUN/tmp"
export XDG_CACHE_HOME="$DMEM_PROJECT/.cache"
export HF_HOME="$DMEM_PROJECT/.cache/huggingface"
export TORCH_HOME="$DMEM_PROJECT/.cache/torch"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=<confirmed_free_gpu>
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m unittest discover -s improvements/dmem_v3/tests -p 'test_*.py'
```

Run each stage to completion and inspect its status before starting dependent work:

```bash
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage audit --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage metrics --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage baselines --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage vector-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0 --config "$DMEM_PROJECT/improvements/dmem_v3/configs/vector_pilot.json"
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage sonar-bridge --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage text-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0 --config "$DMEM_PROJECT/improvements/dmem_v3/configs/text_pilot.json"
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage codec-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0 --config "$DMEM_PROJECT/improvements/dmem_v3/configs/codec_pilot.json"
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage test-matrix --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage diagnostics --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.dmem_v3.run --stage deployment-cost --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cuda:0
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.dmem_v3.run --stage provenance --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cpu
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.dmem_v3.run --stage finalize --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --run-dir "$RUN" --device cpu
```

Each invocation creates a new attempt and returns nonzero on failure. Final testing requires a separate explicit stage and is never launched by CPU finalize. A second test matrix is rejected once the frozen decision exists; inspect a failed attempt and complete its exact outstanding items instead of changing test selection.

Training is sequential: A1-V, A2-V, A2-T, A3-T, then conditionally B1-T and B2-T. Every configuration uses at most 2000 updates or 1800 seconds of synchronized training computation. The first 200 updates are an engineering smoke and are included in the pilot count, not added to it. Validation decoding time is recorded separately. Text microbatch is eight sentences sampled from the training groups; controlled training groups occur with probability 0.25, identically configured across all new methods. There is no unbounded search or formal multiseed training. V and T initialize fresh with the same seed; tensor hashes verify paired A2 initialization. Their stochastic minibatch sequences differ because T additionally samples text positions; this is recorded as a limitation.

V = correctly normalized missing-coordinate smooth L1 plus raw SONAR MSE and cosine. T adds span-weighted CE with weight 0.05. BOS/language controls are ignored, EOS is supervised, padding ignored. Natural spans are explicitly heuristic rules, not NER truth. All subwords overlapping a critical span receive weight five. NFKC/whitespace alignment differences and text truncations at 128 tokens are counted. The decoder is frozen and in eval mode; its input remains differentiable. A3 is four-step constrained iterative recovery with complete backpropagation and re-projection to true observations each step. Generated coordinates remain editable. It is not labeled the original Cold formula. A1 is sentence-independent; A2 reads the complete root. B1 learns a shared nested per-sentence transform, with auxiliary 128/256/512 prefixes. B2 compresses 64 inputs to 32x512 FP16 latent values using cross attention.

Raw roots include exactly 16384 FP16 values = 32768 bytes per 64 sentences. Fixed layout/codec is global shared configuration, with no per-group content metadata. Model parameters and container bytes are reported separately. Every evaluated output passes through actual raw byte serialization and reload. B1/B2 restoration consumes only the reloaded latent. The inverse PCA operation is pure Torch with separate standardization and PCA means.

Validation uses four fixed valid groups (256 natural sentences) plus 128 generated samples. Controlled train/valid/test use disjoint surface templates and entity pools with seeds 731/732/733. Historical natural test is exposed; no new natural blind holdout is claimed. Natural relationship gold awaits human blind annotation. Controlled relation correctness uses a deliberately conservative structural parser; unfamiliar paraphrases may be marked wrong. Gold facts and exact outputs are retained for review. Final protocol rescoring and selection are frozen before final test outputs are read. No test results modify aliases, templates, or thresholds.

Checkpoints contain constructor config, optimizer, step, input/transform identities, random states and time. `resume_checkpoints` maps method IDs to full new checkpoints; incompatible config or identities reject resume. Historical checkpoints are used only for historical inference, never silently partially loaded. `last.pt` is the continuation checkpoint; validation candidates preserve the actual chosen state.

See each run's `RUNLOG_DMEM_V3.md`, `report.md`, `tables/`, code/input manifests and exact commands for measured results, costs, incomplete items and limitations.

## First-run correction and reproducibility

The first run used the legacy `explicit_gold_only` policy for synthetic annotated examples: name/value/date spans received weight five, but unit/negation tokens outside those spans retained ordinary CE weight one. Natural rule spans were unaffected. This coverage error was found after the six pilots were budgeted and is preserved as a limitation rather than hidden or relabeled as a successful full acceptance. The corrected default is `span_policy: full_critical_spans`, which combines synthetic gold spans with numeric/unit/negation/modification spans. A dedicated cached-tokenizer test verifies this branch. Old configs without span_policy retain explicit_gold_only semantics for exact replay; checkpoints and actual configs remain archived in the original run. No extra training is launched to bypass the first-round update budget. The run report is PARTIAL until corrected text-supervised methods are retrained and evaluated under a follow-up budget.
