# A2 matched generalization comparison, 2026-11-30

This independent namespace preserves all prior experiments. The three methods run exactly 500 optimizer updates using the pre-generated next_round base schedule and a shared initial state. Only the loss differs: V / V+0.05 ordinary CE / V+0.05 critical-weighted CE.

CE uses every one of the 256 sentence entries per update. Decoder microbatch 8 is a memory constraint. Each microbatch sum is divided by the total effective token mass of the complete update, followed by accumulated exact input-vector gradients and one optimizer update. Sequence targets include EOS, mask language controls and padding, and never truncate (observed maximum 102 positions). The frozen decoder transmits gradients but does not update.

The historical initialization and schedule are reproduced and asserted in prepare. Both text configurations use the same ordered texts. V has the same planned order and an empty actual CE sequence. Coverage uses both distinct dataset positions and distinct literal strings; repeated draws are retained.

Run CPU tests with the project Python:

    PYTHONPYCACHEPREFIX=/tmp/a2gen_pycache .conda/envs/dmem/bin/python -m unittest improvements.a2_generalization_20261130.tests.test_matched

For a new complete reproduction, set RUN to a new directory, confirm an actually available GPU, set CONFIRMED_IDLE_GPU to its physical index, and execute reproduce.sh. Do not use GPU holder/reservation scripts. The script refuses to overwrite an existing RUN. Reproduction uses locally installed SONAR assets and the historical training artifacts; weights and datasets are deliberately not included in the review archive.

Stages:

- prepare (CPU): freezes configs, common plan/init, tokenizer weights, train/valid cohorts and held-out checks.
- preflight (GPU): actual unequal microbatch gradient acceptance, decoder freeze checks, full SONAR and PCA-zero baselines.
- fit (GPU): methods run sequentially; fixed checkpoints 0/100/250/500, complete update/coverage logs. Checkpoints include optimizer and RNG states.
- finalize (CPU): asserts matching schedules and source integrity, joins every prediction, produces metrics tables, plots and report. It performs no model calls and never loads test.

Every attempt gets a new timestamp+suffix folder and status. A failed stage is not accepted as success. A completed fit cannot silently be rerun. Finalization can be repeated without retraining. Source manifests capture the code actually used at each stage.

The archived report is a single-seed, 500-update screening result, not a convergence certificate. Natural generated-text evaluation is a fixed 256-sentence valid monitor; all 8640 eligible valid sentences have vector evaluation only. Natural names and negation are heuristic; relation correctness uses a frozen conservative controlled parser. New controlled fact tuples are not new relation types or multi-hop composition. No test is read. No claim is made that old sparse CE coverage caused the previous failure; that requires an independent 8-vs-256 sentence experiment.
