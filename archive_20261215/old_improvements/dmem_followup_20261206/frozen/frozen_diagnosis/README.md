# A2 failure-cause diagnostic, 2026-12-01

This namespace is inference-only. It never constructs an optimizer or performs backward. The existing ordinary-CE250 and500 checkpoints are loaded read-only, and A2 receives only its trained128/128/256/512 mask. The old implementation is copied under frozen_previous; original files remain untouched.

The four diagnostic groups each contain64 novel sentences in one64-sentence root, four leaves of16. They have disjoint complete texts and normalized fact tuples, same family schedule and numeric/date/ID bags. The same11 new identifiers are reused across groups with different entities; the44 identifier occurrences are not independent IDs. Seen entity/template labels refer only to historical controlled training. These diagnostic data are not a final blind test.

All newly generated outputs use the same SONAR settings: float32, beam5, batch16, max_seq_len128. The actual run used CPU because all GPUs were occupied. PCA dimension comparisons use128/256/512/1024 uniform retained whitened coordinates with actualFP16 storage; different bytes are explicitly reported. RawSONAR is an additionalFP32 reference. Exact train-root0 memory results reuse prior outputs and are reported separately.

The30 oldvalid rows are selected by fixed category quotas and SHA256 ordering before new inference. Closed-grammar semantic evidence, strict legacy scoring, field-level facts and unknown cases are all retained. No output is represented as human-reviewed. Unsupported phrasing remains pending. The initial metric code is preserved as semantic_v1_initial.py; v2 was calibrated on historicalvalid only, then hashed before any inspection of the new output texts. New tables explicitly separate normalized numeric values, units and case-sensitive identifiers; they must not be compared directly with old raw-string numericalF1.

Run meaningful CPU checks:

    PYTHONPYCACHEPREFIX=/tmp/a2_failure_pycache .conda/envs/dmem/bin/python -m unittest improvements.a2_failure_diagnosis_20261201.tests.test_diagnostics

To reproduce this diagnostic, set RUN to a new absolute directory under runs/a2_failure_diagnosis and run reproduce.sh with bash. It uses local models and historical artifacts and defaults to CPU, which does not need GPU availability. The script rejects an existing run and never trains. Stage manifests record actual commands. Repeating summarize does not repeat inference.

The next_round folder is a proposal only:4096 controlled positions consisting of the exact original512 plus3584 new instances. Same six training templates, fixed source schedule/natural roots, same init/loss/network/500-update budget. Controlled root changes are explicitly recorded. No candidate embeddings or token cache have been created, and no training has started. A future training run needs an explicit external-data adapter and matching hashes; the old loader must not silently use512 records.

Review artifacts are bundled without neural weights, bytecode, cache files or temporary files. Original checkpoints stay local. No test contents are read. The8-vs-all CE experiment remains deferred.
