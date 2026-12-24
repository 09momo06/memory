# 实验停止记录

stage0_preflight  FAIL

后续阶段未运行。

~~~~text
probe failed

Loading checkpoint shards:   0%|          | 0/6 [00:00<?, ?it/s]
Loading checkpoint shards:  17%|█▋        | 1/6 [00:00<00:03,  1.54it/s]
Loading checkpoint shards:  33%|███▎      | 2/6 [00:01<00:02,  1.34it/s]
Loading checkpoint shards:  50%|█████     | 3/6 [00:02<00:02,  1.19it/s]
Loading checkpoint shards:  67%|██████▋   | 4/6 [00:03<00:01,  1.31it/s]
Loading checkpoint shards:  83%|████████▎ | 5/6 [00:03<00:00,  1.24it/s]
Loading checkpoint shards: 100%|██████████| 6/6 [00:04<00:00,  1.41it/s]
Loading checkpoint shards: 100%|██████████| 6/6 [00:04<00:00,  1.35it/s]
Traceback (most recent call last):
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 196, in _run_module_as_main
    return _run_code(code, main_globals, None,
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 246, in <module>
    main()
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 176, in main
    return worker(run,args.worker)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 66, in worker
    probe(run,dlm)
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/site-packages/torch/utils/_contextlib.py", line 116, in decorate_context
    return func(*args, **kwargs)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/dlm_backbone.py", line 281, in probe
    if not (math.isfinite(delta) and delta>0 and dlm.norm>0 and tokens[-1].strip()
NameError: name 'math' is not defined

test_chitchat_consistency_gradient (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_curriculum_and_clean_confidence (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_diffusion_salience_weights (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_filter (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_gates_and_orthogonality (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_gradient (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_joint_loss (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_lora_and_targets (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_salience_gate (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_shapes_and_depth (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_storage (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_stream (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok

----------------------------------------------------------------------
Ran 12 tests in 1.675s

OK

{'task': 'probe', 'at': 1797411420.842777, 'snapshot': '0, 26881\n1, 26881\n2, 57349\n', 'index': 2, 'free_mib': 57349, 'mode': 'bf16', 'gradient_checkpointing': True}
~~~~
