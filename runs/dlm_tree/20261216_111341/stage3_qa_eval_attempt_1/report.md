# 实验停止记录

stage3_qa_eval  FAIL

后续阶段未运行。

~~~~text
reader failed
Traceback (most recent call last):
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 196, in _run_module_as_main
    return _run_code(code, main_globals, None,
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 206, in <module>
    main()
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 171, in main
    return worker(run,args.worker)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 49, in worker
    evaluate(run,groups,read(run/'models.json')['reader'],nf4,
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/qa_reader.py", line 110, in evaluate
    torch.cuda.reset_peak_memory_stats(0)
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/site-packages/torch/cuda/memory.py", line 370, in reset_peak_memory_stats
    return torch._C._cuda_resetPeakMemoryStats(device)
RuntimeError: Invalid device argument 

test_chitchat_consistency_gradient (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_diffusion_salience_weights (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_filter (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_gradient (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_joint_loss (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_salience_gate (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_shapes_and_depth (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_storage (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok
test_stream (improvements.dlm_tree_v1.tests.test_smoke.Smoke) ... ok

----------------------------------------------------------------------
Ran 9 tests in 1.629s

OK

{'task': 'reader', 'at': 1797404276.0422435, 'snapshot': '0, 8063\n1, 81064\n2, 57275\n', 'index': 1, 'free_mib': 81064, 'mode': 'bf16', 'gradient_checkpointing': True}
~~~~
