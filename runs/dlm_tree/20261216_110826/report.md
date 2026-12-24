# 实验停止记录

stage2_train_msc  FAIL

后续阶段未运行。

~~~~text
train failed
oint shards:  33%|███▎      | 2/6 [00:01<00:03,  1.30it/s]
Loading checkpoint shards:  50%|█████     | 3/6 [00:02<00:02,  1.01it/s]
Loading checkpoint shards:  67%|██████▋   | 4/6 [00:03<00:02,  1.05s/it]
Loading checkpoint shards:  83%|████████▎ | 5/6 [00:05<00:01,  1.07s/it]
Loading checkpoint shards: 100%|██████████| 6/6 [00:05<00:00,  1.14it/s]
Loading checkpoint shards: 100%|██████████| 6/6 [00:05<00:00,  1.07it/s]
{'phase': 'A', 'step': 1, 'loss': 8.30595588684082, 'grad_norm': 98.00691223144531, 'gate': 0.4267926514148712, 'chat': 0.031519681215286255, 'gate_scale': 1.500001311302185, 'gate_bias': -0.3000013530254364, 'elapsed_s': 18.082584774121642}
{'phase': 'A', 'step': 25, 'loss': 7.892035484313965, 'grad_norm': 12.436269760131836, 'gate': 0.4316790699958801, 'chat': 0.007580429315567017, 'gate_scale': 1.4998911619186401, 'gate_bias': -0.29995590448379517, 'elapsed_s': 42.64029598003253}
Traceback (most recent call last):
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 196, in _run_module_as_main
    return _run_code(code, main_globals, None,
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 206, in <module>
    main()
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 171, in main
    return worker(run,args.worker)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/run.py", line 69, in worker
    train(run,dlm,nf4)
  File "/mnt/disk2/lj/dmem/improvements/dlm_tree_v1/train.py", line 231, in train
    loss.backward()
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/site-packages/torch/_tensor.py", line 626, in backward
    torch.autograd.backward(
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/site-packages/torch/autograd/__init__.py", line 347, in backward
    _engine_run_backward(
  File "/mnt/disk2/lj/dmem/.conda/envs/dmem_dlm/lib/python3.10/site-packages/torch/autograd/graph.py", line 823, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
KeyboardInterrupt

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
Ran 9 tests in 1.814s

OK

{'task': 'train', 'at': 1797390718.218994, 'snapshot': '0, 64167\n1, 63947\n2, 28241\n', 'index': 0, 'free_mib': 64167, 'mode': 'bf16', 'gradient_checkpointing': True}
~~~~
