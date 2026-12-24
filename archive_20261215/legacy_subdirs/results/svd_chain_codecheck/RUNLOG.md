# 新增SVD不平衡树训练代码验收

用户要求：原代码不修改；新增SVD、仅不平衡树、整树验证选模、传递真实祖先预测误差、最终叶子监督。

新增svd_chain包，复用原SVD和RestorerP。可微Cold采样保持原8步更新；父子间不断梯度。默认验证使用MSC valid完整句池和全部可用四块组，未读取test。默认四叶等权MSE+cos；按整树平均Top-1选最佳，叶子loss作同分判据。

验收：5项新增CPU测试；原test_ops.py、test_tree_ops.py；在隔离目录运行原smoke_tree_ops.sh，全部通过。真实默认网络使用原SVD多层权重，仅2组train/2组valid完成1次优化器更新，checkpoint可被原加载器加载；这只是运行测试，不构成效果验证。

原有git跟踪文件无改动。全部测试输出位于results/svd_chain_codecheck，独立新缓存位于data/svd_chain_v1。未启动正式30000步训练。没有启动GPU占卡程序。
