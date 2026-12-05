# v33 已按用户要求停止（2026-12-03T22:47:15+08:00）

用户明确要求结束本轮进程、释放显存并保留权重。训练控制器、训练进程、两个数据加载进程及等待评测控制器均已退出，共5个进程。GPU0上本任务约11.85GiB显存已释放；其他任务未作操作，GPU3未使用。

停止前进度为基础模型第8/10轮、第22/77步；已完成7轮。恢复检查点保存到第8轮第20步（本轮2560张呈现），包含模型、优化器、随机数状态及历史记录。源候选池10821张均已使用。第21–22步的内存更新未写入最近的恢复检查点；将来如经用户要求恢复，需要从已保存的位置继续。

本轮9个权重文件和r0早期尝试2个权重文件已备份到本地并逐一校验SHA256；15个历史关键权重及远端r0权重校验未变。远端训练目录和日志保留。目录runs/base下含initial.pt、epoch_01.pt至epoch_07.pt、resume.pt。

本轮尚未完成基础训练，static/detection/controls新阶段及目标评测均未执行。没有v33完整结果，不得标记实验完成或声称新探针已有收益。E005状态为cancelled、证据unvalidated；v32仍是最近完成并核验的版本。

远端：/home/ubuntu/MyDisk/TransProbe_optimization_20261110/v33

本地：F:/Codex-SSD/创意/transprobe_v33_20261203

停止证明audit/user_stop.json；恢复位置audit/stopped_checkpoint_summary.json；本地备份校验audit/stopped_local_backup.json。主控制器PID199053、训练PID199212、等待评测PID199135已退出；监控cell g50:49已不存在。无活动训练、评测、监控、goal、automation或subagent。不要自动恢复或重新启动，须依据用户后续指示。
