# v33 已恢复运行（2026-12-03T23:07:26+08:00）

用户已明确要求重新开启训练，原停止指令由此次恢复授权替代。所有后续TransProbe方案的训练及推理固定A100-15物理GPU0，UUID GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff，型号NVIDIA A100-SXM4-40GB；不使用共享GPU锁，本次活动调度器也不使用文件锁。每次结果必须报告服务器/物理卡号、分阶段耗时及显存占用，区分本任务进程峰值、PyTorch分配/保留峰值和整卡其他任务占用。

E005/v33r1继续同一固定实验，恢复检查点为base第8轮完成第20步，包含优化器和RNG；公开CLIP起点、VisA全部10821图、seed0、无验证、四阶段10轮末轮评测均不变。训练根目录Python代码、protocol.json、analysis_plan.json哈希保持封存版本。新入口仅改变调度及资源记录；旧run_pipeline.py保留作来源记录，当前不执行其中的锁。

当前控制器PID353855，会话gpu0_resume_01，活动入口audit/run_gpu0.py，监控cell g50:75。所有后续训练、14目标评测、原图核验、延迟和源图诊断、保全及统计分析均由同一无锁调度器顺序执行，无独立等待控制器。此前停止时的恢复权重另存audit/execution_history/gpu0_resume_01/base_resume_before.pt；停止记录及本地备份保留。

资源记录位于audit/resources/gpu0_resume_01，按5秒采样本控制器进程组的NVML显存；另记录整卡使用量。每个子任务结束时记录PyTorch峰值与墙钟时长。训练完成后的complete.json累计训练日志耗时排除停止空档；恢复前未保存的两步会重算，不能将新会话时间冒充整轮完整耗时。

本地F:/Codex-SSD/创意/transprobe_v33_20261203；远端/home/ubuntu/MyDisk/TransProbe_optimization_20261110/v33。继续跟进到训练/评测/审查/本地交付全部完成。不得重复启动现有任务；不得运行旧bootstrap/register/amend/stop脚本。无goal、automation或subagent。目标结果尚未产生。
