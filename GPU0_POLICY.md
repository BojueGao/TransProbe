# TransProbe 持续执行约定

用户于2026-12-03明确指定：TransProbe当前及后续修改方案全部在A100-15物理GPU0训练和推理。GPU UUID为GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff，卡型NVIDIA A100-SXM4-40GB。设置CUDA_VISIBLE_DEVICES为该UUID后，进程内cuda:0对应物理GPU0。GPU3禁用。

不使用跨项目共享GPU锁；此次无锁入口audit/run_gpu0.py替代保留的历史入口。已有其他任务不被抢停。每次结果均须报告具体服务器、物理卡号、训练/推理/评测分阶段耗时、显存峰值；任务进程显存与整卡占用分开。采样峰值需注明采样间隔，PyTorch保留显存与实际进程占用不能混为同一数值。

实验协议仍由各轮configs/protocol.json约束，当前v33的科学配置和封存代码不变。资源策略见configs/execution_policy.json。后续复制新版本时从.research/project.json继承此约定，不恢复GPU2或共享锁的历史配置。
