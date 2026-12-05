> 当前状态：v33 r1 已在 A100-15 物理 GPU0 完成四阶段训练、14 目标评测和补充核验；本轮进程已退出，显存已释放。恢复控制器无共享锁或文件锁。检测能力与 v32 完全一致，定位 P-AUROC 小幅提高但整体 PRO 未超过 v32，保留 v32 为当前完整模型基线。

[完整结果](RESULTS.md) · [证据分析](REVIEW.md) · [资源统计](results/resource_summary.json) · [持续 GPU0 约定](GPU0_POLICY.md)

代码与全部本轮任务权重的最终交付以 [本地交付校验回执](artifacts/delivery_verification.json) 为准。RESUMED.md、STOPPED.md 记录历史执行状态，当前状态以本说明、pipeline_status.json 及 audit/final_process_check.json 为准。

# TransProbe v33

本轮增加四个对齐局部窗口，并在配对响应头中保留响应幅度与空间均值；从公开CLIP完整训练，VisA全量seed0、不设验证集、固定末轮。当前结果以pipeline_status.json、各stage complete.json及results/comparison.json为准。旧任务权重不用于初始化。

主方案D_response＋global_local在目标评测前固定。完整方法、对照和成功标准见PROTOCOL.md、protocol.json及analysis_plan.json。五个训练头A/B/C/D/E同容量同初始化，global_static/window_anchor另外分离窗口锚点收益。全图检测按v32原流程重训，并在进入新定位头训练前验证参数重建一致。

主要代码：window_features.py负责裁剪、冻结窗口CLIP和坐标回填；window_head.py负责五组匹配读出；train_windows.py负责新头训练；replay_train.py保留v32基础、静态、检测训练路径；train.py作阶段路由；predictor.py为无标签推理；evaluate.py、report.py、verify.py为完整评测和核验。

服务器目录 /home/ubuntu/MyDisk/TransProbe_optimization_20261110/v33，Python环境 /home/ubuntu/MyDisk/from-system-disk/Code/reproductions/AA-CLIP_20260909/.venv/bin/python。只使用物理GPU0 UUID GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff，不使用GPU3。活动控制器不使用文件锁，通过启动前检查避免同一实验重复运行。

公开权重地址：https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt 。vendor中权重链接指向这份公开权重，交付代码包不重复包含它。

训练完成后的原图推理入口：

```bash
export CUDA_VISIBLE_DEVICES=GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff
PY=/home/ubuntu/MyDisk/from-system-disk/Code/reproductions/AA-CLIP_20260909/.venv/bin/python
$PY tools/predict.py --images /absolute/image.png --category bottle --arm D_response --detector global_local --output /absolute/prediction
```

输出连续图像/像素logit；不接收目标标签、掩码或二值化阈值。评测原始像素图保存在远端results/raw；完成后交付代码、全部轮次任务权重及报告，公共权重与全量原始像素图保留在服务器。

当前工程修订为r1：所有匹配头保留完整非中心化内容，D保留原始响应，E单独比较中心化及RMS归一化响应。修订发生于目标评测之前，r0部分权重及代码保留，不用于r1初始化。
