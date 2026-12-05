# 训练、评测与原图推理

所有命令在解压后的 TransProbe 根目录执行。先完成 README 中的 Linux 环境、数据路径及公开 CLIP 准备。新的运行目录不能复用其他独立实验的 runs/；本压缩包没有任何任务权重或旧运行完成标记。

## 路径配置与检查

```bash
python scripts/check_package.py
python scripts/prepare.py --data-roots configs/data_roots.server.json
# 上条只预览；确认后应用：
python scripts/prepare.py --data-roots configs/data_roots.server.json --apply
python scripts/prepare.py --check-data
python scripts/check_package.py --runtime --weights
```

换机器时修改自己的数据根目录映射，每个目录应能直接拼接原清单中的 image_path / mask_path。路径工具只改 root，不改样本 ID、标签、顺序、阈值或 train/test/all 成员。原清单永久保存在 configs/original_manifests/。图像、掩码必须由使用者另行准备。

代码默认支持原服务器缓存。新增运行包装器设置 `TRANSPROBE_DISABLE_SOURCE_CACHE=1` 和 `TRANSPROBE_DISABLE_TARGET_CACHE=1`，从配置后的真实目录读取，避免意外采用旧路径缓存；直接执行科学脚本时也应设置这两个变量。

## 顺序执行

```bash
bash scripts/run_all.sh             # 仅打印计划，零 GPU 计算
bash scripts/run_all.sh --execute   # 真正开始：预检、四阶段、评测、报告
```

也可逐阶段执行，适合检查日志后继续：

```bash
python scripts/run_stage.py preflight --execute
python scripts/run_stage.py base --execute
python scripts/run_stage.py static --execute
python scripts/run_stage.py detection --execute
python scripts/run_stage.py replay_check --execute
python scripts/run_stage.py controls --execute
python scripts/run_stage.py evaluate --execute
python scripts/run_stage.py report --execute
```

每阶段日志 `audit/portable_序号_阶段.log`，资源为 `audit/resources/portable_序号_阶段/`。记录任务进程组 NVML 采样峰值、整卡及其他进程占用、PyTorch 实际分配/保留峰值、墙钟时间；不能把这些不同口径混为一个显存值。CUDA 可见设备固定为 GPU0 UUID，不使用共享锁；请单次顺序启动，不同时调用多个包装器。

`audit/portable_budget.json` 累计同一个运行目录所有阶段的墙钟时间，包含恢复和评测，不能通过换 session 名称重置。上限 24 小时；耗尽后停止当前包装器启动的子进程组并报错，其他任务不受影响。异常强杀包装器后，账本会保守计入未清晰记录的中断空档，不自动放宽预算。

科学阶段依赖：static 读取本次 base；controls 读取本次 base/static；检测独立训练；评测读取四阶段 final.pt 并核对 complete.json SHA256。replay_check 使用 references 的 v32 摘要要求前三阶段数值一致；若失败，优先核对环境/数据/精度，不能改 passed=true 或跳过失败去宣称等价复现。

## 中断与恢复

训练周期性保存 `runs/<stage>/resume.pt`，包含模型、优化器和随机数状态。恢复时执行**同一目录、同一阶段**的 run_stage 命令；保留原 protocol、代码和 manifest。数据路径工具在训练开始后拒绝改动清单。以最后写入的检查点为准，未写入的步骤会重算；不根据目标指标挑选检查点。

模型完成后，`runs/<stage>/final.pt` 是固定第 10 轮权重，`complete.json` 是对应记录。源码包只有历史只读说明，初次解压时这些文件不存在。

## 完整目标评测与报告

evaluate 运行 14 个固定目标清单，保存七种定位读出、四种检测读出及指标。`results/raw` 的多组 518×518 浮点图会占用大量磁盘，应预留至少约 160 GiB 工作空间。恢复评测可复用当前运行匹配相同权重哈希的已完成类别，不把别的实验结果复制到该目录。

report 使用 references 中的历史统计，输出 `results/comparison.json`、CSV 和 HTML；无需历史训练权重。原实验的 `verify.py` 还会逐图对照相邻 v32 原始结果，未作为独立包默认步骤；若需同等历史审计，必须先准备原服务器只读旧结果。

## 单张或多张原图推理

先完成本目录四阶段训练，再执行：

```bash
export CUDA_VISIBLE_DEVICES=GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff
export TRANSPROBE_DISABLE_SOURCE_CACHE=1
export TRANSPROBE_DISABLE_TARGET_CACHE=1
python tools/predict.py --images /absolute/path/example.png --category bottle \
  --arm D_response --detector global_local --output /absolute/path/prediction
```

`--category` 为该图所属对象类别，用于 CLIP 文本端点；无需目标图像的异常标签或掩码。输出 `prediction.npz`（image_logits / pixel_logits）及 metadata.json；连续 logit 没有伪装成已校准概率，也没有目标阈值拟合。窗口配对干预与冻结模型均逐图执行，不建立目标参考库。

需要带资源记录的标准速度诊断时，运行 `python scripts/run_stage.py benchmark --execute`；它也计入本目录预算。原实验 batch 16、1 次预热、5 次重复，D 前向流程约 5.3356 秒/批、2.9987 图/秒，含 CPU→GPU 复制，不含数据文件读取和预处理。

本次交付仅做了源码完整性、语法、配置和启动计划检查，未重新安装整个 Linux 环境或执行新增包装器的 GPU 训练分支。原模型已完成训练和评测的证据与本次代码打包验证分别存放，不混为同一次实验。
