# TransProbe — v33 r1 源代码包

本包对应本聊天最新**完成训练与完整评测**的版本：`v33-window-aligned-amplitude-response / r1`，实验 E005。包含完整原始代码、依赖源码、实验设置、环境版本、数据清单及运行说明。**不包含训练好的模型、公开 CLIP 权重、数据集图像或原始预测数组。** 科学计算代码与完成实验的版本逐文件一致；新增内容仅为整理文档、环境清单、路径配置和分阶段资源记录工具。

这是 v33，不是原始投稿 PDF 的未修改实现，也不是 v32。v33 在同框架对照中存在小幅探针收益，但整体 PRO 未超过 v32；完整原结果在 `evidence/original_docs/RESULTS.md`，判断在 `evidence/original_docs/REVIEW.md`。

## 内容索引

| 位置 | 内容 |
| --- | --- |
| 根目录 `*.py`、`tools/`、`audit/` | 模型、训练、推理、指标、诊断与完整原实验运维源码 |
| `vendor/aa_clip/` | 实际使用的 AA-CLIP 依赖源码、模型配置、BPE 词表及许可证 |
| `protocol.json`、`analysis_plan.json` | 完整实验超参数和目标评测前固定的分析计划 |
| `docs/EXPERIMENT_SETTINGS.md` | 中文实验设置与训练阶段说明 |
| `environment/`、`requirements.txt` | 实验环境记录、完整已安装版本清单、环境创建与依赖安装文件 |
| `manifests/`、`configs/` | VisA 与 14 个目标数据集的样本清单、路径映射、公开 CLIP 信息 |
| `docs/RUNNING.md` | 从公开 CLIP 开始训练、完整评测、原图推理及恢复说明 |
| `scripts/` | 本次新增的配置、自检和顺序执行辅助工具 |
| `evidence/`、`references/` | 已完成实验记录、旧版统计及摘要哈希，无模型参数 |
| `SOURCE_PROVENANCE.json` | 复制自原版本的文件与 SHA256，对科学代码逐项追溯 |
| `PACKAGE_MANIFEST.json` | ZIP 文件清单及内容哈希 |

## 快速使用

在 Linux 机器上解压，并进入 `TransProbe/`。环境安装见 `environment/README.md`：

```bash
conda env create -f environment/environment.yml
conda activate transprobe-v33
python -m pip install -r environment/requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip check
```

在 A100-15 上也可直接激活原实验环境，不必重新安装：

```bash
source /home/ubuntu/MyDisk/from-system-disk/Code/reproductions/AA-CLIP_20260909/.venv/bin/activate
```

准备数据。服务器路径配置已给出；其他机器先复制 `configs/data_roots.example.json` 为自己的配置，填写实际绝对路径：

```bash
python scripts/prepare.py --data-roots configs/data_roots.server.json --apply
python scripts/prepare.py --check-data
```

准备**公开** CLIP。A100-15 上可以链接已存在的公开原始权重：

```bash
python scripts/prepare.py --clip /home/ubuntu/MyDisk/from-system-disk/Code/DeShift/artifacts/openai_clip/ViT-L-14-336px.pt --link
```

其他机器按 `configs/public_clip.json` 的 URL 下载，再执行 `python scripts/prepare.py --clip /absolute/path/ViT-L-14-336px.pt`。准备工具会验证 SHA256。没有公开 CLIP 和图像数据时只能做源码自检；没有四阶段训练产物时不能直接预测。

先检查代码和环境，再显示执行计划：

```bash
python scripts/check_package.py --runtime --weights
bash scripts/run_all.sh
```

确认环境与数据均已准备后，才实际运行：

```bash
bash scripts/run_all.sh --execute
```

顺序为 `preflight → base → static → detection → replay_check → controls → evaluate → report`。资源包装器固定 **A100-15 物理 GPU0**，使用 GPU UUID `GPU-be0171ba-07e5-ea81-0774-766ace8fe1ff`，**不使用共享锁**。同一新运行的全部阶段、恢复和评测共享 24 小时预算，记录在 `audit/portable_budget.json`；不应删除此文件重置预算，也不要同时启动两个相同目录的作业。其他任务不会被终止。

这些整理后的执行辅助脚本已完成 CPU 静态/配置/计划检查；本次打包没有重新训练，也没有把新增启动器称作已经完成一次 GPU 复现实验。已完成 GPU 实验使用的原入口仍完整保留在 `audit/run_gpu0.py`，其历史依赖和边界见 `docs/CODE_MAP.md`。

## 重要实验设置

- 源域 VisA 全部 12 类、10,821 张图像；源域图像标签和像素掩码允许使用。
- seed 0，无验证集；四阶段各 10 轮，固定末轮，不根据目标集选轮或选择分支。
- 输入 518×518；有效 batch 128、micro batch 16、评测 batch 32、workers 2。
- 全图 CLIP ViT-L/14，局部为四个 294×294 裁剪，各自缩放到 448×448。
- 五组同容量校正头：事实 A、干预 B、普通融合 C、原始配对响应 D、归一化响应 E。主模型在评测前固定为 D_response + global_local 检测。
- 原实现使用类别名生成正常/异常文本端点；原图预测需要 `--category`。它不使用目标标签训练、目标正常参考库或目标端参数更新。
- 14 个目标数据集，共 19,115 张测试图。Kvasir=Kvasir-SEG，Endo 未包含。

## 历史状态与新运行状态

原来的 `complete.json`、运行配置、资源统计与结果被收纳到 `evidence/`，**没有放进新运行的 `runs/` 或 `results/`**，因此不会因为旧结果存在而跳过新训练。`references/` 仅含统计和参数摘要哈希，不含任务权重。

旧的启动/停止/归档脚本是完整源码记录，可能含原服务器目录和历史 PID，不是新解压工程的默认入口。请按本 README 和 `docs/RUNNING.md` 运行。原训练权重仍留在原实验目录，没有被删除或修改。
