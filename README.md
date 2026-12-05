# TransProbe: Transferable Deviation Probes for Zero-Shot Anomaly Detection

本仓库提供 TransProbe `v33-window-aligned-amplitude-response / r1`（E005）的源代码、固定实验协议、依赖版本和运行命令。复现参数以仓库中的 [protocol.json](configs/protocol.json)、数据清单和训练脚本为准。

## 代码入口

| 入口 | 用途 |
| --- | --- |
| [train.py](train.py) | 训练 `base`、`static`、`detection` 和 `controls` 四个阶段 |
| [evaluate.py](evaluate.py) | 执行目标数据集评测，生成图像级和像素级指标 |
| [predict.py](predict.py) | 输入图像和对象类别，生成图像分数与异常图 |

核心代码集中在 [transprobe/](transprobe/)。其中 [models/](transprobe/models/) 放模型与探针，[data/](transprobe/data/) 放数据和预处理，[training/](transprobe/training/) 放训练与损失，[metrics/](transprobe/metrics/) 放指标和报告。

实验配置和路径模板见 [configs/](configs/)，样本清单见 [manifests/](manifests/)，发布清单和来源校验见 [provenance/](provenance/)。

## 论文总体框架

![论文图 2，TransProbe 总体框架](docs/paper/figure-2-framework.png)

## 论文定量结果

论文表 1 给出工业与医学数据集上的零样本异常检测及定位对比。图表保留论文原编号。

![论文表 1，主结果对比](docs/paper/table-1-benchmark.png)

<details>
<summary>消融实验（论文表 2–5）</summary>

![论文表 2，探针库学习](docs/paper/table-2-probe-bank.png)

![论文表 3，正常参考构造](docs/paper/table-3-normal-reference.png)

![论文表 4，类别条件与响应信号](docs/paper/table-4-response-cues.png)

![论文表 5，辅助监督与探针库冻结](docs/paper/table-5-supervision-freezing.png)

</details>

## 仓库实验设置

| 项目 | v33 r1 实际配置 |
| --- | --- |
| 初始化与特征 | 冻结的 OpenAI CLIP ViT-L/14@336px，特征层 6 / 12 / 18 / 24，特征宽度 768 |
| 源域训练 | VisA `all` 划分，12 类、10,821 张图像。每组从同类别采 2 张正常图和 2 张异常图，每轮呈现 9,744 次 |
| 训练和选模 | Seed 0，`base → static → detection → controls` 各 10 轮，固定取各阶段末轮。无验证划分 |
| 输入与批量 | 518×518；4 个 294×294 重叠裁剪分别缩放到 448×448。有效 batch 128，micro batch 16，评测 batch 32，workers 2 |
| 优化器 | AdamW，余弦学习率从初始值降到 0.1 倍，梯度裁剪范数 5 |
| 数值精度 | CLIP FP32、TF32 关闭、冻结特征存储 FP16。适配器及窗口头线性或卷积使用 BF16，融合、损失与插值使用 FP32 |
| 评测 | 14 个目标数据集、19,115 张测试图，包含图像 AUROC/AP、像素 AUROC 和 PRO。PRO 用 200 个阈值、8 连通区域、FPR 上限 0.3 |
| 主评测读出 | 定位用 `D_response`，图像级检测用 `global_local`。目标类别名用于 CLIP 文本端点 |

| 训练阶段 | 初始学习率 | 权重衰减 |
| --- | --- | --- |
| `base` | visual `5e-5` / text `1e-3` / other `1e-4` | 0.01 |
| `static` | `3e-3` | 0.01 |
| `detection` | visual `5e-5` / text `1e-3` / other `3e-4` | 0.01 |
| `controls` | `3e-4` | 0.05 |

各阶段的损失、增强方式、对照头和完整目标集见 [实验设置](docs/EXPERIMENT_SETTINGS.md)。

## 环境与运行

原实验环境为 Linux x86_64、Python 3.10.19、PyTorch 2.10.0+cu130、torchvision 0.25.0+cu130、CUDA 构建版本 13.0、cuDNN 91501，测试硬件为 NVIDIA A100-SXM4-40GB。需要兼容 CUDA 13.0 的 NVIDIA 驱动。完整版本记录见 [环境说明](environment/README.md)。

### 1. 安装依赖

```bash
git clone https://github.com/BojueGao/TransProbe.git
cd TransProbe
conda env create -f environment/environment.yml
conda activate transprobe-v33
python -m pip install -r environment/requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip check
```

### 2. 准备数据与公开 CLIP 权重

根据 [数据根目录模板](configs/data_roots.example.json) 为 15 个数据集填写实际绝对路径。每个路径需能和清单中的 `image_path`、`mask_path` 拼接。数据图像、掩码和模型文件由运行者准备。公开 CLIP 的下载地址和 SHA-256 在 [public_clip.json](configs/public_clip.json)，准备脚本会核验权重文件。

```bash
python scripts/prepare.py --data-roots /absolute/path/data_roots.json --apply
python scripts/prepare.py --check-data
python scripts/prepare.py --clip /absolute/path/ViT-L-14-336px.pt
python scripts/check_package.py --runtime --weights
```

### 3. 训练、评测和报告

启动脚本按 [execution_policy.json](configs/execution_policy.json) 使用 A100-15 的物理 GPU 0，并记录同一运行目录累计 24 小时的单卡预算。迁移运行时需检查该文件中的 `gpu_uuid` 与 [protocol.json](configs/protocol.json) 中的 `gpu_uuids_allowed`。脚本要求所选设备为物理 GPU 0。完整评测建议预留约 160 GiB 工作空间。

```bash
bash scripts/run_all.sh             # 打印执行计划
bash scripts/run_all.sh --execute   # 执行训练、评测与报告生成
```

执行顺序为 `preflight → base → static → detection → replay_check → controls → evaluate → report`。训练完成后，单图推理使用当前运行的四阶段权重和对象类别名。

```bash
export CUDA_VISIBLE_DEVICES="$(python -c 'import json; print(json.load(open("configs/execution_policy.json"))["gpu_uuid"])')"
export TRANSPROBE_DISABLE_SOURCE_CACHE=1
export TRANSPROBE_DISABLE_TARGET_CACHE=1
python predict.py --images /absolute/path/example.png --category bottle \
  --arm D_response --detector global_local --output /absolute/path/prediction
```

逐阶段命令、恢复方法和输出目录见 [运行指南](docs/RUNNING.md)。各文件职责见 [代码索引](docs/CODE_MAP.md)，AA-CLIP 的来源和授权见 [第三方声明](THIRD_PARTY_NOTICES.md)。
