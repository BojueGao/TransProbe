# 代码目录与职责

## 常用入口

| 文件 | 用途 |
| --- | --- |
| [train.py](../train.py) | 四阶段训练与检查点恢复 |
| [evaluate.py](../evaluate.py) | 评测固定目标数据集 |
| [predict.py](../predict.py) | 原图推理，输出图像分数和像素异常图 |

## 实现目录

| 位置 | 职责 |
| --- | --- |
| [transprobe/models/](../transprobe/models/) | 冻结 CLIP、事实与干预特征、全局与局部检测、窗口校正头 |
| [transprobe/data/](../transprobe/data/) | 源域采样、清单读取、图像与掩码读取、训练增强 |
| [transprobe/training/](../transprobe/training/) | 训练预检、各阶段实现和损失函数 |
| [transprobe/metrics/](../transprobe/metrics/) | 图像与像素指标、PRO、比较报告 |
| [transprobe/common.py](../transprobe/common.py)、[tensor_ops.py](../transprobe/tensor_ops.py) | 公共路径、配置、张量操作和检查点工具 |
| [scripts/](../scripts/) | 数据路径配置、源码检查、分阶段执行与资源记录 |
| [tools/](../tools/) | 推理兼容入口、速度测试和源域诊断 |
| [audit/](../audit/) | 原实验启动器与验证脚本 |
| [manifests/](../manifests/)、[configs/](../configs/) | 样本 ID、标签与数据划分，数据根目录模板与 CLIP 权重配置 |
| [references/](../references/) | 评测报告和回放校验需要的参考统计与参数摘要 |

用 [运行指南](RUNNING.md) 中的 `scripts/run_stage.py` 或 `scripts/run_all.sh` 执行各阶段。原实验启动器位于 `audit/launch.py`、`audit/launch_legacy.py` 与 `audit/run_pipeline.py`，部分审计步骤需读取原服务器上的历史目录或缓存。标准训练与评测使用仓库自带的回放参考摘要。

[SOURCE_PROVENANCE.json](../provenance/SOURCE_PROVENANCE.json) 记录归档时的路径与 SHA-256。调整了导入或路径的文件另记当前仓库校验值。
