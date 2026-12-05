# 代码目录与职责

根目录科学代码与已完成 v33 r1 一致；SOURCE_PROVENANCE.json 记录每个复制文件的原路径及哈希。

| 文件 | 职责 |
| --- | --- |
| backbone.py / encoder.py / attention_probe.py | CLIP、事实特征及独立单层 VV 干预 |
| models.py / blocks.py / detection.py | 基础语义模型、静态细化、独立全局/局部检测 |
| window_features.py / window_head.py | 四窗口对齐与五组匹配定位头 |
| losses.py / augmentation.py / aa_preprocessing.py | 损失、源特征统计增强、AA-CLIP 图像增强 |
| data.py / image_io.py | 源图采样、数据清单、图像掩码读取 |
| train.py / replay_train.py / train_windows.py | 四阶段训练与检查点恢复 |
| predictor.py / tools/predict.py | 无目标标签的原图推理 |
| evaluate.py / metrics.py / fast_metrics.py / auc_gpu.py / report.py | 完整评测及历史比较 |
| preflight.py / audit/replay_check.py | 训练前检查、基础/静态/检测的 v32 数值重建 |
| audit/ | 原实验的完整运行、采样、验证、归档代码 |
| scripts/ | 本次整理增加的路径配置、静态检查与分阶段资源记录工具 |
| manifests/ | 实际样本 ID、标签、掩码和评测清单 |
| references/ | v28/v31/v32 统计参考与摘要哈希，均不含权重 |
| evidence/ | 完成实验的只读配置、报告与核验记录，不作为新运行状态 |

旧 `launch.py`、`run_pipeline.py` 以及 audit 中包含 stop/launch/resume/archive 的运维脚本为完整源码记录。部分依赖原实验 PID、历史目录或旧锁配置；新解压工程不直接执行这些历史入口。使用本包 README 的新运行命令。

`verify.py` 的完整逐图历史比对、`audit/provenance.py`、`audit/check_data.py`、`audit/analyze.py` 等历史审计还需要服务器旧版本目录或缓存。它们完整保留，但新机器的训练/主评测不以这些外部历史文件为前提；需用它们时应先恢复相应只读档案。`audit/replay_check.py` 只需要本包 references 中的摘要和新训练模型。
