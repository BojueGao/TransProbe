# 运行环境

实验实际环境：Linux x86_64，Python 3.10.19，PyTorch 2.10.0+cu130，torchvision 0.25.0+cu130，CUDA build 13.0，cuDNN 91501；A100-SXM4-40GB。
`runtime_experiment.json` 是实验期间记录；`pip_list_observed.json` / `requirements-observed.txt` 是打包时对同一服务器虚拟环境的只读版本盘点。它们不是完整操作系统镜像，也不包含已安装的 Python 或 CUDA 二进制。

在 Linux x86_64、具有兼容 CUDA 13.0 的 NVIDIA 驱动的机器上，从项目根目录执行：

```bash
conda env create -f environment/environment.yml
conda activate transprobe-v33
python -m pip install -r environment/requirements-torch.txt
python -m pip install -r requirements.txt
python -m pip check
```

已有 Python 3.10.19 时也可先 `python -m venv .venv`、`source .venv/bin/activate`，再执行两条 pip install。完整环境记录供精确版本追溯；默认安装清单只显式固定运行代码及附带 AA-CLIP 模块需要的依赖。若需要复刻全部间接包版本，可在独立环境用 `requirements-observed.txt` 作为版本约束；本次未重建整个虚拟环境。

`pkg_resources` 来自 setuptools，本代码的 tokenizer 依赖它，故固定实验中可用的 79.0.1。模型原始加载、TF32 关闭、确定性选项及混合精度均保留。Windows 不是本轮训练验证平台；GPU 资源采样依赖 Linux `/proc`、`setsid` 和 `nvidia-smi`。

服务器原环境路径：`/home/ubuntu/MyDisk/from-system-disk/Code/reproductions/AA-CLIP_20260909/.venv/bin/python`。使用它时无需重新安装。本包未包含预训练或任务权重，首次训练前还需要准备公开 CLIP，见根目录 README。
