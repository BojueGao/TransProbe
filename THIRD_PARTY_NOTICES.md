# 第三方代码及来源

`vendor/aa_clip/` 为本实验实际使用的 AA-CLIP 依赖源码，保留其 LICENSE、文件内声明、CLIP 模型配置和 BPE 词表。AA-CLIP 上游：<https://github.com/Mwxinnn/AA-CLIP>。模型加载代码注明改编自 OpenAI CLIP；原始版权声明位于各源文件内。

公开 CLIP 权重的下载地址及 SHA256 位于 configs/public_clip.json，权重未打包。WinCLIP 的多尺度局部思想作为本轮窗口设计的参考，裁剪、重编码与窗口融合规则见 `configs/protocol.json` 的 `window_rule`；本包不是 WinCLIP 官方实现。

原实验使用类别名生成 CLIP normal/abnormal 文本端点；`predict.py --category` 是必填参数。请按实际代码描述任务边界，不能把这一版本称为“不使用类别名称/文本”的模型。所有目标图像只用于推理，不使用目标正常参考库或目标标签训练。
