# YOLO 无人机目标检测

基于本地 Ultralytics 8.4.7 源码的无人机训练与批量检测实验。保留 `ultralytics/` 完整包、`configs/` 和自定义脚本。

## 安装

```bash
python -m pip install -e .
```

## 入口

| 文件 | 用途 |
| --- | --- |
| `train.py` | 训练环境检查及基础训练实验 |
| `train_three_synth.py` | 多组合成数据训练 |
| `train_m0_640_hybrid_resume_and_detect.py` | 断点续训及检测 |
| `detect_images.py` | 批量图片检测、标签与 CSV 导出 |
| `configs/` | 无人机数据集配置 |

运行前检查各脚本顶部路径、模型、设备及 `configs/` 中的数据位置。自行准备 `datasets/` 下的训练数据和预训练权重；数据、`.pt` 权重、`runs/` 不随仓库上传。部分脚本仍保留原实验绝对路径，需按机器调整。训练会产生新结果，请先检查输出目录。

上游：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)。[原始 README](README.upstream.md) 和 [AGPL-3.0 许可证](LICENSE) 保留；本仓库是个人实验整理版。
