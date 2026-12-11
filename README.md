# YOLO 无人机目标检测

基于本地 Ultralytics 8.4.7 源码的无人机训练与批量检测实验。保留 `ultralytics/` 完整包、`configs/` 和自定义脚本。


## 项目概览

- **用途**：训练无人机目标检测模型，并对图片进行批量推理。
- **输入**：YOLO 格式的数据集、数据配置和模型权重。
- **输出**：训练结果、检测可视化、YOLO 标签及检测汇总 CSV。

## 快速使用

先按脚本中的配置准备数据和权重，并调整路径、设备与输出目录，再运行所需入口：

```bash
# 批量图片检测
python detect_images.py
# 合成数据训练实验
python train_three_synth.py
```

合成训练素材可由[泊松融合项目](https://github.com/Eolande666/poisson_image_editing)生成。各训练脚本对应不同实验配置，按需选择即可。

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
