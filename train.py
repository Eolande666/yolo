import torch
import os
import subprocess
import sys


# =========================
# 基础路径
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "datasets",
    "mountain_crop"
)

YAML_PATH = os.path.join(
    BASE_DIR,
    "configs",
    "drone.yaml"
)

RUN_NAME = "drone_detection_mountain"

CHECKPOINT_DIR = os.path.join(
    BASE_DIR,
    "runs",
    "detect",
    RUN_NAME,
    "weights"
)

LAST_PT = os.path.join(CHECKPOINT_DIR, "last.pt")
BEST_PT = os.path.join(CHECKPOINT_DIR, "best.pt")


# =========================
# 环境检查
# =========================
def check_environment():
    print("=" * 60)
    print("检查训练环境...")
    print("=" * 60)

    print(f"PyTorch版本: {torch.__version__}")

    # 设备判断（修复 MPS 识别问题）
    device = torch.device("cpu")
    if torch.backends.mps.is_available():
        print("✅ MPS可用")
        device = torch.device("mps")
    else:
        print("❌ 使用CPU")

    # 自动安装 ultralytics
    try:
        import ultralytics
        print(f"✅ YOLO版本: {ultralytics.__version__}")
    except ImportError:
        print("正在安装 ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        import ultralytics

    # 检查文件是否存在
    if not os.path.exists(DATASET_PATH):
        print(f"❌ 数据集不存在: {DATASET_PATH}")
        return False, device
    if not os.path.exists(YAML_PATH):
        print(f"❌ YAML配置文件不存在: {YAML_PATH}")
        return False, device

    print(f"✅ 数据集路径: {DATASET_PATH}")
    print(f"✅ YAML路径: {YAML_PATH}")
    return True, device


# =========================
# 训练 YOLO
# =========================
def train_yolo():
    print("=" * 60)
    print("开始训练YOLO")
    print("=" * 60)

    ok, device = check_environment()
    if not ok:
        return

    from ultralytics import YOLO

    # =========================
    # 断点续训
    # =========================
    if os.path.exists(LAST_PT):
        print("\n✅ 检测到断点，从 last.pt 继续训练")
        model = YOLO(LAST_PT)
        resume_flag = True
    else:
        print("\n✅ 未检测到断点，从 yolov8n.pt 初始化训练")
        model = YOLO("yolov8n.pt")
        resume_flag = False

    # =========================
    # 训练参数（Mac 优化版）
    # =========================
    train_args = {

    # =========================
    # 数据
    # =========================
    'data': YAML_PATH,

    # epoch
    'epochs': 30,

    # 图像尺寸
    'imgsz': 640,

    # batch
    'batch': 8,

    # Mac
    'workers': 0,

    # device
    'device': "mps",

    # run
    'name': RUN_NAME,

    # resume
    'resume': resume_flag,

    # early stop
    'patience': 8,

    # 单类别
    'single_cls': True,

    # MPS必须关
    'amp': False,

    # cache
    'cache': True,

    # verbose
    'verbose': True,

    # =========================
    # 数据增强（大幅降低）
    # =========================

    # 你不是小目标
    # 不需要强 mosaic
    'mosaic': 0.1,

    # 建议直接关
    'mixup': 0.0,

    # 合成数据不要copy paste
    'copy_paste': 0.0,

    # hsv适度
    'hsv_h': 0.01,
    'hsv_s': 0.3,
    'hsv_v': 0.2,

    # 翻转
    'fliplr': 0.5,

    # 降低几何增强
    'degrees': 1.0,
    'scale': 0.1,
    'translate': 0.03,

    # =========================
    # 优化器（重点）
    # =========================

    # 不再auto
    'optimizer': 'AdamW',

    # 大幅降低学习率
    'lr0': 0.0003,

    'lrf': 0.01,

    'weight_decay': 0.0005,

    'warmup_epochs': 5,

    # =========================
    # 保存
    # =========================

    'save': True,

    'save_period': 5,

    'val': True,

    'plots': True,
}

    # 打印参数
    print("=" * 60)
    print("训练参数")
    print("=" * 60)
    for k, v in train_args.items():
        print(f"{k}: {v}")

    print("\n开始训练...\n")

    # 开始训练
    model.train(**train_args)
    print("\n训练完成！")

    # =========================
    # 输出模型路径
    # =========================
    print("\n" + "=" * 60)
    print("模型保存路径")
    print("=" * 60)

    if os.path.exists(BEST_PT):
        print("✅ 最佳模型:", BEST_PT)
    if os.path.exists(LAST_PT):
        print("✅ 最新断点:", LAST_PT)


# =========================
# 主函数
# =========================
def main():
    print("=" * 60)
    print("YOLO Drone Detection Training")
    print("=" * 60)
    train_yolo()


if __name__ == "__main__":
    main()