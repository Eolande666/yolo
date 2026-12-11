import os
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

# =========================================================
# 1. 配置
# =========================================================
MODEL_PATH = "runs/detect/drone_detection/weights/best.pt"   # 你的训练好模型
INPUT_DIR = "drone_images"                                 # 待检测图片文件夹
OUTPUT_DIR = "outputs"                                       # 输出目录

CONF_THRES = 0.05   # 置信度阈值
IOU_THRES = 0.45    # NMS IoU 阈值
IMG_SIZE = 640      # 推理尺寸
DEVICE = "mps"      # Mac 可用 "mps"，没有就改成 "cpu"

SAVE_TXT = True     # 是否保存 YOLO 格式预测 txt
SAVE_CSV = True     # 是否保存检测汇总 csv
DRAW_LABEL = True   # 是否在图片上画类别和置信度

# =========================================================
# 2. 创建输出目录
# =========================================================
OUTPUT_IMG_DIR = os.path.join(OUTPUT_DIR, "images")
OUTPUT_TXT_DIR = os.path.join(OUTPUT_DIR, "labels")
CSV_PATH = os.path.join(OUTPUT_DIR, "results.csv")

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)


# =========================================================
# 3. 画框函数
# =========================================================
def draw_boxes(image, boxes, class_names):
    """
    boxes: ultralytics result.boxes
    """
    img = image.copy()

    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())

        x1, y1, x2, y2 = map(int, xyxy)
        label = f"{class_names[cls_id]} {conf:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if DRAW_LABEL:
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    return img


# =========================================================
# 4. 保存 YOLO 格式 txt
# =========================================================
def save_yolo_txt(txt_path, boxes, img_w, img_h):
    """
    保存预测结果为 YOLO 格式：
    class x_center y_center width height confidence
    """
    with open(txt_path, "w", encoding="utf-8") as f:
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())

            x1, y1, x2, y2 = xyxy
            xc = ((x1 + x2) / 2) / img_w
            yc = ((y1 + y2) / 2) / img_h
            bw = (x2 - x1) / img_w
            bh = (y2 - y1) / img_h

            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {conf:.6f}\n")


# =========================================================
# 5. 主程序
# =========================================================
def main():
    print("=" * 60)
    print("批量 YOLO 检测开始")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型不存在: {MODEL_PATH}")
        return

    if not os.path.exists(INPUT_DIR):
        print(f"❌ 输入图片目录不存在: {INPUT_DIR}")
        return

    model = YOLO(MODEL_PATH)
    image_paths = sorted([
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ])

    if len(image_paths) == 0:
        print("❌ 没有找到可检测图片")
        return

    print(f"✅ 模型: {MODEL_PATH}")
    print(f"✅ 图片数量: {len(image_paths)}")
    print(f"✅ 输出目录: {OUTPUT_DIR}")

    csv_rows = []
    class_names = model.names

    for idx, image_path in enumerate(image_paths, 1):
        print(f"[{idx}/{len(image_paths)}] 检测: {image_path}")

        results = model.predict(
            source=image_path,
            conf=CONF_THRES,
            iou=IOU_THRES,
            imgsz=IMG_SIZE,
            device=DEVICE,
            verbose=False
        )

        result = results[0]
        image = cv2.imread(image_path)
        if image is None:
            print(f"⚠️ 读取失败: {image_path}")
            continue

        h, w = image.shape[:2]
        stem = Path(image_path).stem

        # 画框图
        vis_img = draw_boxes(image, result.boxes, class_names)
        save_img_path = os.path.join(OUTPUT_IMG_DIR, stem + ".jpg")
        cv2.imwrite(save_img_path, vis_img)

        # 保存 txt
        if SAVE_TXT:
            txt_path = os.path.join(OUTPUT_TXT_DIR, stem + ".txt")
            save_yolo_txt(txt_path, result.boxes, w, h)

        # 写 csv
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            x1, y1, x2, y2 = xyxy

            csv_rows.append([
                Path(image_path).name,
                class_names[cls_id],
                conf,
                int(x1), int(y1), int(x2), int(y2)
            ])

    if SAVE_CSV:
        with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "class_name", "confidence", "x1", "y1", "x2", "y2"])
            writer.writerows(csv_rows)

    print("=" * 60)
    print("✅ 批量检测完成")
    print(f"结果图: {OUTPUT_IMG_DIR}")
    if SAVE_TXT:
        print(f"标签txt: {OUTPUT_TXT_DIR}")
    if SAVE_CSV:
        print(f"汇总csv: {CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()