import os
import shutil
import signal
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO


BASE = Path("/Users/eolande/vscode_project/yolo/ultralytics-8.4.7")
RUN_NAME = "drone_synth_m0_640_hybrid_lab_poisson_11000_yolov8n_cpu20"
RUN_DIR = BASE / "runs" / "detect" / RUN_NAME
LAST = RUN_DIR / "weights" / "last.pt"
BEST = RUN_DIR / "weights" / "best.pt"
DEST = Path(
    "/Users/eolande/vscode_project/paper_complex_background/weights/"
    "yolov8n-UAV-m0-640-hybrid-lab-poisson-11000.pt"
)
PAPER = Path("/Users/eolande/vscode_project/paper_complex_background")
DETECT_RUN = "m0_640_hybrid_lab_poisson_11000_conf25_min640"
DETECT_VIDEO = PAPER / "output" / f"uav_detection_result_{DETECT_RUN}.mp4"
SAMPLE_FRAME = PAPER / "output" / f"sample_{DETECT_RUN}_frame.png"


def stop_caffeinate() -> None:
    try:
        ps = subprocess.run(
            ["ps", "-axo", "pid,command"], text=True, capture_output=True, check=False
        )
        for line in ps.stdout.splitlines():
            if "caffeinate -dimsu" not in line:
                continue
            pid = int(line.strip().split(maxsplit=1)[0])
            os.kill(pid, signal.SIGTERM)
            print(f"Stopped caffeinate pid={pid}", flush=True)
    except Exception as exc:
        print(f"Could not stop caffeinate: {exc}", flush=True)


def extract_sample() -> None:
    cap = cv2.VideoCapture(str(DETECT_VIDEO))
    if not cap.isOpened():
        print(f"Could not open output video: {DETECT_VIDEO}", flush=True)
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    for idx in [total // 3, total // 2, min(total - 1, 900), 0]:
        if idx < 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            SAMPLE_FRAME.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(SAMPLE_FRAME), frame)
            print(f"Sample frame: {SAMPLE_FRAME}", flush=True)
            break
    cap.release()


def main() -> None:
    if not LAST.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {LAST}")

    print(f"Resuming YOLO training from {LAST}", flush=True)
    YOLO(str(LAST)).train(resume=True)

    if not BEST.exists():
        raise FileNotFoundError(f"Missing best checkpoint after training: {BEST}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BEST, DEST)
    print(f"Copied best weight to {DEST}", flush=True)

    env = os.environ.copy()
    env["MODEL_PATH"] = "weights/yolov8n-UAV-m0-640-hybrid-lab-poisson-11000.pt"
    env["RUN_NAME"] = DETECT_RUN
    env["YOLO_CONF"] = "0.25"
    print("Running paper detection with motion 640 crops and YOLO conf=0.25", flush=True)
    subprocess.run(
        ["/opt/miniconda3/envs/yolo/bin/python", "main.py"],
        cwd=str(PAPER),
        env=env,
        check=True,
    )
    extract_sample()
    stop_caffeinate()


if __name__ == "__main__":
    main()
