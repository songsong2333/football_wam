"""全量训练数据准备: 74场比赛 → 200帧/样本 + 全员mask。"""
import cv2, os, json, time
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

W, H = 832, 480
FRAMES = 200
STRIDE = 1500  # 每 60 秒抽一个 200 帧样本
SAMPLES_PER_MATCH = 5

det = YOLO(os.path.expanduser("~/workspace/3D-Shot-Posture-Dataset/3dsp_utils/bot_sort/yolov8_player/best.pt"))
out = os.path.expanduser("~/workspace/train_full")
os.makedirs(out, exist_ok=True)

# 找所有下完的比赛
matches = []
root = os.path.expanduser("~/workspace/soccernet_cr7")
for lg in sorted(os.listdir(root)):
    if not os.path.isdir(f"{root}/{lg}"): continue
    for se in sorted(os.listdir(f"{root}/{lg}")):
        b = f"{root}/{lg}/{se}"
        if not os.path.isdir(b): continue
        for gm in sorted(os.listdir(b)):
            d = f"{b}/{gm}"
            if os.path.isdir(d) and os.path.exists(f"{d}/1_720p.mkv") and os.path.exists(f"{d}/2_720p.mkv"):
                matches.append(d)

print(f"=== {len(matches)} 场比赛, 每场最多 {SAMPLES_PER_MATCH} 样本 × {FRAMES} 帧 ===")
manifest = []
t0 = time.time()
total_frames = 0

for mi, mdir in enumerate(matches):
    # 用上半场
    vid = f"{mdir}/1_720p.mkv"
    cap = cv2.VideoCapture(vid)
    total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mname = os.path.basename(mdir)[:30]

    samples = 0
    for start in range(500, total_vid - FRAMES, STRIDE):
        if samples >= SAMPLES_PER_MATCH: break
        sid = f"m{mi:03d}_s{samples:03d}"
        sdir = f"{out}/{sid}"
        os.makedirs(f"{sdir}/frames", exist_ok=True)
        os.makedirs(f"{sdir}/masks", exist_ok=True)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        n = 0
        for fi in range(FRAMES):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (W, H))
            Image.fromarray(frame).save(f"{sdir}/frames/{fi:04d}.jpg", quality=85)
            # mask
            res = det(frame, verbose=False)
            mask = Image.new("L", (W, H), 0)
            draw = ImageDraw.Draw(mask)
            for box in res[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                draw.rectangle([int(x1), int(y1), int(x2), int(y2)], fill=255)
            mask.save(f"{sdir}/masks/{fi:04d}.png")
            n += 1
            total_frames += 1

        if n == FRAMES:
            manifest.append({"id": sid, "match": mname, "n_frames": n, "start": start})
            samples += 1

        if mi % 10 == 0 and samples == 1:
            elapsed = time.time() - t0
            rate = total_frames / elapsed if elapsed > 0 else 0
            print(f"  [{mi+1}/{len(matches)}] {mname}: {samples} samples | "
                  f"total {total_frames} frames | {rate:.0f} fps | "
                  f"elapsed {elapsed/60:.1f}min")

    cap.release()

json.dump(manifest, open(f"{out}/manifest.json", "w"), indent=2)
elapsed = time.time() - t0
print(f"\n=== DONE: {len(manifest)} samples × {FRAMES} frames = {len(manifest)*FRAMES} total ===")
print(f"    {elapsed/60:.1f} min, {total_frames/elapsed:.0f} fps avg")
print(f"    -> {out}")
