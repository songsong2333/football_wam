"""从每场皇马比赛取 1 帧 (t=120s, 比分牌可见) → /tmp/match_frames/"""
import cv2, os

root = os.path.expanduser("~/workspace/soccernet_cr7")
out = "/tmp/match_frames"
os.makedirs(out, exist_ok=True)

matches = []
for lg in sorted(os.listdir(root)):
    if not os.path.isdir(f"{root}/{lg}"): continue
    for se in sorted(os.listdir(f"{root}/{lg}")):
        b = f"{root}/{lg}/{se}"
        if not os.path.isdir(b): continue
        for gm in sorted(os.listdir(b)):
            d = f"{b}/{gm}"
            if os.path.isdir(d) and os.path.exists(f"{d}/1_720p.mkv"):
                matches.append((lg, se, gm, d))

print(f"found {len(matches)} matches")
with open(f"{out}/index.txt", "w") as f:
    for i, (lg, se, gm, d) in enumerate(matches):
        vid = f"{d}/1_720p.mkv"
        cap = cv2.VideoCapture(vid)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 120 * 25)
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame = cv2.resize(frame, (832, 480))
            path = f"{out}/{i:03d}.jpg"
            cv2.imwrite(path, frame)
            f.write(f"{i:03d}\t{lg}\t{se}\t{gm}\n")
        if (i+1) % 10 == 0:
            print(f"  [{i+1}/{len(matches)}] done")
print(f"extracted {len(matches)} frames -> {out}")
