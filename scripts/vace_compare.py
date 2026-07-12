"""对比预训练 vs LoRA微调: 同一皇马帧 + 全员mask → inpainting → 存对比图。"""
import torch, os, cv2, time
import numpy as np
from PIL import Image, ImageDraw
from peft import PeftModel
from diffusers import WanVACEPipeline, AutoencoderKLWan
from ultralytics import YOLO

mp = os.path.expanduser("~/workspace/wan_vace_14b")
lora_path = os.path.expanduser("~/workspace/vace_lora_ckpt/final")
det_model = os.path.expanduser("~/workspace/3D-Shot-Posture-Dataset/3dsp_utils/bot_sort/yolov8_player/best.pt")
OUT = os.path.expanduser("~/workspace/compare_out")
os.makedirs(OUT, exist_ok=True)

W, H, N = 832, 480, 4
PROMPT = "professional soccer match, Real Madrid in white jerseys vs Shakhtar Donetsk in red and black stripes"

# 取帧 + mask
print("=== 取帧 + YOLOv8 mask ===")
vid_path = os.popen("find ~/workspace/soccernet_cr7 -name '1_720p.mkv' -size +800M | head -1").read().strip()
cap = cv2.VideoCapture(vid_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 100 * 25)
raw_frames = []
for i in range(N):
    ret, fr = cap.read()
    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    fr = cv2.resize(fr, (W, H))
    raw_frames.append(fr)
cap.release()

det = YOLO(det_model)
frames_pil = [Image.fromarray(f) for f in raw_frames]
masks_pil = []
for fr in raw_frames:
    res = det(fr, verbose=False)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for box in res[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        d.rectangle([int(x1), int(y1), int(x2), int(y2)], fill=255)
    masks_pil.append(m)
print(f"  {N} frames, mask OK")

# mask 叠加可视化 (红色半透明)
for i, (fr, mk) in enumerate(zip(raw_frames, [np.array(m) for m in masks_pil])):
    vis = fr.copy()
    vis[mk > 0] = np.clip(vis[mk > 0].astype(int) + [128, 0, 0], 0, 255).astype(np.uint8)
    Image.fromarray(vis).save(f"{OUT}/input_masked_{i:02d}.jpg")
Image.fromarray(raw_frames[0]).save(f"{OUT}/input_original.jpg")

# 通用推理函数
def run_inference(pipe, tag):
    print(f"\n=== {tag} 推理 ===")
    video, mask, ref = pipe.preprocess_conditions(
        video=frames_pil, mask=masks_pil, reference_images=None,
        batch_size=1, height=H, width=W, num_frames=N,
        dtype=torch.float32, device="cuda")
    cond_lat = pipe.prepare_video_latents(video, mask, ref, None, "cuda")
    msk_prep = pipe.prepare_masks(mask, ref, None)
    conditioning = torch.cat([cond_lat, msk_prep], dim=1).to(torch.bfloat16)
    with torch.no_grad():
        clean = pipe.vae.encode(video.to(torch.float32)).latent_dist.sample().to(torch.bfloat16)

    t0 = time.time()
    output = pipe(
        prompt=PROMPT,
        video=frames_pil,
        mask=masks_pil,
        num_frames=N,
        num_inference_steps=15,
        height=H, width=W,
        guidance_scale=5.0,
    )
    dt = time.time() - t0
    out_frames = output.frames[0]
    print(f"  output: {out_frames.shape}, {dt:.1f}s")

    # 存每帧
    for i in range(min(N, len(out_frames))):
        of = out_frames[i]
        if hasattr(of, "cpu"): of = of.cpu().numpy()
        if of.max() <= 1: of = (of * 255).astype(np.uint8)
        Image.fromarray(of.astype(np.uint8)).save(f"{OUT}/{tag}_frame_{i:02d}.jpg")

    # 三联对比: 原始 | mask叠加 | 输出
    for i in range(min(N, len(out_frames))):
        of = out_frames[i]
        if hasattr(of, "cpu"): of = of.cpu().numpy()
        if of.max() <= 1: of = (of * 255).astype(np.uint8)
        of_img = Image.fromarray(of.astype(np.uint8)).resize((W // 2, H // 2))
        inp = Image.fromarray(raw_frames[i]).resize((W // 2, H // 2))
        mk_vis = Image.fromarray(np.clip(raw_frames[i].astype(int) + np.stack([np.array(masks_pil[i]) // 2] * 3, axis=-1), 0, 255).astype(np.uint8)).resize((W // 2, H // 2))
        combo = Image.new("RGB", (W // 2 * 3, H // 2), (0, 0, 0))
        combo.paste(inp, (0, 0))
        combo.paste(mk_vis, (W // 2, 0))
        combo.paste(of_img, (W, 0))
        combo.save(f"{OUT}/{tag}_combo_{i:02d}.jpg")
    print(f"  saved -> {OUT}/{tag}_*.jpg")
    return dt

# 1. 预训练 (无 LoRA)
print("\n[1] 加载预训练模型...")
vae = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")
run_inference(pipe, "pretrained")

# 卸载
del pipe
torch.cuda.empty_cache()

# 2. LoRA 微调
print("\n[2] 加载 LoRA 微调模型...")
vae2 = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe2 = WanVACEPipeline.from_pretrained(mp, vae=vae2, torch_dtype=torch.bfloat16)
pipe2.to("cuda")
pipe2.transformer = PeftModel.from_pretrained(pipe2.transformer, lora_path)
pipe2.transformer = pipe2.transformer.to(torch.bfloat16)
pipe2.transformer.eval()
run_inference(pipe2, "finetuned")

print(f"\n=== ALL DONE. Output -> {OUT}/ ===")
print("Files: input_original.jpg, input_masked_*.jpg, pretrained_*.jpg, finetuned_*.jpg, *_combo_*.jpg")
