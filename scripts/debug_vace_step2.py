"""单步调试 v2: 用 pipeline 自带 prepare_* 生成正确 96 通道 conditioning。"""
import torch, os, time
from PIL import Image
from diffusers import WanVACEPipeline, AutoencoderKLWan

mp = os.path.expanduser("~/workspace/wan_vace_14b")
data_root = os.path.expanduser("~/workspace/train_data")
N = 4

print("=== 加载 ===")
vae = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")

print("=== 加载数据 ===")
d = f"{data_root}/m00_s000"
frames = [Image.open(f"{d}/frames/{i:04d}.jpg").resize((832, 480)) for i in range(N)]
masks = [Image.open(f"{d}/masks/{i:04d}.png").resize((832, 480)) for i in range(N)]

print("=== 1. preprocess_conditions (pipeline 自带) ===")
video, mask, ref = pipe.preprocess_conditions(
    video=frames, mask=masks, reference_images=None,
    batch_size=1, height=480, width=832, num_frames=N,
    dtype=torch.float32, device="cuda",
)
print("video:", video.shape, "mask:", mask.shape)

print("=== 2. prepare_video_latents + prepare_masks ===")
conditioning_latents = pipe.prepare_video_latents(video, mask, ref, None, "cuda")
mask_prep = pipe.prepare_masks(mask, ref, None)
conditioning = torch.cat([conditioning_latents, mask_prep], dim=1).to(torch.bfloat16)
print("conditioning (control_hidden_states):", conditioning.shape)

print("=== 3. clean latents (VAE encode video) ===")
with torch.no_grad():
    clean = pipe.vae.encode(video.to(torch.float32)).latent_dist.sample().to(torch.bfloat16)
print("clean latents:", clean.shape)

print("=== 4. text encode ===")
tokens = pipe.tokenizer("soccer match", return_tensors="pt", padding="max_length",
                         max_length=512, truncation=True).to("cuda")
with torch.no_grad():
    text_emb = pipe.text_encoder(**tokens).last_hidden_state

print("=== 5. flow-matching noise ===")
noise = torch.randn_like(clean)
t = torch.tensor([0.5], device="cuda")
noisy = ((1 - t.view(-1,1,1,1,1)) * clean + t.view(-1,1,1,1,1) * noise).to(torch.bfloat16)
t_int = torch.tensor([500], device="cuda")

print("=== 6. transformer forward ===")
t0 = time.time()
pred = pipe.transformer(
    hidden_states=noisy,
    timestep=t_int,
    encoder_hidden_states=text_emb,
    control_hidden_states=conditioning,
    control_hidden_states_scale=torch.tensor([1.0]*8, device="cuda"),
)
dt = time.time() - t0
p = pred.sample if hasattr(pred, "sample") else pred[0]
print(f"=== SUCCESS! pred shape: {p.shape}, time: {dt:.1f}s ===")
print(f"GPU mem: {torch.cuda.memory_allocated()//1024//1024}MB")
