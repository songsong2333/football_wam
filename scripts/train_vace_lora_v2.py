"""Wan VACE LoRA 正式训练: step-based + loss/耗时/ETA + gradient checkpointing。"""
import torch, os, json, time, random
from PIL import Image
from peft import LoraConfig, get_peft_model
from diffusers import WanVACEPipeline, AutoencoderKLWan

mp = os.path.expanduser("~/workspace/wan_vace_14b")
data_root = os.path.expanduser("~/workspace/train_data")
OUT = os.path.expanduser("~/workspace/vace_lora_ckpt")
os.makedirs(OUT, exist_ok=True)

PROMPT = "professional soccer match, players in white and red jerseys on green field"
N_FRAMES = 4
TOTAL_STEPS = 100
SAVE_EVERY = 20
LR = 1e-4
LORA_R = 16

# ── 1. 加载 ──
print("=" * 60)
print("Wan VACE LoRA Training")
print("=" * 60)
t_start = time.time()
print("[1/4] loading model...")
vae = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")
print(f"      loaded in {time.time()-t_start:.0f}s, GPU={torch.cuda.memory_allocated()//1024//1024}MB")

# ── 2. LoRA ──
print("[2/4] adding LoRA...")
cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_R*2,
                 target_modules=["to_q","to_k","to_v","to_out.0"], lora_dropout=0.05, bias="none")
pipe.transformer = get_peft_model(pipe.transformer, cfg)
pipe.transformer = pipe.transformer.to(torch.bfloat16)
pipe.transformer.train()
try:
    pipe.transformer.gradient_checkpointing_enable()
    print("      gradient checkpointing ON")
except: print("      (gradient checkpointing N/A)")
n_train = sum(p.numel() for p in pipe.transformer.parameters() if p.requires_grad)
print(f"      trainable: {n_train/1e6:.1f}M params")

opt = torch.optim.AdamW([p for p in pipe.transformer.parameters() if p.requires_grad], lr=LR)

# ── 3. text encode (一次) ──
print("[3/4] encoding prompt...")
tok = pipe.tokenizer(PROMPT, return_tensors="pt", padding="max_length", max_length=512, truncation=True).to("cuda")
with torch.no_grad():
    text_emb = pipe.text_encoder(**tok).last_hidden_state

# ── 4. 数据 ──
print("[4/4] loading manifest...")
manifest = json.load(open(f"{data_root}/manifest.json"))
print(f"      {len(manifest)} samples, {TOTAL_STEPS} steps planned\n")

def load_sample(sid):
    d = f"{data_root}/{sid}"
    fr = [Image.open(f"{d}/frames/{i:04d}.jpg").resize((832,480)) for i in range(N_FRAMES)]
    mk = [Image.open(f"{d}/masks/{i:04d}.png").resize((832,480)) for i in range(N_FRAMES)]
    return fr, mk

# ── 训练 ──
print("=" * 60)
print(f"{'step':>5} | {'loss':>8} | {'lr':>8} | {'time/s':>6} | {'GPU/GB':>6} | ETA")
print("-" * 60)

losses = []
for step in range(TOTAL_STEPS):
    t0 = time.time()
    sample = random.choice(manifest)
    try:
        frames, masks = load_sample(sample["id"])

        # conditioning (pipeline prepare)
        with torch.no_grad():
            vid, msk, ref = pipe.preprocess_conditions(
                video=frames, mask=masks, reference_images=None,
                batch_size=1, height=480, width=832, num_frames=N_FRAMES,
                dtype=torch.float32, device="cuda")
            cond_lat = pipe.prepare_video_latents(vid, msk, ref, None, "cuda")
            msk_prep = pipe.prepare_masks(msk, ref, None)
            conditioning = torch.cat([cond_lat, msk_prep], dim=1).to(torch.bfloat16)
            # clean latents
            clean = pipe.vae.encode(vid.to(torch.float32)).latent_dist.sample().to(torch.bfloat16)

        # flow-matching noise
        noise = torch.randn_like(clean)
        t_val = random.random()
        t_tensor = torch.tensor([t_val], device="cuda")
        noisy = ((1 - t_tensor.view(-1,1,1,1,1)) * clean + t_tensor.view(-1,1,1,1,1) * noise).to(torch.bfloat16)
        t_int = torch.tensor([int(t_val * 1000)], device="cuda")

        # forward + loss + backward
        pred = pipe.transformer(
            hidden_states=noisy, timestep=t_int,
            encoder_hidden_states=text_emb,
            control_hidden_states=conditioning,
            control_hidden_states_scale=torch.tensor([1.0]*8, device="cuda"),
        )
        pred = pred.sample if hasattr(pred, "sample") else pred[0]
        loss = torch.nn.functional.mse_loss(pred.float(), clean.float())

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in pipe.transformer.parameters() if p.requires_grad], 1.0)
        opt.step()

        dt = time.time() - t0
        losses.append(loss.item())
        gpu_gb = torch.cuda.memory_allocated() / 1e9
        avg_loss = sum(losses[-10:]) / min(len(losses), 10)
        eta = dt * (TOTAL_STEPS - step - 1)

        print(f"{step+1:>5} | {loss.item():>8.4f} | {LR:.1e} | {dt:>6.1f} | {gpu_gb:>6.1f} | {eta/60:>4.0f}m")

        if (step + 1) % SAVE_EVERY == 0:
            pipe.transformer.save_pretrained(f"{OUT}/step{step+1}")
            print(f"      >> saved LoRA @ step {step+1}")

    except Exception as e:
        print(f"{step+1:>5} | SKIP: {repr(e)[:80]}")
        continue

# ── 保存 ──
pipe.transformer.save_pretrained(f"{OUT}/final")
print(f"\n{'='*60}")
print(f"DONE. {len(losses)} steps trained. Final avg loss: {sum(losses[-10:])/min(len(losses),10):.4f}")
print(f"LoRA saved -> {OUT}/final")
print(f"Total time: {(time.time()-t_start)/60:.1f} min")
