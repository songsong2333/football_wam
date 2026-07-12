"""Wan VACE LoRA 全量训练: 200帧(125进+75出) × 全部比赛数据。"""
import torch, os, json, time, random, gc
from PIL import Image
from peft import LoraConfig, get_peft_model
from diffusers import WanVACEPipeline, AutoencoderKLWan

mp = os.path.expanduser("~/workspace/wan_vace_14b")
data_root = os.path.expanduser("~/workspace/train_full")
OUT = os.path.expanduser("~/workspace/vace_lora_full")
os.makedirs(OUT, exist_ok=True)

PROMPT = "professional soccer match, Real Madrid in white jerseys playing on green field"
N_FRAMES = 200
TOTAL_STEPS = 500
SAVE_EVERY = 50
LR = 5e-5
LORA_R = 32
VAE_CHUNK = 25  # VAE 分块 encode (避免 200 帧 OOM)

print("=" * 60)
print(f"Wan VACE LoRA Full Training | {N_FRAMES} frames | rank={LORA_R}")
print("=" * 60)

# ── 加载 ──
t0 = time.time()
print("[1/4] loading model...")
vae = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")
print(f"      {time.time()-t0:.0f}s, GPU={torch.cuda.memory_allocated()/1e9:.1f}GB")

# ── LoRA ──
print("[2/4] LoRA + gradient checkpointing...")
cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_R*2,
                 target_modules=["to_q","to_k","to_v","to_out.0","to_fc1","to_fc2"],
                 lora_dropout=0.05, bias="none")
pipe.transformer = get_peft_model(pipe.transformer, cfg)
pipe.transformer = pipe.transformer.to(torch.bfloat16)
pipe.transformer.train()
pipe.transformer.gradient_checkpointing_enable()
pipe.transformer.enable_input_require_grads()
n_train = sum(p.numel() for p in pipe.transformer.parameters() if p.requires_grad)
print(f"      trainable: {n_train/1e6:.1f}M, rank={LORA_R}")

opt = torch.optim.AdamW([p for p in pipe.transformer.parameters() if p.requires_grad], lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_STEPS)

# ── text ──
print("[3/4] prompt encode...")
tok = pipe.tokenizer(PROMPT, return_tensors="pt", padding="max_length", max_length=512, truncation=True).to("cuda")
with torch.no_grad():
    text_emb = pipe.text_encoder(**tok).last_hidden_state

# ── data ──
print("[4/4] loading manifest...")
manifest = json.load(open(f"{data_root}/manifest.json"))
print(f"      {len(manifest)} samples\n")

def load_sample(sid, n):
    d = f"{data_root}/{sid}"
    fr = [Image.open(f"{d}/frames/{i:04d}.jpg").resize((832,480)) for i in range(n)]
    mk = [Image.open(f"{d}/masks/{i:04d}.png").resize((832,480)) for i in range(n)]
    return fr, mk

def vae_encode_chunked(video_tensor, chunk=VAE_CHUNK):
    """分块 VAE encode (避免 200 帧 OOM)。"""
    _, C, T, H, W = video_tensor.shape
    latents = []
    with torch.no_grad():
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            seg = video_tensor[:, :, s:e, :, :]
            lat = pipe.vae.encode(seg).latent_dist.sample().to(torch.bfloat16)
            latents.append(lat)
    return torch.cat(latents, dim=2)

# ── 训练 ──
print("=" * 70)
print(f"{'step':>5} | {'loss':>8} | {'lr':>8} | {'sec':>5} | {'GB':>5} | {'avg10':>7} | ETA")
print("-" * 70)

losses = []
for step in range(TOTAL_STEPS):
    t_step = time.time()
    sample = random.choice(manifest)
    try:
        frames, masks = load_sample(sample["id"], N_FRAMES)

        # conditioning (pipeline prepare)
        with torch.no_grad():
            vid, msk, ref = pipe.preprocess_conditions(
                video=frames, mask=masks, reference_images=None,
                batch_size=1, height=480, width=832, num_frames=N_FRAMES,
                dtype=torch.float32, device="cuda")
            cond_lat = pipe.prepare_video_latents(vid, msk, ref, None, "cuda")
            msk_prep = pipe.prepare_masks(msk, ref, None)
            conditioning = torch.cat([cond_lat, msk_prep], dim=1).to(torch.bfloat16)
            clean = vae_encode_chunked(vid)

        # flow-matching
        noise = torch.randn_like(clean)
        t_val = random.random()
        t_tensor = torch.tensor([t_val], device="cuda")
        noisy = ((1-t_tensor.view(-1,1,1,1,1))*clean + t_tensor.view(-1,1,1,1,1)*noise).to(torch.bfloat16)
        t_int = torch.tensor([int(t_val*1000)], device="cuda")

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
        sched.step()

        dt = time.time() - t_step
        losses.append(loss.item())
        gpu = torch.cuda.memory_allocated() / 1e9
        avg = sum(losses[-10:]) / min(len(losses), 10)
        eta = dt * (TOTAL_STEPS - step - 1)

        print(f"{step+1:>5} | {loss.item():>8.4f} | {sched.get_last_lr()[0]:.1e} | {dt:>5.0f} | {gpu:>5.1f} | {avg:>7.4f} | {eta/3600:>4.1f}h")

        if (step+1) % SAVE_EVERY == 0:
            pipe.transformer.save_pretrained(f"{OUT}/step{step+1}")
            print(f"      >> saved LoRA @ step {step+1}")

        del noisy, pred, loss, conditioning, clean, noise
        gc.collect()
        torch.cuda.empty_cache()

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"{step+1:>5} | OOM! 清理重试...")
            torch.cuda.empty_cache()
            gc.collect()
            continue
        else:
            print(f"{step+1:>5} | ERR: {repr(e)[:80]}")
            continue
    except Exception as e:
        print(f"{step+1:>5} | SKIP: {repr(e)[:80]}")
        continue

pipe.transformer.save_pretrained(f"{OUT}/final")
print(f"\n{'='*70}")
print(f"DONE. {len(losses)} steps. Final avg: {sum(losses[-10:])/min(len(losses),10):.4f}")
print(f"Total: {(time.time()-t0)/3600:.1f}h. LoRA -> {OUT}/final")
