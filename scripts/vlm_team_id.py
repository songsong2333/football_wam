"""用 DashScope VLM 识别每场皇马比赛的球衣颜色。"""
import json, os, base64, time, sys
from openai import OpenAI

API_KEY = "sk-ws-H.EMXXRDM.5U01.MEUCIQDW7eDkvXqOh-DOsn2XYCsnqSD2UwPmx4gUjpDOlrf1tgIgVPpttbj7yCEyQnqZe1knh0o5v0iXG4iOu4f9gilq9e4"
BASE_URL = "https://llm-kzpyuc9ugs95r4nj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
FRAMES_DIR = "/tmp/match_frames"
INDEX = f"{FRAMES_DIR}/index.txt"
OUT = "data/processed/team_colors.json"

PROMPT = """这是一场皇家马德里(Real Madrid)的足球比赛转播画面。
请看画面右上角或左上角的比分牌、队名标注。
告诉我：
1. 皇家马德里在这场比赛穿什么颜色的球衣？(主场通常白色，客场可能是蓝/黑/紫等)
2. 对手是哪支球队？穿什么颜色？

请严格用以下JSON格式回答（不要其他内容）：
{"real_madrid_kit": "白色/深蓝/黑色等描述", "opponent": "队名", "opponent_kit": "颜色描述"}"""

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# 读 index
entries = []
with open(INDEX) as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 4:
            entries.append({"id": parts[0], "league": parts[1], "season": parts[2], "match": parts[3]})

print(f"共 {len(entries)} 场比赛待识别")

# 试不同 model 名
MODELS = ["qwen-vl-max", "qwen2.5-vl-72b-instruct", "qwen-vl-plus", "qwen2-vl-72b-instruct"]
model_name = None

def try_api(frame_b64, model):
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}},
                {"type": "text", "text": PROMPT},
            ]
        }],
        temperature=0.1,
        max_tokens=200,
    )
    return resp.choices[0].message.content

# 先用第 1 帧测试 model 名
print("测试可用 model...")
test_frame = base64.b64encode(open(f"{FRAMES_DIR}/000.jpg", "rb").read()).decode()
for m in MODELS:
    try:
        r = try_api(test_frame, m)
        print(f"  {m}: OK -> {r[:80]}")
        model_name = m
        break
    except Exception as e:
        print(f"  {m}: FAIL {repr(e)[:80]}")

if not model_name:
    print("没有可用 model! 退出。")
    sys.exit(1)

print(f"\n用 model: {model_name}")

# 跑全部
results = []
for i, entry in enumerate(entries):
    fpath = f"{FRAMES_DIR}/{entry['id']}.jpg"
    if not os.path.exists(fpath):
        print(f"  [{i+1}] {entry['id']} 帧不存在, skip")
        continue

    frame_b64 = base64.b64encode(open(fpath, "rb").read()).decode()
    try:
        resp = try_api(frame_b64, model_name)
        # 尝试解析 JSON
        import re
        json_match = re.search(r'\{[^}]+\}', resp)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            parsed = {"raw": resp}

        result = {**entry, **parsed}
        results.append(result)
        rm_kit = parsed.get("real_madrid_kit", "?")
        opp = parsed.get("opponent", "?")
        print(f"  [{i+1}/{len(entries)}] {entry['match'][:40]} | 皇马:{rm_kit} | 对手:{opp}")
    except Exception as e:
        print(f"  [{i+1}] ERROR: {repr(e)[:80]}")
        results.append({**entry, "error": repr(e)[:100]})

    time.sleep(0.5)  # 避免限速

# 保存
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n=== DONE: {len(results)} 场识别完成 ===")
print(f"保存 -> {OUT}")
# 统计
kits = [r.get("real_madrid_kit", "?") for r in results if "error" not in r]
from collections import Counter
print(f"皇马球衣颜色分布: {Counter(kits).most_common()}")
