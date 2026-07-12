#!/bin/bash
# 批量下载 SoccerNet 皇马 720p 视频(CR7 2014-2017),经 clash 代理,断点续传+重试+跳过已完成。
# 后台 nohup 长跑(~15h)。日志: data/raw/soccernet_dl/_batch.log
set -u
PROXY="http://192.168.1.229:7897"
USER="xNGfp1W3wPeVOmQ"        # 720p 专用 user
PASS="s0cc3rn3t"
BASE="https://exrcsdrive.kaust.edu.sa/public.php/webdav/video_720p"
ROOT="data/raw/soccernet_dl"
MANIFEST="$ROOT/real_madrid_manifest.txt"
LOG="$ROOT/_batch.log"
COMPLETE_MIN=840000000        # >840MB 视为完整, 跳过

enc() { printf '%s' "$1" | sed 's/ /%20/g'; }
fsize() { stat -f%z "$1" 2>/dev/null || stat -c%s "$1" 2>/dev/null || echo 0; }

echo "[START] $(date)" >> "$LOG"
total=0; done_n=0
grep -v "2019-2020" "$MANIFEST" | while IFS= read -r line; do
  total=$((total+1))
  lg=$(printf '%s' "$line" | cut -d/ -f1)
  se=$(printf '%s' "$line" | cut -d/ -f2)
  gm=$(printf '%s' "$line" | cut -d/ -f3)
  dir="$ROOT/$lg/$se/$gm"
  mkdir -p "$dir"
  for half in 1 2; do
    f="$dir/${half}_720p.mkv"
    if [ -f "$f" ] && [ "$(fsize "$f")" -gt $COMPLETE_MIN ]; then
      echo "[skip] $se $gm H$half ($(($(fsize "$f")/1024/1024))M)" >> "$LOG"; continue
    fi
    url="$BASE/$(enc "$lg")/$se/$(enc "$gm")/${half}_720p.mkv"
    echo "[dl  ] $se $gm H$half ..." >> "$LOG"
    curl -s -C - --retry 40 --retry-delay 5 --retry-all-errors \
         -x "$PROXY" -u "$USER:$PASS" -o "$f" "$url" >> "$LOG" 2>&1
    sz=$(fsize "$f")
    if [ "$sz" -gt $COMPLETE_MIN ]; then
      echo "[done] $se $gm H$half -> $((sz/1024/1024))M" >> "$LOG"
    else
      echo "[WARN] $se $gm H$half 仅 $((sz/1024/1024))M (未完整, 下次重跑会续传)" >> "$LOG"
    fi
  done
done
echo "[FINISH] $(date)" >> "$LOG"
