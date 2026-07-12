#!/bin/bash
# DGX 上批量下载 SoccerNet 皇马 720p(CR7 2014-17), 直连 KAUST(3.4MB/s), 断点续传+重试+跳过已完成。
# 后台 nohup 长跑(~13h)。日志: ~/workspace/soccernet_cr7/_batch.log
set -u
USER="xNGfp1W3wPeVOmQ"
PASS="s0cc3rn3t"
BASE="https://exrcsdrive.kaust.edu.sa/public.php/webdav/video_720p"
ROOT="$HOME/workspace/soccernet_cr7"
MANIFEST="$ROOT/real_madrid_manifest.txt"
LOG="$ROOT/_batch.log"
COMPLETE_MIN=840000000
enc(){ printf '%s' "$1" | sed 's/ /%20/g'; }

echo "[START] $(date)" >> "$LOG"
grep -v "2019-2020" "$MANIFEST" | while IFS= read -r line; do
  lg=$(printf '%s' "$line" | cut -d/ -f1)
  se=$(printf '%s' "$line" | cut -d/ -f2)
  gm=$(printf '%s' "$line" | cut -d/ -f3)
  dir="$ROOT/$lg/$se/$gm"; mkdir -p "$dir"
  for half in 1 2; do
    f="$dir/${half}_720p.mkv"
    sz=$(wc -c < "$f" 2>/dev/null || echo 0)
    if [ "$sz" -gt $COMPLETE_MIN ]; then echo "[skip] $se $gm H$half ($((sz/1024/1024))M)" >> "$LOG"; continue; fi
    url="$BASE/$(enc "$lg")/$se/$(enc "$gm")/${half}_720p.mkv"
    echo "[dl  ] $se $gm H$half ..." >> "$LOG"
    curl -s -C - --retry 40 --retry-delay 5 --retry-all-errors -u "$USER:$PASS" -o "$f" "$url" >> "$LOG" 2>&1
    sz=$(wc -c < "$f" 2>/dev/null || echo 0)
    if [ "$sz" -gt $COMPLETE_MIN ]; then echo "[done] $se $gm H$half -> $((sz/1024/1024))M" >> "$LOG"
    else echo "[WARN] $se $gm H$half 仅 $((sz/1024/1024))M(未完整, 重跑续传)" >> "$LOG"; fi
  done
done
echo "[FINISH] $(date)" >> "$LOG"
