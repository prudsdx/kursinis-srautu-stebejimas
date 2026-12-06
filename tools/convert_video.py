"""Sumažina vaizdo įrašo raišką ir kadrų dažnį (pvz., 4K 60 FPS -> 1920 px pločio, 30 FPS).

Paleidimas:
    python tools/convert_video.py videos/video2.mp4 videos/video2_1080p.mp4
    python tools/convert_video.py videos/video2.mp4 videos/video2_1080p.mp4 --width 1920 --fps 30
"""

import argparse

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--fps", type=float, default=30)
a = ap.parse_args()

cap = cv2.VideoCapture(a.src)
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
scale = min(1.0, a.width / w)
out_w, out_h = int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2
step = max(1, round(src_fps / a.fps))
out_fps = src_fps / step

writer = cv2.VideoWriter(a.dst, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
i = written = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        writer.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
        written += 1
    i += 1
cap.release()
writer.release()
print(f"{w}x{h} @ {src_fps:.0f} FPS -> {out_w}x{out_h} @ {out_fps:.0f} FPS, kadrų: {written}")
print(f"Koordinačių daugiklis: {scale:.4f}")
