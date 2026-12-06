"""Išsaugo nurodytų sekundžių kadrus su nupieštomis zonomis rankiniam skaičiavimui (R3).

Paleidimas:  python tools/export_frames.py videos/video1.mp4 1 10 20 35 50
             python tools/export_frames.py videos/video2_1080p.mp4 5 20 35 50 65 --config config_video2.yaml
Kadrai įrašomi į ground_truth/frames/. Jie skirti tik tavo skaičiavimui:
neįkelk jų į GitHub ir neįdėk į ataskaitą (juose matyti žmonės).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

if len(sys.argv) < 3:
    raise SystemExit("Naudojimas: python tools/export_frames.py <vaizdas> <sekundė> [sekundė ...]")

args = sys.argv[1:]
cfg_path = "config.yaml"
if "--config" in args:
    i = args.index("--config")
    cfg_path = args[i + 1]
    del args[i:i + 2]
video, seconds = args[0], [float(s) for s in args[1:]]
cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
out_dir = Path("ground_truth/frames") / Path(video).stem
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
colors = [(0, 200, 0), (255, 128, 0), (0, 0, 255), (0, 200, 255)]

for t in seconds:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok:
        print(f"{t} s: kadro nėra")
        continue
    for i, z in enumerate(cfg["zones"]):
        pts = np.array(z["polygon"], dtype=np.int32)
        cv2.polylines(frame, [pts], True, colors[i % len(colors)], 4)
        cv2.putText(frame, f"ZONA {z['name']}", tuple(pts[0] + [5, -10]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, colors[i % len(colors)], 3)
    cv2.putText(frame, f"t = {t:g} s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    path = out_dir / f"t{t:g}s.png"
    cv2.imwrite(str(path), frame)
    print("Išsaugota:", path)
cap.release()
