"""Perpiešia šilumos žemėlapį iš išsaugotų skaičių, nepaleidžiant viso apdorojimo iš naujo.

Paleidimas:
    python tools/render_heatmap.py results/<aplankas> videos/video1.mp4
    python tools/render_heatmap.py results/<aplankas> videos/video1.mp4 --opacity 0.4
Sukuria results/<aplankas>/heatmap.png.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from heatmap import LightHeatmap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("video")
ap.add_argument("--opacity", type=float, default=0.6)
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Nepavyko nuskaityti vaizdo.")

h, w = frame.shape[:2]
hm = LightHeatmap(w, h)
hm.acc = np.load(Path(a.run) / "heatmap_acc.npy")
background = cv2.GaussianBlur(frame, (0, 0), sigmaX=25)  # žmonės neatpažįstami (NFR2)
out = Path(a.run) / "heatmap.png"
cv2.imwrite(str(out), hm.render(background, a.opacity))
print("Išsaugota:", out)
