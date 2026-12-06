"""Linijos ir zonų parinkimas spustelint ant pirmo vaizdo kadro.

Paleidimas:  python tools/pick_points.py videos/video1.mp4

Eiga (instrukcija rodoma kadro viršuje):
  1) LINIJA  – 2 taškai (kairė ir dešinė linijos galai)
  2) ZONA A  – 4 kampai ratu (kairė viršus, dešinė viršus, dešinė apačia, kairė apačia)
  3) ZONA B  – 4 kampai ratu
Klavišai:  u – atšaukti paskutinį tašką,  r – pradėti iš naujo,  q – baigti.
Pabaigoje terminale išvedamas tekstas, kurį reikia įklijuoti į config.yaml.
"""

import sys

import cv2

STEPS = [("LINIJA", 2, (0, 0, 255)), ("ZONA A", 4, (0, 200, 0)), ("ZONA B", 4, (255, 128, 0))]
WIN = "Taskai (u - atsaukti, r - is naujo, q - baigti)"

if len(sys.argv) < 2:
    raise SystemExit("Naudojimas: python tools/pick_points.py <vaizdo failas>")

cap = cv2.VideoCapture(sys.argv[1])
ok, original = cap.read()
cap.release()
if not ok:
    raise SystemExit("Nepavyko nuskaityti kadro.")

h, w = original.shape[:2]
print(f"Kadro dydis: {w}x{h}")
groups = [[] for _ in STEPS]
thick = max(2, w // 400)
font = max(0.8, w / 1200)


def current_step():
    for i, (_, n, _) in enumerate(STEPS):
        if len(groups[i]) < n:
            return i
    return None


def redraw():
    img = original.copy()
    for (name, n, color), pts in zip(STEPS, groups):
        for k, p in enumerate(pts):
            cv2.circle(img, tuple(p), thick * 3, color, -1)
            cv2.putText(img, str(k + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, font, color, thick)
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, tuple(a), tuple(b), color, thick)
        if n == 4 and len(pts) == 4:
            cv2.line(img, tuple(pts[-1]), tuple(pts[0]), color, thick)
        if pts:
            cv2.putText(img, name, (pts[0][0], pts[0][1] - 30), cv2.FONT_HERSHEY_SIMPLEX, font, color, thick)
    step = current_step()
    if step is None:
        msg = "Viskas pazymeta - spausk q"
    else:
        name, n, _ = STEPS[step]
        msg = f"{name}: taskas {len(groups[step]) + 1} is {n}"
    cv2.rectangle(img, (0, 0), (w, int(60 * font)), (0, 0, 0), -1)
    cv2.putText(img, msg, (15, int(45 * font)), cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, (255, 255, 255), thick)
    cv2.imshow(WIN, img)


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        step = current_step()
        if step is not None:
            groups[step].append([x, y])
            print(f"{STEPS[step][0]}: [{x}, {y}]")
            redraw()


cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)  # telpa ekrane, koordinatės lieka originalaus kadro
scale = min(1280 / w, 900 / h, 1.0)
cv2.resizeWindow(WIN, int(w * scale), int(h * scale))
cv2.setMouseCallback(WIN, on_click)
redraw()

while True:
    key = cv2.waitKey(20) & 0xFF
    if key == ord("q"):
        break
    if key == ord("r"):
        groups = [[] for _ in STEPS]
        print("-- pradeta is naujo --")
        redraw()
    if key == ord("u"):
        for pts in reversed(groups):
            if pts:
                pts.pop()
                break
        redraw()
cv2.destroyAllWindows()

if current_step() is not None:
    print("\nNe visi taškai pažymėti – config.yaml tekstas neišvestas.")
else:
    line, za, zb = groups
    print("\n=== Įklijuok į config.yaml vietoje esamų line: ir zones: ===\n")
    print("line:")
    print(f"  start: {line[0]}")
    print(f"  end: {line[1]}")
    print("\nzones:")
    for name, pts in (("A", za), ("B", zb)):
        print(f"  - name: {name}")
        print(f"    polygon: {pts}")
        print("    threshold: 15")
