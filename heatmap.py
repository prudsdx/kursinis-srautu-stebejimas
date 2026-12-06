"""Judėjimo intensyvumo šilumos žemėlapis (FR4, R4).

Kaupiamas ne žmonių buvimas, o jų JUDĖJIMAS: kiekvienam sekamam žmogui
(pagal ByteTrack ID) piešiama atkarpa nuo jo kojų taško ankstesniame kadre
iki dabartinio. Stovintis žmogus beveik nieko neprideda, o kiekvienas
praėjimas palieka pėdsaką. Taip žemėlapis parodo, kur žmonės vaikšto
dažniausiai, o ne kur kas nors ilgai stovėjo.

Kaupiama 4 kartus mažesnėje matricoje, todėl tai trunka <1 ms kadrui.
"""

import cv2
import numpy as np


class LightHeatmap:
    def __init__(self, width: int, height: int, scale: int = 4, radius: int = 25,
                 min_move_px: float = 2.0, max_jump_px: float = 150.0):
        self.scale = scale
        self.thickness = max(1, radius // scale)
        self.min_move = min_move_px / scale
        self.max_jump = max_jump_px / scale
        self.acc = np.zeros((height // scale + 1, width // scale + 1), dtype=np.float32)
        self.prev = {}  # sekimo ID -> ankstesnis kojų taškas (sumažintose koordinatėse)
        self._cache = None  # (inv_alpha, premultiplied color) operatoriaus langui
        self._calls = 0

    def add(self, xyxy: np.ndarray, tracker_ids) -> None:
        """Prideda šio kadro judėjimo atkarpas."""
        if tracker_ids is None or len(xyxy) == 0:
            return
        frame_mask = np.zeros_like(self.acc)
        current = {}
        for box, tid in zip(xyxy, tracker_ids):
            pt = (float((box[0] + box[2]) / 2 / self.scale), float(box[3] / self.scale))
            current[int(tid)] = pt
            prev = self.prev.get(int(tid))
            if prev is None:
                continue
            dist = np.hypot(pt[0] - prev[0], pt[1] - prev[1])
            if self.min_move <= dist <= self.max_jump:
                cv2.line(frame_mask, (int(prev[0]), int(prev[1])), (int(pt[0]), int(pt[1])),
                         1.0, self.thickness)
        self.acc += frame_mask  # vienas žmogus per kadrą prideda daugiausia 1 kiekvienoje vietoje
        self.prev = current

    def _rank_map(self):
        heat = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=self.thickness)
        if heat.max() <= 0:
            return None
        walked = heat > heat.max() * 0.02
        values = np.sort(heat[walked])
        rank = np.zeros_like(heat)
        rank[walked] = np.searchsorted(values, heat[walked]) / len(values)
        return rank

    def render(self, background: np.ndarray, opacity: float = 0.6) -> np.ndarray:
        """Grąžina fono vaizdą su uždėtu šilumos žemėlapiu (galutiniam paveikslui).

        Spalva rodo SANTYKINĮ intensyvumą: kiekvienos vietos procentilį tarp
        visų vietų, kuriomis kas nors ėjo. Raudona – 10 % dažniausiai naudojamų
        vietų, mėlyna – rečiausiai naudojamos. Taip skirtumai matomi net tada,
        kai žmonės eina beveik visu perėjos pločiu.
        """
        rank = self._rank_map()
        if rank is None:
            return background.copy()
        rank = cv2.resize(rank, (background.shape[1], background.shape[0]))
        color = cv2.applyColorMap((rank * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = (opacity * (0.25 + 0.75 * rank) * (rank > 0))[..., None]
        return (background * (1 - alpha) + color * alpha).astype(np.uint8)

    def overlay(self, frame: np.ndarray, opacity: float = 0.3, refresh_every: int = 15) -> np.ndarray:
        """Greitas uždėjimas operatoriaus langui: spalvos perskaičiuojamos kas
        refresh_every kadrų, o kiekvienam kadrui tik sumaišoma (uint8 operacijos)."""
        if self._cache is None or self._calls % refresh_every == 0:
            rank = self._rank_map()
            if rank is not None:
                rank = cv2.resize(rank, (frame.shape[1], frame.shape[0]))
                color = cv2.applyColorMap((rank * 255).astype(np.uint8), cv2.COLORMAP_JET)
                alpha = opacity * (0.25 + 0.75 * rank) * (rank > 0)
                alpha3 = cv2.merge([alpha, alpha, alpha])
                inv = ((1 - alpha3) * 255).astype(np.uint8)
                pre = (color * alpha3).astype(np.uint8)
                self._cache = (inv, pre)
        self._calls += 1
        if self._cache is None:
            return frame.copy()
        inv, pre = self._cache
        return cv2.add(cv2.multiply(frame, inv, scale=1 / 255), pre)

    def save(self, path) -> None:
        """Išsaugo sukauptus skaičius (be vaizdo), kad žemėlapį būtų galima perpiešti."""
        np.save(path, self.acc)
