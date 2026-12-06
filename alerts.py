"""Įspėjimo modulis (FR5, R5, R11).

Vienai zonai seka, kiek laiko užimtumas viršija slenkstį.
Įspėja, kai viršijimas trunka ilgiau nei min_duration_s, ir kartoja
įspėjimą kas repeat_every_s, kol spūstis išlieka.

Sprendžiama pagal žmonių skaičiaus MEDIANĄ per paskutines smoothing_s
sekundžių: detektorius kartais viename kadre praleidžia kelis žmones, ir be
glotninimo toks „mirktelėjimas“ nutraukdavo arba atidėdavo įspėjimą.

Spūstis = daug žmonių IR jie beveik stovi. Jei nurodytas max_speed, papildomai
tikrinama zonos žmonių judėjimo greičio mediana (kūno aukščiais per sekundę).
Taip srautas, kuris tiesiog eina per zoną, nelaikomas spūstimi.
"""

from collections import deque
from dataclasses import dataclass, field
from statistics import median


@dataclass
class ZoneAlert:
    name: str
    threshold: int
    min_duration_s: float = 1.0
    repeat_every_s: float = 5.0
    smoothing_s: float = 1.0
    max_speed: float | None = None  # kūno aukščiai per sekundę; None = greitis netikrinamas
    history: deque = field(default_factory=deque, init=False)
    speed_history: deque = field(default_factory=deque, init=False)
    smoothed: float = field(default=0.0, init=False)
    speed: float = field(default=0.0, init=False)
    above_since: float | None = field(default=None, init=False)
    last_alert_at: float | None = field(default=None, init=False)
    active: bool = field(default=False, init=False)

    def update(self, count: int, t: float, speed: float | None = None) -> str | None:
        """Grąžina įvykį: 'START', 'REPEAT', 'END' arba None.

        count – žmonių skaičius zonoje šiame kadre, t – vaizdo laikas sekundėmis,
        speed – zonos žmonių greičio mediana (kūno aukščiai/s) arba None.
        """
        self.history.append((t, count))
        while self.history and t - self.history[0][0] > self.smoothing_s:
            self.history.popleft()
        self.smoothed = median(c for _, c in self.history)

        if speed is not None:
            self.speed_history.append((t, speed))
            while self.speed_history and t - self.speed_history[0][0] > self.smoothing_s:
                self.speed_history.popleft()
            self.speed = median(v for _, v in self.speed_history)

        crowded = self.smoothed > self.threshold
        slow = self.max_speed is None or self.speed < self.max_speed
        if crowded and slow:
            if self.above_since is None:
                self.above_since = t
            if not self.active and t - self.above_since >= self.min_duration_s:
                self.active = True
                self.last_alert_at = t
                return "START"
            if self.active and t - self.last_alert_at >= self.repeat_every_s:
                self.last_alert_at = t
                return "REPEAT"
            return None

        self.above_since = None
        if self.active:
            self.active = False
            self.last_alert_at = None
            return "END"
        return None
