"""Online regime-change detection (objective 4: adaptation to non-stationarity).

Two one-sided CUSUM statistics watch for upward shifts in (a) squared standardized
returns and (b) quoted spread relative to their calm-market reference levels. The
detector outputs a stress score in [0, 1) that is fed to the policy as a state
feature, and an alarm flag that adaptive baselines can use directly.
"""
from __future__ import annotations

import math


class RegimeDetector:
    def __init__(self, ref_step_vol: float, ref_spread_ticks: float = 1.5,
                 k_vol: float = 0.5, k_spread: float = 0.25, h: float = 4.0):
        self.ref_vol = max(ref_step_vol, 1e-9)
        self.ref_spread = ref_spread_ticks
        self.k_vol, self.k_spread, self.h = k_vol, k_spread, h
        self.reset()

    def reset(self) -> None:
        self.s_vol = 0.0
        self.s_spread = 0.0
        self.ewma_var = self.ref_vol ** 2
        self.alarm = False

    def update(self, ret: float, spread_ticks: float) -> float:
        z2 = (ret / self.ref_vol) ** 2
        self.s_vol = max(0.0, self.s_vol + math.log1p(z2) - math.log1p(1.0) - self.k_vol)
        sp = math.log(max(spread_ticks, 1.0) / self.ref_spread)
        self.s_spread = max(0.0, self.s_spread + sp - self.k_spread)
        self.ewma_var = 0.8 * self.ewma_var + 0.2 * ret ** 2
        stat = max(self.s_vol, self.s_spread)
        self.alarm = stat > self.h
        return self.score

    @property
    def score(self) -> float:
        return 1.0 - math.exp(-max(self.s_vol, self.s_spread) / self.h)

    @property
    def vol_ratio(self) -> float:
        return math.sqrt(self.ewma_var) / self.ref_vol
