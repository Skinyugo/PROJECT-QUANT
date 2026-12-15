"""Configuration objects for the market simulator, the execution task and training.

All monetary quantities are in dollars, all sizes in shares, all times in minutes
unless the name says otherwise. Defaults are calibrated to a liquid large-cap
U.S. equity (~$100 price, 5M shares ADV, 1 cent tick).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace, fields
from typing import Dict, Tuple
import yaml


# ---------------------------------------------------------------------------
# Venues
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VenueSpec:
    name: str
    kind: str                 # "lit" or "dark"
    maker_fee: float          # $/share paid when providing liquidity (negative = rebate)
    taker_fee: float          # $/share paid when removing liquidity (negative = rebate)
    latency_ms: float         # one-way latency from the router (co-located)
    volume_share: float       # share of lit (or dark) traded volume on this venue
    depth_share: float = 0.0  # share of displayed lit depth (queue length) on this venue
    fill_prob: float = 0.0    # dark only: chance that contra liquidity is present in a step
    informed_prob: float = 0.0  # dark only: chance that a fill is against informed flow


DEFAULT_VENUES: Tuple[VenueSpec, ...] = (
    # Lit venues share the NBBO but differ in fees, queue length and latency.
    VenueSpec("NYSE", "lit", maker_fee=-0.0020, taker_fee=0.0030, latency_ms=1.2,
              volume_share=0.35, depth_share=0.40),
    VenueSpec("NASDAQ", "lit", maker_fee=-0.0029, taker_fee=0.0030, latency_ms=1.0,
              volume_share=0.42, depth_share=0.45),
    # Inverted (taker-rebate) venue: short queue, passive orders fill sooner, takers paid.
    VenueSpec("CBOE", "lit", maker_fee=0.0018, taker_fee=-0.0005, latency_ms=1.6,
              volume_share=0.23, depth_share=0.15),
    # Broker crossing network: fills often but trades against informed flow more often.
    VenueSpec("DARK_A", "dark", maker_fee=0.0010, taker_fee=0.0010, latency_ms=2.0,
              volume_share=0.60, fill_prob=0.60, informed_prob=0.35),
    # Block / conditional venue: fills rarely, low adverse selection.
    VenueSpec("DARK_B", "dark", maker_fee=0.0015, taker_fee=0.0015, latency_ms=3.0,
              volume_share=0.40, fill_prob=0.25, informed_prob=0.08),
)


# ---------------------------------------------------------------------------
# Market regimes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeParams:
    name: str
    daily_vol: float            # daily return volatility
    spread_ticks: float         # mean quoted spread in ticks
    depth_frac: float           # total touch depth across lit venues as a fraction of step volume
    volume_mult: float          # traded volume relative to normal
    hawkes_branching: float     # self-excitation of order flow (0 = Poisson-like)
    imbalance_persistence: float  # AR(1) coefficient of the latent order-book imbalance
    imbalance_signal: float     # how much imbalance predicts the next return (corr.)
    jump_prob: float            # per-step probability of a price jump
    jump_size: float            # jump size in units of step volatility
    dark_fill_mult: float       # multiplier on dark-pool fill probability
    informed_mult: float        # multiplier on dark adverse selection
    resilience: float           # fraction of depleted depth restored per step
    fade_mult: float            # multiplier on latency-induced quote fading


REGIMES: Dict[str, RegimeParams] = {
    "calm": RegimeParams("calm", 0.009, 1.2, 0.14, 0.85, 0.20, 0.85, 0.30, 0.002, 3.0,
                         1.10, 0.80, 0.55, 0.8),
    "normal": RegimeParams("normal", 0.014, 1.5, 0.11, 1.00, 0.35, 0.80, 0.27, 0.005, 3.0,
                           1.00, 1.00, 0.45, 1.0),
    "volatile": RegimeParams("volatile", 0.024, 2.2, 0.08, 1.35, 0.50, 0.75, 0.22, 0.010, 3.5,
                             0.85, 1.25, 0.35, 1.4),
    "stressed": RegimeParams("stressed", 0.045, 4.0, 0.05, 1.90, 0.65, 0.70, 0.18, 0.025, 4.0,
                             0.60, 1.60, 0.22, 2.0),
    "meme": RegimeParams("meme", 0.060, 3.0, 0.06, 3.00, 0.75, 0.65, 0.15, 0.030, 4.5,
                         0.70, 1.80, 0.25, 2.2),
    # Out-of-distribution stress test: outside every range seen in training.
    "flash": RegimeParams("flash", 0.080, 6.0, 0.03, 2.50, 0.85, 0.60, 0.10, 0.050, 5.0,
                          0.40, 2.20, 0.12, 3.0),
}


# ---------------------------------------------------------------------------
# Market microstructure
# ---------------------------------------------------------------------------
@dataclass
class MarketConfig:
    price0: float = 100.0
    tick: float = 0.01
    adv: float = 5_000_000.0            # average daily volume (shares)
    session_minutes: float = 390.0
    dark_volume_frac: float = 0.15      # fraction of volume executed in dark pools
    n_levels: int = 10                  # visible price levels per lit venue
    level_depth_growth: float = 0.30    # depth at level k = touch * (1 + growth * k)

    # Impact model ------------------------------------------------------
    impact_feedback: bool = True        # False = price-taker simulator (ablation)
    perm_eta: float = 0.35              # square-root permanent impact, units of daily vol
    transient_gamma: float = 0.60       # transient impact per unit participation, units of step vol
    transient_decay: float = 0.55       # fraction of transient impact surviving one step
    passive_impact_weight: float = 0.4  # information leakage of passive fills vs aggressive
    dark_impact_weight: float = 0.2     # information leakage of dark fills vs aggressive

    # Strategic response of other participants ----------------------------
    strategic_strength: float = 0.8     # drift per unit of excess detected participation
    detection_threshold: float = 0.15   # participation rate others start to notice
    detection_memory: float = 0.7       # EWMA memory of the participation detector

    # Latency ------------------------------------------------------------
    fade_rate_per_ms: float = 0.08      # hazard of a quote fading per ms of latency
    fade_depth_frac: float = 0.5        # share of touch depth withdrawn when a quote fades
    cross_venue_fade_per_ms: float = 0.12  # extra fade hazard per ms of latency gap when spraying

    # Adverse selection in dark pools -----------------------------------
    informed_move: float = 0.8          # adverse mid move after an informed fill, units of step vol

    regime_switch_prob: float = 0.01    # per-step probability of switching regime intra-episode


# ---------------------------------------------------------------------------
# Execution task (episode generator)
# ---------------------------------------------------------------------------
@dataclass
class TaskConfig:
    n_steps: int = 30                         # decision steps per parent order
    pct_adv_range: Tuple[float, float] = (0.01, 0.20)
    horizon_range: Tuple[float, float] = (5.0, 240.0)
    max_participation: float = 0.35           # reject orders needing more than this share of volume
    size_multipliers: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    unfilled_penalty_bps: float = 100.0       # opportunity-cost penalty per unfilled share
    domain_randomization: float = 0.25        # log-normal sd applied to regime parameters
    risk_aversion: float = 0.0                # optional mean-variance penalty in the reward


# ---------------------------------------------------------------------------
# PPO training
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    seed: int = 7
    iterations: int = 400
    episodes_per_iter: int = 64
    epochs: int = 4
    minibatch_episodes: int = 16
    lr: float = 7e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    entropy_final: float = 0.001
    smooth_coef: float = 0.05                 # policy-smoothness (robustness) regularizer
    smooth_noise: float = 0.05
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1                 # rewards are in bps; scale for the critic
    hidden: int = 128
    eval_every: int = 25
    train_period: Tuple[str, str] = ("2018-01-01", "2021-12-31")
    val_period: Tuple[str, str] = ("2022-01-01", "2022-06-30")
    test_period: Tuple[str, str] = ("2022-07-01", "2023-12-31")


@dataclass
class Config:
    market: MarketConfig = field(default_factory=MarketConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        cfg = cls()
        if path:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            cfg = _merge(cfg, data)
        if overrides:
            cfg = _merge(cfg, overrides)
        return cfg


def _merge(cfg: Config, data: dict) -> Config:
    parts = {}
    for section in ("market", "task", "train"):
        obj = getattr(cfg, section)
        upd = data.get(section, {}) or {}
        valid = {f.name for f in fields(obj)}
        unknown = set(upd) - valid
        if unknown:
            raise KeyError(f"Unknown {section} keys: {sorted(unknown)}")
        upd = {k: tuple(v) if isinstance(v, list) else v for k, v in upd.items()}
        parts[section] = replace(obj, **upd)
    return Config(**parts)
