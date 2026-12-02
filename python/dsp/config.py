from dataclasses import dataclass

SAMPLE_RATE: int = 16000
HOP_SIZE: int = 128        # 8.0 ms
FFT_SIZE: int = 256        # 16.0 ms
NUM_BINS: int = FFT_SIZE // 2 + 1  # 129
NUM_PARTITIONS: int = 16   # 128.0 ms echo tail


@dataclass
class PbfdafConfig:
    mu: float = 1.2
    psd_alpha: float = 0.85
    energy_alpha: float = 0.85
    delta: float = 1e-6
    x_energy_thresh: float = 1e-6
    copy_ratio: float = 0.65
    copy_mic_ratio: float = 0.85
    copy_hold_blocks: int = 8
    reset_ratio: float = 1.5
    reset_mic_ratio: float = 1.05
    reset_hold_blocks: int = 6
    leakage: float = 0.9999
    dt_bin_gamma: float = 24.0


@dataclass
class PbfdkfConfig:
    num_partitions: int = NUM_PARTITIONS
    state_transition: float = 0.999
    p_init: float = 0.5
    p_min: float = 1e-6
    q_min: float = 1e-4
    s_alpha: float = 0.5
    obs_scale: float = 1.0
    pre_emph: float = 0.85
    energy_alpha: float = 0.85
    delta: float = 1e-6
    x_energy_thresh: float = 1e-6
    copy_ratio: float = 0.70
    copy_mic_ratio: float = 0.85
    copy_hold_blocks: int = 5
    reset_ratio: float = 1.5
    reset_mic_ratio: float = 1.05
    reset_hold_blocks: int = 6
    epc_fg_mic_ratio: float = 1.05
    epc_bg_mic_ratio: float = 0.95
    epc_hold_blocks: int = 6
    epc_p_boost: float = 0.25
