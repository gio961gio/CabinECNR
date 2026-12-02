import struct
from pathlib import Path
from typing import Dict

import numpy as np

from .erb_gru import ErbGruPostFilter

MAGIC = b"CECN"
FORMAT_VERSION = 1


def export_erbgru_bin(model: ErbGruPostFilter, path: Path) -> int:
    """
    Export ErbGruPostFilter to a compact little-endian binary file (.bin)
    ready for zero-dependency C++17 streaming inference.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()

    n_bands = int(model.n_bands)
    n_bins = int(model.fb_forward.shape[1])
    input_dim = 3 * n_bands
    hidden_dim = int(model.hidden_size)

    header = struct.pack(
        "<4sIIIIIf",
        MAGIC,
        FORMAT_VERSION,
        input_dim,
        hidden_dim,
        n_bands,
        n_bins,
        float(model.gain_floor),
    )

    tensor_order = [
        "fb_forward",
        "fb_inverse",
        "fc_in.weight",
        "fc_in.bias",
        "ln_in.weight",
        "ln_in.bias",
        "gru1.weight_ih_l0",
        "gru1.weight_hh_l0",
        "gru1.bias_ih_l0",
        "gru1.bias_hh_l0",
        "gru2.weight_ih_l0",
        "gru2.weight_hh_l0",
        "gru2.bias_ih_l0",
        "gru2.bias_hh_l0",
        "fc_out.weight",
        "fc_out.bias",
    ]

    with open(path, "wb") as f:
        f.write(header)
        for key in tensor_order:
            arr = np.ascontiguousarray(state[key].detach().cpu().numpy(), dtype="<f4")
            f.write(arr.tobytes())

    return path.stat().st_size


def load_erbgru_bin(path: Path) -> Dict[str, object]:
    """Load binary ERB-GRU weights exported by export_erbgru_bin()."""
    with open(path, "rb") as f:
        raw = f.read()

    header_size = struct.calcsize("<4sIIIIIf")
    magic, version, input_dim, hidden_dim, n_bands, n_bins, gain_floor = struct.unpack(
        "<4sIIIIIf", raw[:header_size]
    )
    if magic != MAGIC or version != FORMAT_VERSION:
        raise ValueError(f"Invalid ERB-GRU binary header: magic={magic!r}, version={version}")

    specs = [
        ("fb_forward", (n_bands, n_bins)),
        ("fb_inverse", (n_bins, n_bands)),
        ("fc_in.weight", (hidden_dim, input_dim)),
        ("fc_in.bias", (hidden_dim,)),
        ("ln_in.weight", (hidden_dim,)),
        ("ln_in.bias", (hidden_dim,)),
        ("gru1.weight_ih_l0", (3 * hidden_dim, hidden_dim)),
        ("gru1.weight_hh_l0", (3 * hidden_dim, hidden_dim)),
        ("gru1.bias_ih_l0", (3 * hidden_dim,)),
        ("gru1.bias_hh_l0", (3 * hidden_dim,)),
        ("gru2.weight_ih_l0", (3 * hidden_dim, hidden_dim)),
        ("gru2.weight_hh_l0", (3 * hidden_dim, hidden_dim)),
        ("gru2.bias_ih_l0", (3 * hidden_dim,)),
        ("gru2.bias_hh_l0", (3 * hidden_dim,)),
        ("fc_out.weight", (n_bands, hidden_dim)),
        ("fc_out.bias", (n_bands,)),
    ]

    weights: Dict[str, object] = {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "n_bands": n_bands,
        "n_bins": n_bins,
        "gain_floor": np.float32(gain_floor),
    }

    offset = header_size
    for name, shape in specs:
        count = int(np.prod(shape))
        nbytes = count * 4
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).reshape(shape).astype(np.float32).copy()
        weights[name] = arr
        offset += nbytes

    if offset != len(raw):
        raise ValueError(f"Unexpected trailing bytes in {path}: read {offset}, file size {len(raw)}")
    return weights


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _gru_step(
    x: np.ndarray,
    h: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    hidden_dim: int,
) -> np.ndarray:
    gx = w_ih @ x + b_ih
    gh = w_hh @ h + b_hh
    H = hidden_dim
    r = _sigmoid(gx[:H] + gh[:H])
    z = _sigmoid(gx[H : 2 * H] + gh[H : 2 * H])
    n = np.tanh(gx[2 * H :] + r * gh[2 * H :]).astype(np.float32)
    return ((1.0 - z) * n + z * h).astype(np.float32)


def run_erbgru_numpy(weights: Dict[str, object], feats: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy frame-by-frame reference matching exact C++17 streaming math.
    feats: [T, 96] float32 -> returns [T, 32] float32 ERB gains.
    """
    feats_f = np.asarray(feats, dtype=np.float32)
    T = feats_f.shape[0]
    H = int(weights["hidden_dim"])
    B = int(weights["n_bands"])
    gain_floor = np.float32(weights["gain_floor"])

    h1 = np.zeros(H, dtype=np.float32)
    h2 = np.zeros(H, dtype=np.float32)
    gains = np.empty((T, B), dtype=np.float32)

    w_in = weights["fc_in.weight"]
    b_in = weights["fc_in.bias"]
    ln_w = weights["ln_in.weight"]
    ln_b = weights["ln_in.bias"]
    g1_wih = weights["gru1.weight_ih_l0"]
    g1_whh = weights["gru1.weight_hh_l0"]
    g1_bih = weights["gru1.bias_ih_l0"]
    g1_bhh = weights["gru1.bias_hh_l0"]
    g2_wih = weights["gru2.weight_ih_l0"]
    g2_whh = weights["gru2.weight_hh_l0"]
    g2_bih = weights["gru2.bias_ih_l0"]
    g2_bhh = weights["gru2.bias_hh_l0"]
    w_out = weights["fc_out.weight"]
    b_out = weights["fc_out.bias"]

    for t in range(T):
        x = w_in @ feats_f[t] + b_in
        mean = np.mean(x, dtype=np.float32)
        var = np.mean((x - mean) ** 2, dtype=np.float32)
        x = ((x - mean) / np.sqrt(var + np.float32(1e-5))) * ln_w + ln_b
        x = (x * _sigmoid(x)).astype(np.float32)  # SiLU

        h1 = _gru_step(x, h1, g1_wih, g1_whh, g1_bih, g1_bhh, H)
        h2 = _gru_step(h1, h2, g2_wih, g2_whh, g2_bih, g2_bhh, H)

        logits = w_out @ (h2 + h1) + b_out
        raw = _sigmoid(logits)
        gains[t] = gain_floor + (np.float32(1.0) - gain_floor) * raw

    return gains
