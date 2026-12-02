import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .deep_filter_ecnr import DeepFilterEcnr
from .export_bin import MAGIC, _gru_step, _sigmoid

FORMAT_VERSION_V2: int = 2
HEADER_FMT_V2: str = "<4sIIIIIIIf"


def export_deepfilter_bin(model: DeepFilterEcnr, path: Path) -> int:
    """
    Export DeepFilterEcnr (v2) to a compact little-endian binary file (.bin)
    ready for zero-dependency C++17 streaming inference.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()

    input_dim = int(model.input_dim)
    hidden_dim = int(model.hidden_size)
    n_bands = int(model.n_bands)
    n_bins = int(model.fb_forward.shape[1])
    df_bins = int(model.df_bins)
    df_order = int(model.df_order)

    header = struct.pack(
        HEADER_FMT_V2,
        MAGIC,
        FORMAT_VERSION_V2,
        input_dim,
        hidden_dim,
        n_bands,
        n_bins,
        df_bins,
        df_order,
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
        "fc_erb.weight",
        "fc_erb.bias",
        "fc_df.weight",
        "fc_df.bias",
    ]

    with open(path, "wb") as f:
        f.write(header)
        for key in tensor_order:
            arr = np.ascontiguousarray(state[key].detach().cpu().numpy(), dtype="<f4")
            f.write(arr.tobytes())

    return path.stat().st_size


def load_deepfilter_bin(path: Path) -> Dict[str, object]:
    """Load binary DeepFilterEcnr (v2) weights exported by export_deepfilter_bin()."""
    with open(path, "rb") as f:
        raw = f.read()

    header_size = struct.calcsize(HEADER_FMT_V2)
    magic, version, input_dim, hidden_dim, n_bands, n_bins, df_bins, df_order, gain_floor = struct.unpack(
        HEADER_FMT_V2, raw[:header_size]
    )
    if magic != MAGIC or version != FORMAT_VERSION_V2:
        raise ValueError(f"Invalid DeepFilterEcnr binary header: magic={magic!r}, version={version}")

    df_out_dim = df_bins * (df_order + 1) * 2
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
        ("fc_erb.weight", (n_bands, hidden_dim)),
        ("fc_erb.bias", (n_bands,)),
        ("fc_df.weight", (df_out_dim, hidden_dim)),
        ("fc_df.bias", (df_out_dim,)),
    ]

    weights: Dict[str, object] = {
        "version": version,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "n_bands": n_bands,
        "n_bins": n_bins,
        "df_bins": df_bins,
        "df_order": df_order,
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


def run_deepfilter_numpy(
    weights: Dict[str, object], feats: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy frame-by-frame reference matching exact streaming math of DeepFilterEcnr v2.
    feats: [T, 224] float32 -> returns (gains_erb [T, 32], dw_e [T, 64, 3, 2], w_y [T, 64, 2]).
    """
    feats_f = np.asarray(feats, dtype=np.float32)
    T = feats_f.shape[0]
    H = int(weights["hidden_dim"])
    B = int(weights["n_bands"])
    df_bins = int(weights["df_bins"])
    df_order = int(weights["df_order"])
    gain_floor = np.float32(weights["gain_floor"])

    h1 = np.zeros(H, dtype=np.float32)
    h2 = np.zeros(H, dtype=np.float32)
    gains = np.empty((T, B), dtype=np.float32)
    dw_e = np.empty((T, df_bins, df_order, 2), dtype=np.float32)
    w_y = np.empty((T, df_bins, 2), dtype=np.float32)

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
    w_erb = weights["fc_erb.weight"]
    b_erb = weights["fc_erb.bias"]
    w_df = weights["fc_df.weight"]
    b_df = weights["fc_df.bias"]

    split_e = df_bins * df_order * 2

    for t in range(T):
        x = w_in @ feats_f[t] + b_in
        mean = np.mean(x, dtype=np.float32)
        var = np.mean((x - mean) ** 2, dtype=np.float32)
        x = ((x - mean) / np.sqrt(var + np.float32(1e-5))) * ln_w + ln_b
        x = (x * _sigmoid(x)).astype(np.float32)

        h1 = _gru_step(x, h1, g1_wih, g1_whh, g1_bih, g1_bhh, H)
        h2 = _gru_step(h1, h2, g2_wih, g2_whh, g2_bih, g2_bhh, H)
        h = (h1 + h2).astype(np.float32)

        logits_erb = w_erb @ h + b_erb
        gains[t] = gain_floor + (np.float32(1.0) - gain_floor) * _sigmoid(logits_erb)

        df_raw = w_df @ h + b_df
        dw_e[t] = (np.float32(1.5) * np.tanh(df_raw[:split_e])).reshape(df_bins, df_order, 2).astype(np.float32)
        w_y[t] = (np.float32(1.0) * np.tanh(df_raw[split_e:])).reshape(df_bins, 2).astype(np.float32)

    return gains, dw_e, w_y
