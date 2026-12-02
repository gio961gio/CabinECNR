import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dsp import HOP_SIZE, SAMPLE_RATE, TwoPathPBFDKF
from dsp.config import PbfdkfConfig
from model import DeepFilterEcnr, ErbGruPostFilter


def _ensure_cpp_bins() -> tuple[Path, Path]:
    cli_hyb = ROOT / "cpp" / "build" / "cabin_ecnr.exe"
    cli_s1 = ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe"
    if not cli_hyb.exists() or not cli_s1.exists():
        subprocess.run(["mingw32-make", "-C", str(ROOT / "cpp")], check=True)
    assert cli_hyb.exists() and cli_s1.exists()
    return cli_hyb, cli_s1


@pytest.mark.parametrize(
    "folder_name",
    ["val_fe_st", "val_ne_st", "val_dt", "case3_nonlinear_and_car_noise"],
)
def test_python_cpp_end2end_parity(tmp_path: Path, folder_name: str) -> None:
    best_pt = ROOT / "weights" / "best.pt"
    bin_path = ROOT / "weights" / "cabin_ecnr_erbgru.bin"
    sample_dir = ROOT / "samples" / "week2_hybrid" / folder_name
    if not (best_pt.exists() and bin_path.exists() and sample_dir.exists()):
        pytest.skip("Trained weights or week2_hybrid samples not present")

    cli_hyb, _ = _ensure_cpp_bins()
    mic_wav = sample_dir / "01_input.wav"
    far_wav = sample_dir / "00_farend.wav"
    mic_np, sr_m = sf.read(mic_wav, dtype="float32")
    far_np, sr_f = sf.read(far_wav, dtype="float32")
    assert sr_m == SAMPLE_RATE and sr_f == SAMPLE_RATE

    # 1. C++ end-to-end streaming inference (writes aligned float32 output)
    out_cpp_wav = tmp_path / "out_cpp.wav"
    s1_cpp_wav = tmp_path / "s1_cpp.wav"
    subprocess.run(
        [
            str(cli_hyb),
            str(mic_wav),
            str(far_wav),
            str(out_cpp_wav),
            "--weights",
            str(bin_path),
            "--float32",
            "--stage1-out",
            str(s1_cpp_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out_cpp, _ = sf.read(out_cpp_wav, dtype="float32")
    s1_cpp, _ = sf.read(s1_cpp_wav, dtype="float32")

    # 2. Python reference: Stage 1 TwoPathPBFDKF + Stage 2 PyTorch ErbGruPostFilter
    py_s1 = TwoPathPBFDKF()
    e_py, yhat_py = py_s1.process(mic_np, far_np, return_echo_est=True)
    assert float(np.max(np.abs(e_py - s1_cpp))) < 1e-5

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model = ErbGruPostFilter()
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.no_grad():
        est_pt, _ = model(
            torch.from_numpy(e_py).unsqueeze(0),
            torch.from_numpy(far_np[: len(e_py)]).unsqueeze(0),
            torch.from_numpy(yhat_py).unsqueeze(0),
        )
    out_pt = est_pt.squeeze(0).numpy()

    # Compare all interior streaming samples (excluding the final 1-block OLA flush edge)
    interior_err = float(np.max(np.abs(out_pt[:-HOP_SIZE] - out_cpp[:-HOP_SIZE])))
    full_err = float(np.max(np.abs(out_pt - out_cpp)))
    print(f"\n[{folder_name}] interior_max_abs_err={interior_err:.3e}, full_max_abs_err={full_err:.3e}")
    assert interior_err < 1e-4, f"{folder_name}: end-to-end parity exceeded 1e-4 ({interior_err})"


@pytest.mark.parametrize(
    "folder_name",
    ["val_fe_st", "val_ne_st", "val_dt", "case3_nonlinear_and_car_noise"],
)
def test_python_cpp_end2end_parity_v2(tmp_path: Path, folder_name: str) -> None:
    best_pt = ROOT / "weights" / "best_v2.pt"
    bin_path = ROOT / "weights" / "cabin_ecnr_v2_df.bin"
    sample_dir = ROOT / "samples" / "week2_hybrid" / folder_name
    if not (best_pt.exists() and bin_path.exists() and sample_dir.exists()):
        pytest.skip("Trained v2 weights or week2_hybrid samples not present")

    cli_hyb, _ = _ensure_cpp_bins()
    mic_wav = sample_dir / "01_input.wav"
    far_wav = sample_dir / "00_farend.wav"
    mic_np, sr_m = sf.read(mic_wav, dtype="float32")
    far_np, sr_f = sf.read(far_wav, dtype="float32")
    assert sr_m == SAMPLE_RATE and sr_f == SAMPLE_RATE

    out_cpp_wav = tmp_path / "out_v2_cpp.wav"
    s1_cpp_wav = tmp_path / "s1_v2_cpp.wav"
    subprocess.run(
        [
            str(cli_hyb),
            str(mic_wav),
            str(far_wav),
            str(out_cpp_wav),
            "--weights",
            str(bin_path),
            "--float32",
            "--stage1-out",
            str(s1_cpp_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out_cpp, _ = sf.read(out_cpp_wav, dtype="float32")
    s1_cpp, _ = sf.read(s1_cpp_wav, dtype="float32")

    py_s1 = TwoPathPBFDKF(PbfdkfConfig(num_partitions=32))
    e_py, yhat_py = py_s1.process(mic_np, far_np, return_echo_est=True)
    assert float(np.max(np.abs(e_py - s1_cpp))) < 1e-5

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model = DeepFilterEcnr()
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.no_grad():
        est_pt, _ = model(
            torch.from_numpy(e_py).unsqueeze(0),
            torch.from_numpy(far_np[: len(e_py)]).unsqueeze(0),
            torch.from_numpy(yhat_py).unsqueeze(0),
        )
    out_pt = est_pt.squeeze(0).numpy()

    interior_err = float(np.max(np.abs(out_pt[:-HOP_SIZE] - out_cpp[:-HOP_SIZE])))
    full_err = float(np.max(np.abs(out_pt - out_cpp)))
    print(f"\n[v2 {folder_name}] interior_max_abs_err={interior_err:.3e}, full_max_abs_err={full_err:.3e}")
    assert interior_err < 1e-4, f"v2 {folder_name}: end-to-end parity exceeded 1e-4 ({interior_err})"
