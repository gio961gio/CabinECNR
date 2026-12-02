"""
Training & evaluation script for Stage 2 causal ERB-GRU post-filter.
Supports Colab GPU AMP, Drive checkpoint auto-resume, binary weight export (.bin),
PyTorch <-> NumPy parity verification, and Listening Checkpoint #2 WAV generation.
"""

import argparse
import bisect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from data.automotive_mix import SCENARIO_DT, SCENARIO_FE_ST, SCENARIO_NE_ST, SCENARIO_NAMES
from dsp import SAMPLE_RATE, compute_erle_db, compute_snr_db
from model import (
    EcnrLoss,
    ErbGruPostFilter,
    extract_erb_features,
    export_erbgru_bin,
    load_erbgru_bin,
    run_erbgru_numpy,
)


class MmapShardDataset(Dataset):
    """Memory-mapped .npy shard dataset (uses minimal system RAM on Colab)."""

    def __init__(self, split_dir: Path, include_mic: bool = False) -> None:
        self.shard_dirs = sorted([p for p in Path(split_dir).iterdir() if p.is_dir() and (p / "target.npy").exists()])
        if not self.shard_dirs:
            raise RuntimeError(f"No valid shards found in {split_dir}")

        self.include_mic = include_mic
        self.arrays: List[Dict[str, np.ndarray]] = []
        self.cum_sizes: List[int] = []
        total = 0
        for sd in self.shard_dirs:
            entry = {
                "e": np.load(sd / "e.npy", mmap_mode="r"),
                "x": np.load(sd / "x.npy", mmap_mode="r"),
                "yhat": np.load(sd / "yhat.npy", mmap_mode="r"),
                "target": np.load(sd / "target.npy", mmap_mode="r"),
                "scenario": np.load(sd / "scenario.npy", mmap_mode="r"),
            }
            if include_mic and (sd / "mic.npy").exists():
                entry["mic"] = np.load(sd / "mic.npy", mmap_mode="r")
            self.arrays.append(entry)
            total += len(entry["target"])
            self.cum_sizes.append(total)

    def __len__(self) -> int:
        return self.cum_sizes[-1]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        s_idx = bisect.bisect_right(self.cum_sizes, idx)
        prev = self.cum_sizes[s_idx - 1] if s_idx > 0 else 0
        local = idx - prev
        arr = self.arrays[s_idx]
        e = torch.from_numpy(np.array(arr["e"][local], dtype=np.float32, copy=True))
        x = torch.from_numpy(np.array(arr["x"][local], dtype=np.float32, copy=True))
        yhat = torch.from_numpy(np.array(arr["yhat"][local], dtype=np.float32, copy=True))
        tgt = torch.from_numpy(np.array(arr["target"][local], dtype=np.float32, copy=True))
        scen = torch.tensor(int(arr["scenario"][local]), dtype=torch.int64)
        if self.include_mic:
            mic = torch.from_numpy(np.array(arr["mic"][local], dtype=np.float32, copy=True))
            return e, x, yhat, tgt, scen, mic
        return e, x, yhat, tgt, scen


def _amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.no_grad()
def evaluate(
    model: ErbGruPostFilter,
    criterion: EcnrLoss,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    # Accumulate power per scenario for Input vs Solo PBFDKF vs Hybrid
    stats: Dict[int, Dict[str, List[float]]] = {
        s: {"mic_pow": [], "pbf_pow": [], "hyb_pow": [], "tgt_pow": [], "err_in": [], "err_pbf": [], "err_hyb": []}
        for s in (SCENARIO_FE_ST, SCENARIO_NE_ST, SCENARIO_DT)
    }

    for batch in val_loader:
        e, x, yhat, tgt, scen, mic = [b.to(device) for b in batch]
        est, _ = model(e, x, yhat)
        loss = criterion(est, tgt)
        total_loss += float(loss.item())
        n_batches += 1

        for i in range(len(scen)):
            s = int(scen[i].item())
            if s not in stats:
                continue
            m_i = mic[i]
            e_i = e[i]
            h_i = est[i]
            t_i = tgt[i]
            stats[s]["mic_pow"].append(float(torch.mean(m_i ** 2).item()))
            stats[s]["pbf_pow"].append(float(torch.mean(e_i ** 2).item()))
            stats[s]["hyb_pow"].append(float(torch.mean(h_i ** 2).item()))
            stats[s]["tgt_pow"].append(float(torch.mean(t_i ** 2).item()))
            stats[s]["err_in"].append(float(torch.mean((m_i - t_i) ** 2).item()))
            stats[s]["err_pbf"].append(float(torch.mean((e_i - t_i) ** 2).item()))
            stats[s]["err_hyb"].append(float(torch.mean((h_i - t_i) ** 2).item()))

    metrics: Dict[str, float] = {"val_loss": total_loss / max(1, n_batches)}
    eps = 1e-12

    if stats[SCENARIO_FE_ST]["mic_pow"]:
        mp = np.mean(stats[SCENARIO_FE_ST]["mic_pow"])
        pp = np.mean(stats[SCENARIO_FE_ST]["pbf_pow"])
        hp = np.mean(stats[SCENARIO_FE_ST]["hyb_pow"])
        metrics["fest_erle_pbfdkf"] = float(10.0 * np.log10((mp + eps) / (pp + eps)))
        metrics["fest_erle_hybrid"] = float(10.0 * np.log10((mp + eps) / (hp + eps)))

    for s_id, key in [(SCENARIO_NE_ST, "nest"), (SCENARIO_DT, "dt")]:
        if stats[s_id]["tgt_pow"]:
            tp = np.mean(stats[s_id]["tgt_pow"])
            metrics[f"{key}_snr_in"] = float(10.0 * np.log10((tp + eps) / (np.mean(stats[s_id]["err_in"]) + eps)))
            metrics[f"{key}_snr_pbfdkf"] = float(10.0 * np.log10((tp + eps) / (np.mean(stats[s_id]["err_pbf"]) + eps)))
            metrics[f"{key}_snr_hybrid"] = float(10.0 * np.log10((tp + eps) / (np.mean(stats[s_id]["err_hyb"]) + eps)))

    return metrics


@torch.no_grad()
def verify_bin_parity(model: ErbGruPostFilter, bin_path: Path) -> float:
    model_cpu = model.to("cpu").eval()
    weights = load_erbgru_bin(bin_path)

    rng = np.random.default_rng(7)
    e_wav = torch.from_numpy(rng.standard_normal((1, 16000)).astype(np.float32) * 0.1)
    x_wav = torch.from_numpy(rng.standard_normal((1, 16000)).astype(np.float32) * 0.1)
    yhat_wav = torch.from_numpy(rng.standard_normal((1, 16000)).astype(np.float32) * 0.1)

    e_spec = model_cpu._stft(e_wav)
    x_spec = model_cpu._stft(x_wav)
    yhat_spec = model_cpu._stft(yhat_wav)
    feats = extract_erb_features(e_spec, x_spec, yhat_spec, model_cpu.fb_forward)
    gains_pt, _, _ = model_cpu.forward_gains(feats)
    gains_np = run_erbgru_numpy(weights, feats.squeeze(0).numpy())

    max_err = float(np.max(np.abs(gains_pt.squeeze(0).numpy() - gains_np)))
    return max_err


@torch.no_grad()
def export_week2_listening_samples(
    model: ErbGruPostFilter,
    val_ds: MmapShardDataset,
    out_dir: Path,
    cli_path: Optional[Path],
    week1_dir: Optional[Path],
) -> None:
    model = model.to("cpu").eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export 1 representative validation clip per scenario (FE-ST, NE-ST, DT)
    picked = set()
    for idx in range(len(val_ds)):
        e, x, yhat, tgt, scen, mic = val_ds[idx]
        s = int(scen.item())
        if s in (SCENARIO_FE_ST, SCENARIO_NE_ST, SCENARIO_DT) and s not in picked:
            est, _ = model(e.unsqueeze(0), x.unsqueeze(0), yhat.unsqueeze(0))
            sdir = out_dir / f"val_{SCENARIO_NAMES[s].lower().replace('-', '_')}"
            sdir.mkdir(parents=True, exist_ok=True)
            sf.write(sdir / "00_farend.wav", np.clip(x.numpy(), -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(sdir / "00_nearend_clean.wav", np.clip(tgt.numpy(), -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(sdir / "01_input.wav", np.clip(mic.numpy(), -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(sdir / "02_pbfdkf.wav", np.clip(e.numpy(), -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(sdir / "03_hybrid.wav", np.clip(est.squeeze(0).numpy(), -1, 1), SAMPLE_RATE, subtype="PCM_16")
            picked.add(s)
        if len(picked) == 3:
            break

    # 2. Export hybrid outputs on the exact Week 1 listening clips (direct Week 1 -> Week 2 A/B/C comparison)
    if cli_path is not None and cli_path.exists() and week1_dir is not None and week1_dir.exists():
        for case_dir in sorted([p for p in week1_dir.iterdir() if p.is_dir()]):
            mic_p = case_dir / "01_input.wav"
            far_p = case_dir / "00_farend.wav"
            if not (mic_p.exists() and far_p.exists()):
                continue
            mic_np, _ = sf.read(mic_p, dtype="float32")
            far_np, _ = sf.read(far_p, dtype="float32")
            with tempfile.TemporaryDirectory() as tmp:
                err_p = Path(tmp) / "err.wav"
                echo_p = Path(tmp) / "echo.wav"
                subprocess.run(
                    [str(cli_path), str(mic_p), str(far_p), str(err_p), "--algo", "pbfdkf", "--float32", "--echo-out", str(echo_p)],
                    check=True,
                    capture_output=True,
                )
                e_np, _ = sf.read(err_p, dtype="float32")
                yhat_np, _ = sf.read(echo_p, dtype="float32")

            e_t = torch.from_numpy(e_np).unsqueeze(0)
            x_t = torch.from_numpy(far_np[: len(e_np)]).unsqueeze(0)
            yh_t = torch.from_numpy(yhat_np).unsqueeze(0)
            est_t, _ = model(e_t, x_t, yh_t)
            hyb_np = est_t.squeeze(0).numpy()

            c_out = out_dir / case_dir.name
            c_out.mkdir(parents=True, exist_ok=True)
            sf.write(c_out / "00_farend.wav", np.clip(far_np, -1, 1), SAMPLE_RATE, subtype="PCM_16")
            if (case_dir / "00_nearend_clean.wav").exists():
                ne_np, _ = sf.read(case_dir / "00_nearend_clean.wav", dtype="float32")
                sf.write(c_out / "00_nearend_clean.wav", np.clip(ne_np, -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(c_out / "01_input.wav", np.clip(mic_np, -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(c_out / "02_pbfdkf.wav", np.clip(e_np, -1, 1), SAMPLE_RATE, subtype="PCM_16")
            sf.write(c_out / "03_hybrid.wav", np.clip(hyb_np, -1, 1), SAMPLE_RATE, subtype="PCM_16")

            if case_dir.name == "case1_single_talk_linear":
                print(
                    f"[Week1->{case_dir.name}] ERLE(2-9s): PBFDKF={compute_erle_db(mic_np[2*SAMPLE_RATE:], e_np[2*SAMPLE_RATE:]):.2f} dB"
                    f" -> Hybrid={compute_erle_db(mic_np[2*SAMPLE_RATE:], hyb_np[2*SAMPLE_RATE:]):.2f} dB"
                )
            elif (case_dir / "00_nearend_clean.wav").exists():
                ne_np, _ = sf.read(case_dir / "00_nearend_clean.wav", dtype="float32")
                print(
                    f"[Week1->{case_dir.name}] SNR(2-9s): Input={compute_snr_db(ne_np[2*SAMPLE_RATE:], mic_np[2*SAMPLE_RATE:]):.2f}"
                    f" -> PBFDKF={compute_snr_db(ne_np[2*SAMPLE_RATE:], e_np[2*SAMPLE_RATE:]):.2f}"
                    f" -> Hybrid={compute_snr_db(ne_np[2*SAMPLE_RATE:], hyb_np[2*SAMPLE_RATE:]):.2f} dB"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 causal ERB-GRU post-filter.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--samples-out", type=Path, default=None)
    parser.add_argument("--cli-path", type=Path, default=ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe")
    parser.add_argument("--week1-dir", type=Path, default=ROOT / "samples" / "week1_pbfdaf")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--gain-floor-db", type=float, default=-35.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device={device}, AMP dtype={_amp_dtype(device)}")

    train_ds = MmapShardDataset(args.data_dir / "train", include_mic=False)
    val_ds = MmapShardDataset(args.data_dir / "val", include_mic=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ErbGruPostFilter(gain_floor_db=args.gain_floor_db).to(device)
    print(f"ErbGruPostFilter parameters: {model.count_parameters():,}")
    criterion = EcnrLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    amp_dtype = _amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = args.checkpoint_dir / "last.pt"
    best_ckpt = args.checkpoint_dir / "best.pt"
    history_path = args.checkpoint_dir / "history.json"

    start_epoch = 0
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"Resumed from {last_ckpt} at epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0

        for e, x, yhat, tgt, _ in train_loader:
            e = e.to(device, non_blocking=True)
            x = x.to(device, non_blocking=True)
            yhat = yhat.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    est, _ = model(e, x, yhat)
                    loss = criterion(est, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                est, _ = model(e, x, yhat)
                loss = criterion(est, tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            tr_loss_sum += float(loss.item())
            n_tr += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, n_tr)
        val_metrics = evaluate(model, criterion, val_loader, device)
        row = {"epoch": float(epoch + 1), "train_loss": tr_loss, **val_metrics}
        history.append(row)

        val_loss = val_metrics["val_loss"]
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | tr_loss={tr_loss:.4f} val_loss={val_loss:.4f}"
            f" | FE-ST ERLE: {val_metrics.get('fest_erle_pbfdkf', 0):.1f}->{val_metrics.get('fest_erle_hybrid', 0):.1f} dB"
            f" | DT SNR: {val_metrics.get('dt_snr_in', 0):.1f}->{val_metrics.get('dt_snr_pbfdkf', 0):.1f}->{val_metrics.get('dt_snr_hybrid', 0):.1f} dB"
        )

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": min(best_val_loss, val_loss),
            "history": history,
        }
        torch.save(payload, last_ckpt)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(payload, best_ckpt)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Load best checkpoint for final export & sample generation
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(best_state["model"])

    bin_path = args.checkpoint_dir / "cabin_ecnr_erbgru.bin"
    nbytes = export_erbgru_bin(model, bin_path)
    parity_err = verify_bin_parity(model, bin_path)
    print(f"Exported {bin_path} ({nbytes / 1024.0:.1f} KB) | PyTorch <-> NumPy max_abs_err={parity_err:.3e}")
    assert parity_err < 1e-5, f"Binary export parity exceeded 1e-5: {parity_err}"

    if args.samples_out is not None:
        export_week2_listening_samples(model, val_ds, args.samples_out, args.cli_path, args.week1_dir)


if __name__ == "__main__":
    main()
