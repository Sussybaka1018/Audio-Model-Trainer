"""MiniAudioFM training, checkpointing, preview generation, and inference engines.

All heavy work here runs in background threads launched by app.py. Progress is reported
through a thread-safe ``emit(event_dict)`` callback; the Tkinter main thread consumes events.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
import shutil
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (
    AudioClipDataset,
    DatasetError,
    MelConfig,
    MIN_DB,
    denormalize_logmel,
    griffin_lim_from_logmel,
    normalize_logmel,
    save_audio_preview_png,
    save_wav,
)
from model import (
    ModelConfig,
    RectifiedFlowUNet,
    make_model_config,
    rectified_flow_loss,
    sample_rectified_flow,
)

APP_VERSION = "1.0.0"
CHECKPOINT_FORMAT = "miniaudiofm-checkpoint-v1"
NORM_CLIP = 6.0


class TrainingError(RuntimeError):
    """User-facing training/generation error with an actionable fix."""


class CheckpointError(RuntimeError):
    """Invalid or incompatible .pt checkpoint."""


# ---------------------------------------------------------------------------
# Request dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrainingRequest:
    folder: str
    mel_config: MelConfig
    overlap: float = 0.0
    epochs: int = 20
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    warmup_steps: int = 50
    precision: str = "auto"
    preset: str = "Tiny"
    checkpoint_every: int = 5
    preview_every: int = 2
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    preview_dir: str = "previews"
    resume_checkpoint: Optional[str] = None
    preview_gl_iters: int = 32
    preview_steps: int = 16
    cache_mb: int = 384


# ---------------------------------------------------------------------------
# Device / precision helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_device_info() -> Dict:
    info = {"cuda": False, "name": "CPU", "memory_gb": 0.0, "bf16": False, "error": ""}
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda"] = True
            info["name"] = props.name
            info["memory_gb"] = float(props.total_memory) / (1024.0 ** 3)
            try:
                info["bf16"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                info["bf16"] = False
    except Exception as exc:
        info["error"] = str(exc)
    return info


def device_banner() -> Tuple[bool, str]:
    info = get_device_info()
    if info["cuda"]:
        bf = "yes" if info["bf16"] else "no"
        return True, f"CUDA ready  |  {info['name']}  |  {info['memory_gb']:.1f} GB VRAM  |  bf16: {bf}"
    msg = "CUDA unavailable - CPU fallback (training will be slow)"
    if info.get("error"):
        msg += f" [{info['error']}]"
    return False, msg


@dataclass
class RuntimeConfig:
    device: torch.device
    amp_dtype: Optional[torch.dtype]
    scaler_enabled: bool
    label: str
    warning: str = ""


def resolve_runtime(precision: str) -> RuntimeConfig:
    precision = str(precision).lower()
    if precision not in ("auto", "bf16", "fp16", "fp32"):
        raise TrainingError(
            f"Unknown precision '{precision}'. Fix: choose auto, bf16, fp16, or fp32."
        )
    warning = ""
    if not torch.cuda.is_available():
        if precision != "fp32":
            warning = (
                "CUDA is not available, so mixed precision was disabled and training will run on CPU "
                "(very slow for audio models). Fix: check your NVIDIA driver and confirm that your "
                "existing CUDA PyTorch install reports torch.cuda.is_available() == True."
            )
        return RuntimeConfig(torch.device("cpu"), None, False, "fp32 (CPU)", warning)

    device = torch.device("cuda")
    info = get_device_info()
    if precision == "auto":
        if info["bf16"]:
            return RuntimeConfig(device, torch.bfloat16, False, "bf16 autocast (CUDA)")
        return RuntimeConfig(device, torch.float16, True, "fp16 autocast + GradScaler (CUDA)")
    if precision == "bf16":
        if info["bf16"]:
            return RuntimeConfig(device, torch.bfloat16, False, "bf16 autocast (CUDA)")
        warning = "This GPU does not support bf16; falling back to fp16 autocast with GradScaler."
        return RuntimeConfig(device, torch.float16, True, "fp16 autocast + GradScaler (CUDA)", warning)
    if precision == "fp16":
        return RuntimeConfig(device, torch.float16, True, "fp16 autocast + GradScaler (CUDA)")
    return RuntimeConfig(device, None, False, "fp32 (CUDA)")


def _autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is None:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.autocast(dtype=amp_dtype, enabled=device.type == "cuda")


def _make_grad_scaler(enabled: bool):
    if not enabled:
        try:
            return torch.amp.GradScaler("cuda", enabled=False)
        except Exception:
            return torch.cuda.amp.GradScaler(enabled=False)
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _is_oom(exc: BaseException) -> bool:
    if exc.__class__.__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError"):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text or "alloc" in text and "cuda" in text and "memory" in text


def _oom_fix_message(exc: BaseException, context: str, batch_size: int = 1, grad_accum: int = 1,
                     clip_seconds: float = 2.0) -> str:
    new_batch = max(1, batch_size // 2)
    new_accum = max(1, grad_accum * 2) if batch_size > 1 else grad_accum
    if context == "generation":
        fix = (
            "Fix: close other GPU applications, lower ODE sampling steps, or use a checkpoint with a "
            "smaller model preset. Generation always uses a batch of 1, so VRAM is likely held by "
            "another program."
        )
    else:
        fix = (
            f"Fix: lower Batch size from {batch_size} to {new_batch}, raise Gradient accumulation from "
            f"{grad_accum} to {new_accum} (keeps the effective batch size similar), choose Precision "
            f"bf16, pick the Tiny preset, or lower Clip duration"
            + (" from 8s to 4s or 2s." if clip_seconds >= 8 else " if 8s is selected.")
            + " Close other GPU applications, then resume from checkpoints/latest.pt."
        )
    return f"CUDA ran out of VRAM during {context}. {fix} Details: {exc}"


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def load_checkpoint(path: Path | str) -> Dict:
    p = Path(path)
    if not p.exists():
        raise CheckpointError(
            f"Checkpoint not found: {p}\n"
            "Fix: choose an existing .pt file (or train one in the Training tab, then use checkpoints/latest.pt)."
        )
    if not p.is_file():
        raise CheckpointError(
            f"Checkpoint path is not a file: {p}\nFix: select a MiniAudioFM .pt checkpoint file."
        )
    try:
        try:
            ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(str(p), map_location="cpu")
    except Exception as exc:
        raise CheckpointError(
            f"Could not read checkpoint '{p.name}'. The file is corrupt or not a PyTorch checkpoint.\n"
            f"Fix: choose a .pt checkpoint saved by MiniAudioFM. Details: {exc}"
        ) from exc
    if not isinstance(ckpt, dict) or "model_state" not in ckpt or "model_config" not in ckpt or "mel_config" not in ckpt:
        raise CheckpointError(
            f"'{p.name}' is not a MiniAudioFM checkpoint (missing model, config, or mel metadata).\n"
            "Fix: choose a .pt file created by this app, or train a new model in the Training tab."
        )
    if not isinstance(ckpt["model_config"], dict) or not isinstance(ckpt["mel_config"], dict):
        raise CheckpointError(
            f"Checkpoint '{p.name}' has invalid configuration metadata.\n"
            "Fix: use a checkpoint created by MiniAudioFM."
        )
    return ckpt


def checkpoint_info(ckpt: Dict, path: Optional[str] = None) -> Dict:
    mc = ckpt.get("model_config", {}) or {}
    mel = ckpt.get("mel_config", {}) or {}
    norm = ckpt.get("normalization", {}) or {}
    params = 0
    for value in (ckpt.get("model_state", {}) or {}).values():
        if torch.is_tensor(value):
            params += int(value.numel())
    return {
        "path": str(path) if path else "",
        "preset": mc.get("preset", "Custom"),
        "params": params,
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "mel_config": MelConfig.from_dict(mel),
        "mean": float(norm.get("mean", 0.0)),
        "std": float(norm.get("std", 1.0)),
        "saved_at": ckpt.get("saved_at", ""),
        "has_optimizer": "optimizer_state" in ckpt,
    }


def save_checkpoint(
    checkpoint_dir: Path | str,
    model: RectifiedFlowUNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    mel_config: MelConfig,
    overlap: float,
    norm_mean: float,
    norm_std: float,
    train_config: Dict,
    history: List[Dict],
    scaler=None,
    tag: Optional[str] = None,
) -> Path:
    cdir = Path(checkpoint_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    name = tag or f"miniaudiofm_epoch_{int(epoch):04d}.pt"
    path = cdir / name
    payload = {
        "format": CHECKPOINT_FORMAT,
        "app_version": APP_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_config": model.config.to_dict(),
        "model_state": _to_cpu(model.state_dict()),
        "optimizer_state": _to_cpu(optimizer.state_dict()),
        "scaler_state": _to_cpu(scaler.state_dict()) if scaler is not None else None,
        "mel_config": mel_config.to_dict(),
        "sample_rate": int(mel_config.sample_rate),
        "overlap": float(overlap),
        "normalization": {"mean": float(norm_mean), "std": float(norm_std)},
        "train_config": dict(train_config),
        "history": list(history),
    }
    tmp = cdir / (name + ".tmp")
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, path)
        latest = cdir / "latest.pt"
        tmp_latest = cdir / "latest.pt.tmp"
        shutil.copyfile(path, tmp_latest)
        os.replace(tmp_latest, latest)
    except Exception as exc:
        for p in (tmp,):
            try:
                p.unlink()
            except OSError:
                pass
        raise TrainingError(
            f"Could not save checkpoint to '{path}'. Fix: check free disk space and folder permissions, "
            f"or choose a different project folder. Details: {exc}"
        ) from exc
    return path


# ---------------------------------------------------------------------------
# LR schedule / formatting
# ---------------------------------------------------------------------------

def lr_for_step(step_1based: int, total_steps: int, base_lr: float, warmup_steps: int,
                scheduler: str, min_lr_ratio: float = 0.05) -> float:
    step = max(1, int(step_1based))
    total = max(1, int(total_steps))
    warmup = max(0, int(warmup_steps))
    if warmup > 0 and step <= warmup:
        return float(base_lr) * (step / float(warmup))
    if str(scheduler).lower() == "cosine":
        effective_warmup = min(warmup, max(total - 1, 0))
        span = max(total - effective_warmup, 1)
        progress = min(max((step - effective_warmup) / float(span), 0.0), 1.0)
        factor = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
        return float(base_lr) * factor
    return float(base_lr)


def format_duration(seconds: float) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


# ---------------------------------------------------------------------------
# Preview / sample generation
# ---------------------------------------------------------------------------

def _sample_one(
    model: RectifiedFlowUNet,
    mel_config: MelConfig,
    norm_mean: float,
    norm_std: float,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    steps: int,
    gl_iters: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (normalised spectrogram [1,F,T], log-mel dB [F,T], waveform)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    shape = (1, 1, mel_config.n_mels, mel_config.num_frames)
    with _autocast_ctx(device, amp_dtype):
        norm = sample_rectified_flow(model, shape, steps=int(steps), device=device, generator=gen)
    norm_np = norm[0, 0].detach().float().cpu().numpy().astype(np.float32)
    norm_np = np.clip(norm_np, -NORM_CLIP, NORM_CLIP)
    db = denormalize_logmel(norm_np, norm_mean, norm_std)
    waveform = griffin_lim_from_logmel(db, mel_config, griffin_lim_iters=int(gl_iters), seed=int(seed) + 17)
    return norm_np, db, waveform


def generate_training_preview(
    model: RectifiedFlowUNet,
    mel_config: MelConfig,
    norm_mean: float,
    norm_std: float,
    preview_dir: Path | str,
    epoch: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    steps: int = 16,
    gl_iters: int = 32,
    seed: int = 12345,
) -> Dict:
    pdir = Path(preview_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    try:
        _, db, waveform = _sample_one(
            model, mel_config, norm_mean, norm_std, device, amp_dtype,
            steps=steps, gl_iters=gl_iters, seed=seed,
        )
    finally:
        model.train(was_training)
    wav_path = pdir / f"preview_epoch_{int(epoch):04d}.wav"
    png_path = pdir / f"preview_epoch_{int(epoch):04d}.png"
    save_wav(wav_path, waveform, mel_config.sample_rate)
    save_audio_preview_png(
        png_path, waveform, db, mel_config.sample_rate, mel_config.hop_length,
        title=f"MiniAudioFM preview - epoch {int(epoch)}",
    )
    return {"epoch": int(epoch), "wav": str(wav_path), "png": str(png_path)}


# ---------------------------------------------------------------------------
# Training engine
# ---------------------------------------------------------------------------

def run_training(
    req: TrainingRequest,
    emit: Callable[[Dict], None],
    pause_event,
    stop_event,
    existing_dataset: Optional[AudioClipDataset] = None,
) -> Dict:
    """Run a fresh training session or resume from req.resume_checkpoint.

    Events emitted (all dicts with "type"):
      log, state, settings, dataset, progress, epoch, checkpoint, preview
    The final result is returned (the wrapper in app.py emits __done__/__error__).
    """
    def log(message: str, level: str = "info"):
        emit({"type": "log", "message": str(message), "level": level})

    def check_stop():
        return bool(stop_event.is_set())

    # ---------------- Validate request / load resume checkpoint ----------------
    if int(req.epochs) < 1:
        raise TrainingError("Epochs must be at least 1. Fix: set Epochs to a positive whole number.")
    if int(req.batch_size) < 1:
        raise TrainingError("Batch size must be at least 1. Fix: enter a whole number >= 1.")
    if int(req.grad_accum) < 1:
        raise TrainingError("Gradient accumulation must be at least 1. Fix: enter a whole number >= 1.")
    if not (0.0 < float(req.lr) <= 0.1):
        raise TrainingError("Learning rate must be between 0 and 0.1. Fix: try 0.0003 (3e-4).")

    resume = None
    if req.resume_checkpoint:
        resume = load_checkpoint(req.resume_checkpoint)

    if resume is not None:
        ckpt_epoch = int(resume.get("epoch", 0))
        if int(req.epochs) <= ckpt_epoch:
            raise TrainingError(
                f"Checkpoint '{Path(req.resume_checkpoint).name}' has already completed {ckpt_epoch} epoch(s), "
                f"but target Epochs is {int(req.epochs)}.\n"
                f"Fix: set Epochs to at least {ckpt_epoch + 1} in the Training tab, then click Resume again."
            )
        try:
            mel_cfg = MelConfig.from_dict(resume["mel_config"])
            model_cfg = ModelConfig.from_dict(resume["model_config"])
        except Exception as exc:
            raise CheckpointError(
                "Checkpoint configuration is invalid or from an incompatible version.\n"
                f"Fix: use a MiniAudioFM checkpoint created by this app. Details: {exc}"
            ) from exc
        if "optimizer_state" not in resume or resume.get("optimizer_state") is None:
            raise CheckpointError(
                "This checkpoint does not include optimizer state, so training cannot be resumed from it.\n"
                "Fix: load it in the Generate tab for inference, or resume from a MiniAudioFM training checkpoint."
            )
        tc = resume.get("train_config", {}) or {}
        overlap = float(resume.get("overlap", tc.get("overlap", req.overlap)))
        batch_size = int(tc.get("batch_size", req.batch_size))
        grad_accum = int(tc.get("grad_accum", req.grad_accum))
        lr = float(tc.get("lr", req.lr))
        weight_decay = float(tc.get("weight_decay", req.weight_decay))
        scheduler = str(tc.get("scheduler", req.scheduler))
        warmup_steps = int(tc.get("warmup_steps", req.warmup_steps))
        seed = int(tc.get("seed", req.seed))
        norm_data = resume.get("normalization") or {}
        norm_mean = float(norm_data.get("mean", 0.0))
        norm_std = max(float(norm_data.get("std", 1.0)), 1e-4)
        history = list(resume.get("history", []) or [])
        precision = req.precision
    else:
        ckpt_epoch = 0
        mel_cfg = req.mel_config
        try:
            model_cfg = make_model_config(req.preset, mel_cfg.n_mels)
        except Exception as exc:
            raise TrainingError(str(exc)) from exc
        overlap = float(req.overlap)
        batch_size = int(req.batch_size)
        grad_accum = int(req.grad_accum)
        lr = float(req.lr)
        weight_decay = float(req.weight_decay)
        scheduler = str(req.scheduler)
        warmup_steps = int(req.warmup_steps)
        seed = int(req.seed)
        norm_mean, norm_std = 0.0, 1.0
        history = []
        precision = req.precision
    batch_size = max(1, batch_size)
    grad_accum = max(1, grad_accum)
    total_epochs = int(req.epochs)

    # ---------------- Dataset ----------------
    emit({"type": "state", "state": "preparing"})
    folder = Path(req.folder).expanduser()
    if not folder.exists():
        raise TrainingError(
            f"Audio folder does not exist: {folder}\nFix: open the Dataset tab, select an existing folder, "
            "or click 'Generate Dummy Synth Dataset'."
        )
    if not folder.is_dir():
        raise TrainingError(
            f"Audio path is not a folder: {folder}\nFix: select a folder containing .wav/.mp3/.flac/.ogg files."
        )

    dataset = existing_dataset
    reuse = False
    if dataset is not None:
        try:
            reuse = dataset.matches(mel_cfg, overlap) and Path(dataset.root).resolve() == folder.resolve()
        except Exception:
            reuse = False
    if not reuse:
        log(f"Preparing dataset from: {folder}")
        try:
            dataset = AudioClipDataset(
                folder, mel_cfg, overlap, cache_mb=req.cache_mb,
                on_error=lambda msg: log(msg, "warning"),
            )
        except DatasetError as exc:
            raise TrainingError(
                f"{exc}\nFix: check the folder path and file permissions, then scan again."
            ) from exc
        if dataset.on_error is None:
            dataset.on_error = lambda msg: log(msg, "warning")
    else:
        dataset.on_error = lambda msg: log(msg, "warning")

    if len(dataset) == 0:
        skipped = len(dataset.skipped)
        extra = f" ({skipped} file(s) were skipped as unreadable/corrupt)" if skipped else ""
        raise TrainingError(
            f"No usable audio clips were found in '{folder}'{extra}.\n"
            "Fix: add valid .wav, .mp3, .flac, or .ogg files and scan the folder again, "
            "or use the Dataset tab's 'Generate Dummy Synth Dataset' button."
        )

    if resume is None:
        log("Computing log-mel normalization statistics (this is cached for training)...")
        try:
            norm_mean, norm_std = dataset.compute_normalization(max_clips=96)
        except DatasetError as exc:
            raise TrainingError(str(exc)) from exc
        log(f"Normalization: mean={norm_mean:.2f} dB, std={norm_std:.2f} dB")
    else:
        dataset.set_normalization(norm_mean, norm_std)

    emit({"type": "dataset", "dataset": dataset})
    if resume is not None:
        emit({
            "type": "settings", "apply": True,
            "settings": {
                "sample_rate": str(mel_cfg.sample_rate),
                "n_mels": str(mel_cfg.n_mels),
                "clip_seconds": f"{mel_cfg.clip_seconds:g}",
                "overlap_percent": str(int(round(overlap * 100))),
                "preset": model_cfg.preset,
                "batch_size": str(batch_size),
                "grad_accum": str(grad_accum),
                "lr": f"{lr:g}",
                "weight_decay": f"{weight_decay:g}",
                "scheduler": scheduler,
                "warmup_steps": str(warmup_steps),
                "seed": str(seed),
            },
        })

    # ---------------- Runtime / model ----------------
    rt = resolve_runtime(precision)
    if rt.warning:
        log(rt.warning, "warning")
    device = rt.device
    if device.type == "cuda":
        log(f"Device: {get_device_info()['name']} | mode: {rt.label}")
    else:
        log(f"Device: CPU | mode: {rt.label}", "warning")

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        model = RectifiedFlowUNet(model_cfg).to(device)
    except Exception as exc:
        if _is_oom(exc):
            raise TrainingError(_oom_fix_message(exc, "model initialization", batch_size, grad_accum,
                                                 mel_cfg.clip_seconds)) from exc
        raise
    param_count = model.parameter_count()
    log(f"Model: {model_cfg.preset} | {param_count:,} parameters | input {mel_cfg.n_mels} x {mel_cfg.num_frames}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = _make_grad_scaler(rt.scaler_enabled)
    if resume is not None:
        try:
            model.load_state_dict(resume["model_state"], strict=True)
        except Exception as exc:
            raise CheckpointError(
                "Checkpoint weights do not match its saved architecture.\n"
                f"Fix: resume from an unmodified MiniAudioFM checkpoint. Details: {exc}"
            ) from exc
        try:
            optimizer.load_state_dict(resume["optimizer_state"])
        except Exception as exc:
            raise CheckpointError(
                "Could not restore optimizer state from checkpoint.\n"
                f"Fix: start a fresh run or use another MiniAudioFM checkpoint. Details: {exc}"
            ) from exc
        for state in optimizer.state.values():
            for k, v in list(state.items()):
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        if rt.scaler_enabled and resume.get("scaler_state"):
            try:
                scaler.load_state_dict(resume["scaler_state"])
            except Exception:
                pass
        start_epoch_idx = ckpt_epoch
        global_step = int(resume.get("global_step", 0))
        log(f"Resuming from '{Path(req.resume_checkpoint).name}' at epoch {ckpt_epoch} -> target {total_epochs}")
    else:
        start_epoch_idx = 0
        global_step = 0

    train_config = {
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "scheduler": scheduler,
        "warmup_steps": warmup_steps,
        "seed": seed,
        "preset": model_cfg.preset,
        "overlap": overlap,
    }

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    batches_per_epoch = len(loader)
    if batches_per_epoch == 0:
        raise TrainingError("Dataset produced zero batches. Fix: rescan a folder containing readable audio files.")
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_target_ops = max(1, total_epochs * steps_per_epoch)
    log(
        f"Dataset: {len(dataset)} clips from {len(dataset.files)} file(s)"
        + (f", {len(dataset.skipped)} skipped" if dataset.skipped else "")
        + f" | {batches_per_epoch} batch(es)/epoch | {steps_per_epoch} optimizer step(s)/epoch"
    )
    log(
        f"Schedule: {scheduler} | base lr={lr:g} | warmup={warmup_steps} steps | "
        f"batch={batch_size} x accum={grad_accum} (effective {batch_size * grad_accum}) | "
        f"checkpoint every {req.checkpoint_every}, preview every {req.preview_every}"
    )

    # ---------------- Timing / pause helpers ----------------
    run_start = time.monotonic()
    paused_total = 0.0
    pause_started: Optional[float] = None
    steps_done_this_run = 0

    def active_elapsed() -> float:
        now = time.monotonic()
        extra = (now - pause_started) if pause_started is not None else 0.0
        return max(0.0, now - run_start - paused_total - extra)

    def pause_wait():
        nonlocal paused_total, pause_started
        if not pause_event.is_set():
            return
        if pause_started is None:
            pause_started = time.monotonic()
            emit({"type": "state", "state": "paused"})
            log("Training paused.")
        while pause_event.is_set() and not stop_event.is_set():
            stop_event.wait(0.05)
        if pause_started is not None:
            paused_total += time.monotonic() - pause_started
            pause_started = None
        if not stop_event.is_set():
            emit({"type": "state", "state": "running"})
            log("Training resumed.")

    # ---------------- Training loop ----------------
    completed_epochs = start_epoch_idx
    last_saved_path: Optional[Path] = None
    last_saved_epoch = -1
    last_saved_step = -1
    stopped = False
    stop_requested_at_end = False
    ckpt_dir = Path(req.checkpoint_dir)
    preview_dir = Path(req.preview_dir)
    emit({"type": "state", "state": "running"})

    try:
        for epoch_idx in range(start_epoch_idx, total_epochs):
            if check_stop():
                stopped = True
                break
            epoch_num = epoch_idx + 1
            epoch_start = time.monotonic()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_sum = 0.0
            running_count = 0
            accum = 0
            epoch_steps = 0
            last_lr = lr_for_step(global_step + 1, total_target_ops, lr, warmup_steps, scheduler)
            log(f"Epoch {epoch_num}/{total_epochs} started")

            for batch_idx, x1 in enumerate(loader):
                pause_wait()
                if check_stop():
                    stopped = True
                    break
                x1 = x1.to(device, non_blocking=True)
                bsz = int(x1.shape[0])
                try:
                    with _autocast_ctx(device, rt.amp_dtype):
                        loss = rectified_flow_loss(model, x1)
                    loss_value = float(loss.detach().item())
                    scaled_loss = loss / float(grad_accum)
                    if rt.scaler_enabled:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                except Exception as exc:
                    if _is_oom(exc):
                        raise TrainingError(
                            _oom_fix_message(exc, "training", batch_size, grad_accum, mel_cfg.clip_seconds)
                        ) from exc
                    raise

                running_sum += loss_value * bsz
                running_count += bsz
                accum += 1
                is_last_batch = (batch_idx == batches_per_epoch - 1)
                if accum >= grad_accum or is_last_batch:
                    step_idx = global_step + 1
                    cur_lr = lr_for_step(step_idx, total_target_ops, lr, warmup_steps, scheduler)
                    for group in optimizer.param_groups:
                        group["lr"] = cur_lr
                    try:
                        if rt.scaler_enabled:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if rt.scaler_enabled:
                            scaler.step(optimizer)
                        else:
                            optimizer.step()
                        if rt.scaler_enabled:
                            scaler.update()
                    except Exception as exc:
                        if _is_oom(exc):
                            raise TrainingError(
                                _oom_fix_message(exc, "training", batch_size, grad_accum, mel_cfg.clip_seconds)
                            ) from exc
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    steps_done_this_run += 1
                    epoch_steps += 1
                    accum = 0
                    last_lr = cur_lr

                    elapsed = active_elapsed()
                    remaining = max(total_target_ops - global_step, 0)
                    if steps_done_this_run > 0:
                        eta = elapsed / steps_done_this_run * remaining
                    else:
                        eta = float("nan")
                    avg_loss = running_sum / max(running_count, 1)
                    emit({
                        "type": "progress",
                        "epoch": epoch_num,
                        "total_epochs": total_epochs,
                        "step": batch_idx + 1,
                        "total_steps": batches_per_epoch,
                        "global_step": global_step,
                        "total_global_steps": total_target_ops,
                        "loss": float(avg_loss),
                        "lr": float(cur_lr),
                        "eta_seconds": float(eta),
                        "elapsed_seconds": float(elapsed),
                        "progress_fraction": min(1.0, global_step / float(total_target_ops)),
                    })
                # Brief cooperative yield for very large datasets so Stop remains responsive.
                if batch_idx % 8 == 7 and check_stop():
                    stopped = True
                    break

            if stopped:
                break

            completed_epochs = epoch_num
            epoch_loss = running_sum / max(running_count, 1)
            epoch_secs = time.monotonic() - epoch_start
            history.append({
                "epoch": epoch_num,
                "loss": float(epoch_loss),
                "lr": float(last_lr),
                "clips": int(running_count),
                "seconds": round(float(epoch_secs), 2),
            })
            log(
                f"Epoch {epoch_num}/{total_epochs} done | loss {epoch_loss:.5f} | "
                f"lr {last_lr:.3e} | {format_duration(epoch_secs)}",
                "success",
            )
            elapsed = active_elapsed()
            remaining = max(total_target_ops - global_step, 0)
            eta = elapsed / steps_done_this_run * remaining if steps_done_this_run > 0 else float("nan")
            emit({
                "type": "epoch",
                "epoch": completed_epochs,
                "total_epochs": total_epochs,
                "loss": float(epoch_loss),
                "lr": float(last_lr),
                "history": history,
                "eta_seconds": float(eta),
                "elapsed_seconds": float(elapsed),
                "global_step": global_step,
                "total_global_steps": total_target_ops,
                "progress_fraction": min(1.0, completed_epochs / float(total_epochs)),
            })

            # Periodic checkpoint
            if int(req.checkpoint_every) > 0 and completed_epochs % int(req.checkpoint_every) == 0:
                saved = save_checkpoint(
                    ckpt_dir, model, optimizer, completed_epochs, global_step, mel_cfg, overlap,
                    norm_mean, norm_std, train_config, history, scaler=scaler,
                )
                last_saved_path = saved
                last_saved_epoch = completed_epochs
                last_saved_step = global_step
                emit({"type": "checkpoint", "path": str(saved), "epoch": completed_epochs})
                log(f"Checkpoint saved: {saved.name}", "info")

            if check_stop():
                stopped = True
                stop_requested_at_end = True
                break

            # Preview (also at the end of a completed run)
            want_preview = int(req.preview_every) > 0 and (
                completed_epochs % int(req.preview_every) == 0 or completed_epochs == total_epochs
            )
            if want_preview and not check_stop():
                try:
                    log(f"Generating preview for epoch {completed_epochs}...")
                    prev = generate_training_preview(
                        model, mel_cfg, norm_mean, norm_std, preview_dir, completed_epochs,
                        device=device, amp_dtype=rt.amp_dtype, steps=req.preview_steps,
                        gl_iters=req.preview_gl_iters, seed=12345,
                    )
                    model.train()
                    emit({"type": "preview", "epoch": completed_epochs, **prev})
                    log(f"Preview saved: {Path(prev['wav']).name} + {Path(prev['png']).name}", "success")
                except Exception as exc:
                    model.train()
                    if _is_oom(exc):
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        log(
                            "Preview skipped because CUDA ran out of VRAM. Fix: lower Batch size or use "
                            "the Tiny preset; training continues without this preview.",
                            "warning",
                        )
                    else:
                        log(f"Preview generation failed (training continues): {exc}", "warning")

            # Final checkpoint for a completed run
            if completed_epochs == total_epochs:
                if last_saved_epoch != completed_epochs or last_saved_path is None:
                    saved = save_checkpoint(
                        ckpt_dir, model, optimizer, completed_epochs, global_step, mel_cfg, overlap,
                        norm_mean, norm_std, train_config, history, scaler=scaler,
                    )
                    last_saved_path = saved
                    last_saved_epoch = completed_epochs
                    last_saved_step = global_step
                    emit({"type": "checkpoint", "path": str(saved), "epoch": completed_epochs})
                    log(f"Checkpoint saved: {saved.name}", "success")

    except Exception as exc:
        # Try to preserve progress (including partial-epoch optimizer state) on unexpected errors.
        try:
            if model is not None and optimizer is not None:
                emergency = save_checkpoint(
                    ckpt_dir, model, optimizer, completed_epochs, global_step, mel_cfg, overlap,
                    norm_mean, norm_std, train_config, history, scaler=scaler,
                )
                emit({"type": "checkpoint", "path": str(emergency), "epoch": completed_epochs})
                log(f"Emergency checkpoint saved: {emergency.name}", "warning")
        except Exception:
            pass
        raise

    # ---------------- Stopped / final save ----------------
    if stopped:
        if last_saved_epoch != completed_epochs or last_saved_step != global_step or last_saved_path is None:
            try:
                saved = save_checkpoint(
                    ckpt_dir, model, optimizer, completed_epochs, global_step, mel_cfg, overlap,
                    norm_mean, norm_std, train_config, history, scaler=scaler,
                )
                last_saved_path = saved
                emit({"type": "checkpoint", "path": str(saved), "epoch": completed_epochs})
                log(f"Checkpoint saved on stop: {saved.name}", "success")
            except Exception as exc:
                log(f"Could not save checkpoint on stop: {exc}", "error")
        emit({"type": "state", "state": "stopped"})
        msg = f"Training stopped at epoch {completed_epochs}/{total_epochs}."
        if last_saved_path is not None:
            msg += " Resume from the saved checkpoint anytime."
        log(msg, "warning")
        return {
            "status": "stopped",
            "epoch": completed_epochs,
            "total_epochs": total_epochs,
            "checkpoint": str(last_saved_path) if last_saved_path else None,
            "history": history,
        }

    emit({"type": "state", "state": "completed"})
    msg = f"Training complete: {total_epochs} epoch(s)."
    if last_saved_path is not None:
        msg += f" Final checkpoint: {last_saved_path}"
    log(msg, "success")
    return {
        "status": "completed",
        "epoch": completed_epochs,
        "total_epochs": total_epochs,
        "checkpoint": str(last_saved_path) if last_saved_path else None,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Inference / generation job
# ---------------------------------------------------------------------------

def _output_paths(output_dir: Path, stamp: str, index: int) -> Tuple[Path, Path]:
    base = output_dir / f"miniaudiofm_{stamp}_{index:02d}"
    wav_path = base.with_suffix(".wav")
    bump = 1
    while wav_path.exists():
        wav_path = output_dir / f"miniaudiofm_{stamp}_{index:02d}_{bump}.wav"
        bump += 1
    return wav_path, wav_path.with_suffix(".png")


def generate_clips(
    checkpoint_path: Path | str,
    output_dir: Path | str,
    seed: int = 42,
    steps: int = 16,
    griffin_lim_iters: int = 32,
    num_clips: int = 2,
    save_png: bool = True,
    emit: Optional[Callable[[Dict], None]] = None,
    cancel_event=None,
) -> Dict:
    """Generate audio clips from a checkpoint. Emits progress/result events."""
    def send(ev: Dict):
        if emit is not None:
            emit(ev)

    def log(message: str, level: str = "info"):
        send({"type": "log", "message": str(message), "level": level})

    if int(num_clips) < 1:
        raise TrainingError("Number of clips must be at least 1. Fix: set clips to 1 or more.")
    if int(steps) < 1:
        raise TrainingError("ODE steps must be at least 1. Fix: use 16 steps (recommended range 10-25).")
    if int(griffin_lim_iters) < 1:
        raise TrainingError("Griffin-Lim iterations must be at least 1. Fix: use 32 iterations.")

    ckpt = load_checkpoint(checkpoint_path)
    try:
        mel_cfg = MelConfig.from_dict(ckpt["mel_config"])
        model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    except Exception as exc:
        raise CheckpointError(
            f"Checkpoint '{Path(checkpoint_path).name}' has invalid metadata.\n"
            f"Fix: use a checkpoint created by MiniAudioFM. Details: {exc}"
        ) from exc
    norm = ckpt.get("normalization") or {}
    norm_mean = float(norm.get("mean", 0.0))
    norm_std = max(float(norm.get("std", 1.0)), 1e-4)

    rt = resolve_runtime("auto")
    device = rt.device
    amp_dtype = rt.amp_dtype
    if rt.warning:
        log(rt.warning, "warning")
    try:
        model = RectifiedFlowUNet(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
    except Exception as exc:
        raise CheckpointError(
            f"Could not load model weights from '{Path(checkpoint_path).name}'.\n"
            f"Fix: choose a MiniAudioFM checkpoint that was not modified. Details: {exc}"
        ) from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_seed = int(seed)
    count = int(num_clips)
    results: List[Dict] = []
    log(
        f"Loaded {model_cfg.preset} checkpoint ({int(ckpt.get('epoch', 0))} epochs, "
        f"{model.parameter_count():,} params) | {mel_cfg.describe()}"
    )
    log(
        f"Generating {count} clip(s) on {get_device_info()['name'] if device.type == 'cuda' else 'CPU'} | "
        f"ODE steps={int(steps)} | Griffin-Lim iters={int(griffin_lim_iters)} | seed={base_seed}"
    )

    for i in range(count):
        if cancel_event is not None and cancel_event.is_set():
            log("Generation cancelled.", "warning")
            break
        seed_i = base_seed + i
        send({
            "type": "progress", "clip": i + 1, "total": count, "seed": seed_i,
            "message": f"Sampling clip {i + 1}/{count} (seed {seed_i})...",
            "fraction": i / float(count),
        })
        try:
            _, db, waveform = _sample_one(
                model, mel_cfg, norm_mean, norm_std, device, amp_dtype,
                steps=int(steps), gl_iters=int(griffin_lim_iters), seed=seed_i,
            )
        except DatasetError as exc:
            raise TrainingError(str(exc)) from exc
        except Exception as exc:
            if _is_oom(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise TrainingError(_oom_fix_message(exc, "generation")) from exc
            raise TrainingError(
                f"Generation failed while sampling clip {i + 1}: {exc}\n"
                "Fix: lower ODE steps, choose a smaller checkpoint, or check the console for details."
            ) from exc

        wav_path, png_path = _output_paths(out, stamp, i + 1)
        try:
            save_wav(wav_path, waveform, mel_cfg.sample_rate)
            saved_png: Optional[str] = None
            if save_png:
                save_audio_preview_png(
                    png_path, waveform, db, mel_cfg.sample_rate, mel_cfg.hop_length,
                    title=f"MiniAudioFM generated clip {i + 1} - seed {seed_i}",
                )
                saved_png = str(png_path)
        except Exception as exc:
            raise TrainingError(
                f"Could not write output files to '{out}'.\n"
                f"Fix: check disk space and write permissions for the outputs folder. Details: {exc}"
            ) from exc

        result = {
            "index": i + 1,
            "total": count,
            "seed": seed_i,
            "wav": str(wav_path),
            "png": saved_png,
            "waveform": waveform,
            "mel_db": db,
            "sample_rate": mel_cfg.sample_rate,
            "hop_length": mel_cfg.hop_length,
        }
        results.append(result)
        send({"type": "result", **result})
        log(f"Saved {wav_path.name}" + (f" + {png_path.name}" if saved_png else ""), "success")
        send({"type": "progress", "clip": i + 1, "total": count, "seed": seed_i,
              "message": f"Finished clip {i + 1}/{count}", "fraction": (i + 1) / float(count)})

    return {"status": "completed", "output_dir": str(out), "results": results}


if __name__ == "__main__":
    # Self-test: python trainer.py
    print(device_banner())
