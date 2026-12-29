"""MiniAudioFM data utilities: audio scanning, log-mel extraction, Griffin-Lim inversion,
synthetic test-data generation, and shared matplotlib preview helpers.
"""

from __future__ import annotations

import math
import random
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from functools import lru_cache
from matplotlib.figure import Figure
from scipy import signal
from torch.utils.data import Dataset

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
SAMPLE_RATES = (16000, 22050)
MEL_BIN_CHOICES = (64, 80, 128)
CLIP_SECONDS_CHOICES = (2.0, 4.0, 8.0)
OVERLAP_PERCENT_CHOICES = (0, 25, 50, 75)
NORM_CLIP = 6.0
MIN_DB = -100.0
MAX_DB = 80.0

# Plot palette (kept in sync with app.py)
PLOT_BG = "#151b24"
PLOT_AXES_BG = "#0d1117"
PLOT_FG = "#c9d1d9"
PLOT_MUTED = "#8b949e"
PLOT_GRID = "#242c37"
PLOT_ACCENT = "#4fd1c5"
PLOT_DANGER = "#f85149"


class DatasetError(RuntimeError):
    """User-facing dataset/audio error with an actionable fix."""


class AudioDecodeError(DatasetError):
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MelConfig:
    """Everything needed to turn audio into log-mel spectrograms and back."""

    sample_rate: int = 16000
    n_mels: int = 80
    clip_seconds: float = 2.0
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    fmin: float = 40.0
    fmax: Optional[float] = None
    power: float = 2.0

    @property
    def num_samples(self) -> int:
        return int(round(self.sample_rate * self.clip_seconds))

    @property
    def num_frames(self) -> int:
        # center=True STFT with constant padding: 1 + floor(N / hop)
        return 1 + self.num_samples // self.hop_length

    @property
    def fmax_hz(self) -> float:
        return float(self.sample_rate) / 2.0 if self.fmax in (None, 0) else float(self.fmax)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["fmax"] = self.fmax_hz
        return d

    @classmethod
    def from_dict(cls, data: Dict) -> "MelConfig":
        allowed = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in data.items() if k in allowed and v is not None}
        if "clip_seconds" in clean:
            clean["clip_seconds"] = float(clean["clip_seconds"])
        if clean.get("fmax") is None:
            clean.pop("fmax", None)
        return cls(**clean)

    def __post_init__(self):
        if self.sample_rate <= 0:
            raise DatasetError("Sample rate must be positive. Fix: choose 16000 or 22050 Hz.")
        if self.clip_seconds <= 0:
            raise DatasetError("Clip duration must be positive. Fix: choose 2, 4 or 8 seconds.")
        if self.n_fft <= 0 or self.n_fft & (self.n_fft - 1):
            raise DatasetError("n_fft must be a power of two. Fix: use the default n_fft=1024.")
        if self.hop_length <= 0 or self.hop_length > self.n_fft:
            raise DatasetError("Invalid hop length. Fix: use the default hop_length=256.")
        if self.win_length <= 0 or self.win_length > self.n_fft:
            raise DatasetError("Invalid window length. Fix: use the default win_length=1024.")
        if self.fmin < 0 or self.fmin >= self.fmax_hz:
            raise DatasetError("Invalid mel frequency range. Fix: ensure 0 <= fmin < fmax <= sample_rate / 2.")

    def describe(self, overlap: float = 0.0) -> str:
        return (f"{self.sample_rate} Hz | {self.n_mels} mels | {self.clip_seconds:g} s | "
                f"{int(round(overlap * 100))}% overlap")


# ---------------------------------------------------------------------------
# Mel front-end / inverse
# ---------------------------------------------------------------------------

def make_mel_basis(cfg: MelConfig) -> np.ndarray:
    return librosa.filters.mel(
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax_hz,
        norm="slaney",
        htk=False,
    ).astype(np.float32)


def waveform_to_logmel(
    waveform: np.ndarray,
    cfg: MelConfig,
    mel_basis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Peak-normalised mono waveform -> log-mel power in dB, shape [n_mels, frames]."""
    y = np.asarray(waveform, dtype=np.float32).reshape(-1)
    basis = make_mel_basis(cfg) if mel_basis is None else mel_basis
    # Compute STFT + mel projection explicitly so the filter bank is reused and the
    # exact same projection can be inverted later by Griffin-Lim.
    stft = librosa.stft(
        y=y,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window="hann",
        center=True,
        pad_mode="constant",
    )
    power_spec = np.abs(stft) ** cfg.power
    mel = basis @ power_spec.astype(np.float32, copy=False)
    db = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)
    return np.asarray(db, dtype=np.float32)


def normalize_logmel(db: np.ndarray, mean: float, std: float) -> np.ndarray:
    std = max(float(std), 1e-4)
    out = (np.asarray(db, dtype=np.float32) - float(mean)) / std
    return np.clip(out, -NORM_CLIP, NORM_CLIP).astype(np.float32)


def denormalize_logmel(norm: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (np.asarray(norm, dtype=np.float32) * float(std) + float(mean)).astype(np.float32)


@lru_cache(maxsize=8)
def _mel_inverse_operators(
    sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached matrices for a fast non-negative mel power -> STFT power approximation.

    We solve min_{X >= 0} ||B X - M||_F per frame with vectorised multiplicative updates
    initialised from the unconstrained pseudo-inverse. This is essentially NNLS, but far
    faster than librosa's per-frame active-set solver on dense/generated spectrograms.
    """
    basis = librosa.filters.mel(
        sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax,
        norm="slaney", htk=False,
    ).astype(np.float64)
    pinv = np.linalg.pinv(basis)
    gram = basis.T @ basis
    return basis, pinv, gram


def mel_power_to_stft_magnitude(mel_power: np.ndarray, cfg: MelConfig, nnls_iters: int = 128) -> np.ndarray:
    """Approximate STFT magnitude from a mel power spectrogram (non-negative, fast)."""
    basis, pinv, gram = _mel_inverse_operators(
        cfg.sample_rate, cfg.n_fft, cfg.n_mels, float(cfg.fmin), float(cfg.fmax_hz)
    )
    M = np.maximum(np.asarray(mel_power, dtype=np.float64), 0.0)
    AtM = basis.T @ M
    X = np.maximum(pinv @ M, 1e-12)
    iters = max(1, int(nnls_iters))
    for _ in range(iters):
        denom = np.maximum(gram @ X, 1e-12)
        X *= AtM / denom
    return np.sqrt(np.maximum(X, 0.0)).astype(np.float32)


def griffin_lim_from_logmel(
    logmel_db: np.ndarray,
    cfg: MelConfig,
    griffin_lim_iters: int = 32,
    seed: int = 0,
    normalize_peak: bool = True,
) -> np.ndarray:
    """Invert a log-mel spectrogram to a waveform using non-negative mel inversion + Griffin-Lim."""
    db = np.asarray(logmel_db, dtype=np.float32)
    if db.ndim != 2:
        raise DatasetError("Generated mel spectrogram has an unexpected shape. Fix: regenerate with a valid checkpoint.")
    db = np.nan_to_num(db, nan=MIN_DB, posinf=MAX_DB, neginf=MIN_DB)
    db = np.clip(db, MIN_DB, MAX_DB)
    mel_power = np.maximum(np.power(10.0, db / 10.0).astype(np.float32), 0.0)

    try:
        stft_mag = mel_power_to_stft_magnitude(mel_power, cfg)
    except Exception as exc:  # pragma: no cover - depends on environment
        raise DatasetError(
            "Griffin-Lim mel inversion failed. "
            "Fix: reinstall the audio packages with: pip install --upgrade librosa scipy soundfile  "
            f"Details: {exc}"
        ) from exc

    iters = max(1, int(griffin_lim_iters))
    kwargs = dict(
        n_iter=iters,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window="hann",
        center=True,
        pad_mode="constant",
        init="random",
        length=cfg.num_samples,
    )
    try:
        y = librosa.griffinlim(stft_mag, random_state=int(seed), **kwargs)
    except TypeError:
        # Older librosa versions do not accept random_state.
        state = np.random.get_state()
        try:
            np.random.seed(int(seed) % (2 ** 32 - 1))
            y = librosa.griffinlim(stft_mag, **kwargs)
        finally:
            np.random.set_state(state)
    except Exception as exc:  # pragma: no cover
        raise DatasetError(
            "Griffin-Lim waveform reconstruction failed. "
            "Fix: reinstall the audio packages with: pip install --upgrade librosa scipy soundfile  "
            f"Details: {exc}"
        ) from exc

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) < cfg.num_samples:
        y = np.pad(y, (0, cfg.num_samples - len(y)))
    elif len(y) > cfg.num_samples:
        y = y[:cfg.num_samples]
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if normalize_peak:
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-5:
            y = y * (0.95 / peak)
        else:
            y = np.zeros_like(y)
        fade = min(int(0.005 * cfg.sample_rate), len(y) // 2)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            y[:fade] *= ramp
            y[-fade:] *= ramp[::-1]
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def save_wav(path: Path | str, waveform: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(waveform, dtype=np.float32).reshape(-1)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    sf.write(str(path), np.clip(y, -1.0, 1.0), int(sample_rate), subtype=subtype)
    return path


def load_audio_mono(path: Path | str, sample_rate: int) -> np.ndarray:
    """Decode any supported audio file to mono float32 at `sample_rate`."""
    try:
        y, _ = librosa.load(str(path), sr=int(sample_rate), mono=True)
    except Exception as exc:
        raise AudioDecodeError(
            f"Could not decode '{Path(path).name}'. The file may be corrupt or use an unsupported codec. "
            f"Details: {exc}"
        ) from exc
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise AudioDecodeError(f"'{Path(path).name}' decoded to empty audio.")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return y


def probe_audio_duration(path: Path, sample_rate: int) -> float:
    """Return duration in seconds, raising AudioDecodeError if the file is unusable."""
    try:
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
            raise AudioDecodeError("file contains no audio samples")
        return float(info.frames) / float(info.samplerate)
    except Exception as first_exc:
        # Rare headers unsupported by soundfile may still decode through librosa/audioread.
        try:
            y = load_audio_mono(path, sample_rate)
            return len(y) / float(sample_rate)
        except Exception as exc:
            raise AudioDecodeError(f"{first_exc}; decode fallback: {exc}") from exc


def compute_clip_starts(total_samples: int, clip_samples: int, overlap: float) -> List[int]:
    """Start offsets (in target-rate samples) for overlapping/non-overlapping slicing."""
    if total_samples <= 0 or clip_samples <= 0:
        return []
    if total_samples <= clip_samples:
        return [0]
    overlap = float(min(max(overlap, 0.0), 0.9))
    if overlap <= 1e-6:
        return list(range(0, total_samples, clip_samples))
    hop = max(1, int(round(clip_samples * (1.0 - overlap))))
    last = total_samples - clip_samples
    starts = list(range(0, last + 1, hop))
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AudioClipDataset(Dataset):
    """Lazy, cached, fixed-length mono clip dataset built from a folder of audio files."""

    def __init__(
        self,
        root: Path | str,
        cfg: Optional[MelConfig] = None,
        overlap: float = 0.0,
        cache_mb: int = 384,
        progress_cb: Optional[Callable[[int, int, str, int, int], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ):
        self.root = Path(root).expanduser()
        self.cfg = cfg or MelConfig()
        self.overlap = float(min(max(overlap, 0.0), 0.9))
        self.cache_mb = int(cache_mb)
        self._lock = threading.RLock()
        self._file_cache: "OrderedDict[Path, Tuple[np.ndarray, int]]" = OrderedDict()
        self._file_cache_bytes = 0
        self._mel_cache: "OrderedDict[int, Tuple[np.ndarray, int]]" = OrderedDict()
        self._mel_cache_bytes = 0
        self._mel_basis: Optional[np.ndarray] = None
        self._bad_indices: set[int] = set()
        self.clips: List[Tuple[Path, int]] = []
        self.files: List[Path] = []
        self.skipped: List[Tuple[Path, str]] = []
        self.audio_files_found = 0
        self.decode_failures = 0
        self.cancelled = False
        self.norm_mean = 0.0
        self.norm_std = 1.0
        self.on_error = on_error
        self._scan(progress_cb, should_cancel)

    # ----- scanning -----
    def _scan(self, progress_cb, should_cancel) -> None:
        if not self.root.exists():
            raise DatasetError(
                f"Audio folder does not exist: {self.root}. "
                "Fix: choose an existing folder in the Dataset tab."
            )
        if not self.root.is_dir():
            raise DatasetError(
                f"Path is not a folder: {self.root}. "
                "Fix: choose a folder that contains audio files."
            )
        try:
            candidates = sorted(
                p for p in self.root.rglob("*")
                if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
            )
        except OSError as exc:
            raise DatasetError(
                f"Could not read folder '{self.root}': {exc}. "
                "Fix: check folder permissions and try again."
            ) from exc

        self.audio_files_found = len(candidates)
        clip_samples = self.cfg.num_samples
        total = len(candidates)
        for n, path in enumerate(candidates, start=1):
            if should_cancel is not None and should_cancel():
                self.cancelled = True
                break
            try:
                duration = probe_audio_duration(path, self.cfg.sample_rate)
                total_samples = int(round(duration * self.cfg.sample_rate))
                if total_samples <= 0:
                    raise AudioDecodeError("file contains zero samples")
                starts = compute_clip_starts(total_samples, clip_samples, self.overlap)
                if not starts:
                    raise AudioDecodeError("file is too short to slice")
            except Exception as exc:
                self.skipped.append((path, str(exc)))
            else:
                self.files.append(path)
                for start in starts:
                    self.clips.append((path, start))
            if progress_cb is not None:
                try:
                    progress_cb(n, total, str(path), len(self.clips), len(self.skipped))
                except Exception:
                    pass

    # ----- cache helpers -----
    @property
    def mel_basis(self) -> np.ndarray:
        if self._mel_basis is None:
            self._mel_basis = make_mel_basis(self.cfg)
        return self._mel_basis

    def _cache_get(self, cache: OrderedDict, key):
        with self._lock:
            item = cache.get(key)
            if item is not None:
                cache.move_to_end(key)
                return item[0]
        return None

    def _cache_put(self, cache: OrderedDict, key, value: np.ndarray, max_bytes: int, attr: str) -> None:
        nbytes = int(value.nbytes)
        with self._lock:
            old = cache.pop(key, None)
            if old is not None:
                setattr(self, attr, max(0, getattr(self, attr) - old[1]))
            cache[key] = (value, nbytes)
            setattr(self, attr, getattr(self, attr) + nbytes)
            while getattr(self, attr) > max_bytes and len(cache) > 1:
                _, (_, old_bytes) = cache.popitem(last=False)
                setattr(self, attr, max(0, getattr(self, attr) - old_bytes))

    def _report(self, message: str) -> None:
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:
                pass

    def _decode_file(self, path: Path) -> np.ndarray:
        cached = self._cache_get(self._file_cache, path)
        if cached is not None:
            return cached
        y = load_audio_mono(path, self.cfg.sample_rate)
        half_budget = max(32, self.cache_mb // 2) * 1024 * 1024
        self._cache_put(self._file_cache, path, y, half_budget, "_file_cache_bytes")
        return y

    def _clip_from_file(self, path: Path, start: int) -> np.ndarray:
        wave = self._decode_file(path)
        n = self.cfg.num_samples
        clip = np.zeros(n, dtype=np.float32)
        if 0 <= start < len(wave):
            segment = wave[start:start + n]
            clip[:len(segment)] = segment
        peak = float(np.max(np.abs(clip))) if clip.size else 0.0
        if peak > 1e-7:
            clip /= peak
        return clip

    # ----- public clip/mel access -----
    def load_clip(self, index: int, peak_normalize: bool = True) -> np.ndarray:
        """Return the peak-normalised mono waveform for a clip."""
        if not (0 <= index < len(self.clips)):
            raise IndexError(f"Clip index {index} out of range for {len(self.clips)} clips.")
        path, start = self.clips[index]
        try:
            clip = self._clip_from_file(path, start)
        except Exception as exc:
            self._bad_indices.add(index)
            raise AudioDecodeError(
                f"Clip {index} from '{path.name}' could not be decoded: {exc}"
            ) from exc
        if not peak_normalize:
            # `_clip_from_file` already normalises; recover approximate original scale is not needed.
            return clip
        return clip

    def get_logmel_db(self, index: int) -> np.ndarray:
        if not (0 <= index < len(self.clips)):
            raise IndexError(f"Clip index {index} out of range for {len(self.clips)} clips.")
        cached = self._cache_get(self._mel_cache, index)
        if cached is not None:
            return cached
        wave = self.load_clip(index)
        try:
            db = waveform_to_logmel(wave, self.cfg, self.mel_basis)
        except Exception as exc:
            raise DatasetError(f"Mel-spectrogram extraction failed for clip {index}: {exc}") from exc
        expected = self.cfg.num_frames
        if db.shape[1] != expected:
            # Extremely defensive: pad/crop to the fixed frame count.
            if db.shape[1] < expected:
                db = np.pad(db, ((0, 0), (0, expected - db.shape[1])), mode="edge")
            else:
                db = db[:, :expected]
        db = np.ascontiguousarray(db, dtype=np.float32)
        max_bytes = max(64, self.cache_mb // 2) * 1024 * 1024
        self._cache_put(self._mel_cache, index, db, max_bytes, "_mel_cache_bytes")
        return db

    def set_normalization(self, mean: float, std: float) -> None:
        self.norm_mean = float(mean)
        self.norm_std = max(float(std), 1e-4)

    def compute_normalization(self, max_clips: int = 96) -> Tuple[float, float]:
        if len(self) == 0:
            raise DatasetError(
                "Cannot compute normalization statistics on an empty dataset. "
                "Fix: load a folder with readable audio files first."
            )
        n = len(self)
        count = min(n, max(1, int(max_clips)))
        indices = sorted(set(int(round(i * (n - 1) / max(count - 1, 1))) for i in range(count)))
        total = 0.0
        total_sq = 0.0
        values = 0
        for idx in indices:
            try:
                db = self.get_logmel_db(idx)
            except Exception:
                continue
            arr = db.astype(np.float64)
            total += float(arr.sum())
            total_sq += float(np.square(arr).sum())
            values += int(arr.size)
        if values == 0:
            raise DatasetError(
                "None of the audio files could be decoded. "
                "Fix: check that files are valid WAV/MP3/FLAC/OGG audio, or use 'Generate Dummy Synth Dataset'."
            )
        mean = total / values
        var = max(total_sq / values - mean * mean, 1e-4)
        std = max(math.sqrt(var), 1e-3)
        self.set_normalization(mean, std)
        return mean, std

    def matches(self, cfg: MelConfig, overlap: float) -> bool:
        return self.cfg == cfg and abs(self.overlap - float(overlap)) < 1e-6

    def clear_caches(self) -> None:
        with self._lock:
            self._file_cache.clear()
            self._mel_cache.clear()
            self._file_cache_bytes = 0
            self._mel_cache_bytes = 0

    # ----- Dataset protocol -----
    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> torch.Tensor:
        if len(self) == 0:
            raise DatasetError("Dataset is empty. Fix: load audio files before training.")
        try:
            db = self.get_logmel_db(index)
        except Exception as first_exc:
            # A corrupt/deleted file discovered after scanning: fall back to a readable neighbour.
            chosen = None
            for offset in range(1, min(len(self), 16) + 1):
                j = (int(index) + offset) % len(self)
                if j in self._bad_indices:
                    continue
                try:
                    chosen = self.get_logmel_db(j)
                    break
                except Exception:
                    continue
            if chosen is None:
                raise DatasetError(
                    "Every previewed clip failed to decode. "
                    "Fix: verify the audio files are not corrupt, then scan the folder again. "
                    f"Details: {first_exc}"
                ) from first_exc
            self.decode_failures += 1
            self._report(f"Warning: clip {index} could not be decoded ({first_exc}); using neighbor clip {j}.")
            db = chosen
        norm = normalize_logmel(db, self.norm_mean, self.norm_std)
        return torch.from_numpy(np.ascontiguousarray(norm[None, :, :], dtype=np.float32))


# ---------------------------------------------------------------------------
# Dummy synth dataset
# ---------------------------------------------------------------------------

def _fade_edges(y: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(y) // 2)
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def _finish_clip(y: np.ndarray, sr: int, peak: float = 0.9) -> np.ndarray:
    y = np.nan_to_num(np.asarray(y, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    _fade_edges(y, sr, 8.0)
    m = float(np.max(np.abs(y))) if y.size else 0.0
    if m > 1e-7:
        y = y * (peak / m)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _synth_sweep(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    dur = n / float(sr)
    direction_up = bool(rng.integers(0, 2))
    base = float(np.exp(rng.uniform(np.log(90.0), np.log(900.0))))
    ratio = float(rng.choice([2.0, 3.0, 4.0, 6.0, 8.0])) if direction_up else float(rng.choice([0.5, 0.33, 0.25, 0.17]))
    f0 = base
    f1 = float(np.clip(base * ratio, 60.0, min(sr * 0.42, 7000.0)))
    if abs(np.log(f1 / f0)) < 1e-3:
        phase = 2.0 * np.pi * f0 * t
    else:
        k = np.log(f1 / f0)
        phase = 2.0 * np.pi * f0 * dur / k * (np.exp(k * t / dur) - 1.0)
    # Gentle vibrato + a second harmonic make the sweep more voice-like.
    vib_rate = float(rng.uniform(4.0, 8.0))
    vib_depth = float(rng.uniform(0.05, 0.35)) * np.sin(2.0 * np.pi * vib_rate * t)
    phase = phase + vib_depth
    harmonic = float(rng.uniform(0.15, 0.4))
    y = np.sin(phase) + harmonic * np.sin(2.0 * phase + 0.4) + 0.08 * np.sin(3.0 * phase + 1.1)
    # Optional soft chirp layer an octave away.
    if rng.random() < 0.5:
        y += 0.25 * np.sin(0.5 * phase + 0.7)
    env = np.ones(n, dtype=np.float32)
    a = int(sr * rng.uniform(0.01, 0.06))
    r = int(sr * rng.uniform(0.06, 0.2))
    if a > 1:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 1:
        env[-r:] = np.linspace(1.0, 0.0, r, dtype=np.float32)
    # Slow swell
    env *= 0.65 + 0.35 * np.sin(np.pi * np.clip(t / dur, 0, 1)) ** float(rng.uniform(0.5, 1.5))
    return (y * env).astype(np.float32)


def _synth_chord(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    dur = n / float(sr)
    root_midi = int(rng.integers(45, 66))
    qualities = [[0, 4, 7], [0, 3, 7], [0, 5, 7], [0, 4, 7, 11], [0, 3, 7, 10],
                 [0, 4, 7, 14], [0, 7, 12], [0, 3, 7, 12]]
    intervals = qualities[int(rng.integers(0, len(qualities)))]
    y = np.zeros(n, dtype=np.float32)
    for j, iv in enumerate(intervals):
        midi = root_midi + iv
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        if freq > sr * 0.4:
            continue
        detune = float(rng.uniform(-0.004, 0.004))
        f = freq * (1.0 + detune)
        delay = int(sr * rng.uniform(0.0, 0.05))
        tt = np.maximum(t - delay / float(sr), 0.0)
        gate = (t >= delay / float(sr)).astype(np.float32)
        vib = 0.004 * np.sin(2.0 * np.pi * float(rng.uniform(3.5, 6.0)) * t + rng.uniform(0, 6.28))
        ph = 2.0 * np.pi * f * tt + vib * 2.0 * np.pi * f * 0.08
        voice = np.sin(ph) + 0.28 * np.sin(2.0 * ph + 0.3) + 0.10 * np.sin(3.0 * ph + 0.9)
        voice *= gate.astype(np.float32)
        amp = 1.0 / (1.0 + 0.25 * j) * float(rng.uniform(0.8, 1.15))
        y += amp * voice.astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    a = int(sr * rng.uniform(0.015, 0.09))
    r = int(sr * rng.uniform(0.08, 0.3))
    if a > 1:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 1:
        env[-r:] = np.linspace(1.0, 0.0, r, dtype=np.float32)
    trem_rate = float(rng.uniform(0.0, 5.0))
    trem = 1.0 + (0.12 * np.sin(2.0 * np.pi * trem_rate * t) if trem_rate > 0.2 else 0.0)
    env *= (0.75 + 0.25 * np.exp(-t / max(dur * 0.5, 1e-3))) * trem
    return (y * env).astype(np.float32)


def _synth_noise_bursts(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    y = np.zeros(n, dtype=np.float32)
    dur = n / float(sr)
    n_bursts = int(rng.integers(3, 7))
    # Create well-separated, slightly irregular bursts.
    slots = np.linspace(0.0, max(dur - 0.12, 0.05), n_bursts)
    jitter = float(dur / max(n_bursts, 1)) * 0.18
    for slot in slots:
        start_t = float(np.clip(slot + rng.uniform(-jitter, jitter), 0.0, max(dur - 0.04, 0.01)))
        bdur = float(min(rng.uniform(0.05, 0.24), dur - start_t))
        blen = max(64, int(bdur * sr))
        center = float(np.exp(rng.uniform(np.log(280.0), np.log(min(5200.0, sr * 0.4)))))
        frac = float(rng.uniform(0.25, 0.7))
        lo = max(25.0, center * (1.0 - frac * 0.5))
        hi = min(sr * 0.48, max(lo * 1.3, center * (1.0 + frac * 0.5)))
        try:
            sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
            noise = signal.sosfilt(sos, rng.standard_normal(blen)).astype(np.float32)
        except Exception:
            noise = rng.standard_normal(blen).astype(np.float32)
        tau = float(rng.uniform(0.015, 0.09))
        burst_t = np.arange(blen, dtype=np.float32) / float(sr)
        env = np.exp(-burst_t / tau)
        attack = max(2, int(0.003 * sr))
        if attack < blen:
            env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        release = max(2, int(0.008 * sr))
        if release < blen:
            env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
        start_i = int(start_t * sr)
        end_i = min(n, start_i + blen)
        seg = noise[:end_i - start_i] * env[:end_i - start_i] * float(rng.uniform(0.7, 1.0))
        y[start_i:end_i] += seg.astype(np.float32)
    # Quiet sustained airy pad for spectral context.
    pad_freq = float(np.exp(rng.uniform(np.log(110.0), np.log(440.0))))
    tt = np.arange(n, dtype=np.float32) / float(sr)
    y += 0.05 * np.sin(2.0 * np.pi * pad_freq * tt) * np.hanning(n).astype(np.float32)
    return y


def synth_clip(kind: str, rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    if kind == "sweep":
        y = _synth_sweep(rng, n, sr)
    elif kind == "chord":
        y = _synth_chord(rng, n, sr)
    elif kind == "noise":
        y = _synth_noise_bursts(rng, n, sr)
    else:
        raise ValueError(f"Unknown synth kind: {kind}")
    return _finish_clip(y, sr, peak=0.9)


def generate_dummy_dataset(
    output_dir: Path | str,
    cfg: MelConfig,
    count: int = 64,
    seed: int = 1337,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> List[Path]:
    """Create varied sine-sweep, chord, and filtered-noise clips for immediate testing."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("synth_*.wav"):
        try:
            old.unlink()
        except OSError:
            pass
    count = max(1, int(count))
    kinds = ("sweep", "chord", "noise")
    paths: List[Path] = []
    n = cfg.num_samples
    for i in range(count):
        if should_cancel is not None and should_cancel():
            break
        kind = kinds[i % len(kinds)]
        rng = np.random.default_rng(int(seed) + i * 1009 + len(kind))
        y = synth_clip(kind, rng, n, cfg.sample_rate)
        path = out / f"synth_{i:03d}_{kind}.wav"
        save_wav(path, y, cfg.sample_rate, subtype="PCM_16")
        paths.append(path)
        if progress_cb is not None:
            try:
                progress_cb(i + 1, count, path.name)
            except Exception:
                pass
    return paths


# ---------------------------------------------------------------------------
# Preview plotting (works with both TkAgg and Agg canvases)
# ---------------------------------------------------------------------------

def _style_plot_axis(ax) -> None:
    ax.set_facecolor(PLOT_AXES_BG)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PLOT_MUTED, labelsize=8, length=3, width=0.7)
    ax.xaxis.label.set_color(PLOT_MUTED)
    ax.yaxis.label.set_color(PLOT_MUTED)
    ax.title.set_color(PLOT_FG)
    ax.grid(True, color=PLOT_GRID, linewidth=0.5, alpha=0.7)


def draw_placeholder_figure(fig: Figure, message: str) -> None:
    fig.clear()
    fig.patch.set_facecolor(PLOT_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(PLOT_AXES_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.5, 0.5, message, ha="center", va="center", color=PLOT_MUTED,
            fontsize=10, transform=ax.transAxes, wrap=True)


def draw_audio_figure(
    fig: Figure,
    waveform: np.ndarray,
    logmel_db: np.ndarray,
    sr: int,
    hop_length: int,
    title: str = "Audio preview",
) -> None:
    """Draw a waveform (top) and log-mel spectrogram (bottom) into a matplotlib Figure."""
    fig.clear()
    fig.patch.set_facecolor(PLOT_BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.25], hspace=0.50,
                          left=0.105, right=0.90, top=0.88, bottom=0.13)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y = np.asarray(waveform, dtype=np.float32).reshape(-1)
    step = max(1, len(y) // 6000)
    ys = y[::step]
    ts = np.arange(len(ys), dtype=np.float32) * (step / float(sr))
    _style_plot_axis(ax1)
    ax1.plot(ts, ys, color=PLOT_ACCENT, linewidth=0.75, alpha=0.95)
    ax1.set_xlim(0.0, max(len(y) / float(sr), 1e-3))
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Amplitude", fontsize=8)
    ax1.set_title(title, loc="left", fontsize=10, fontweight="bold", color=PLOT_FG, pad=7)
    ax1.grid(True, color=PLOT_GRID, linewidth=0.45, alpha=0.55)
    ax1.tick_params(labelbottom=False)

    db = np.asarray(logmel_db, dtype=np.float32)
    _style_plot_axis(ax2)
    ax2.grid(False)
    if db.ndim == 2 and db.size > 0:
        db = np.nan_to_num(db, nan=MIN_DB, posinf=MAX_DB, neginf=MIN_DB)
        lo = float(np.percentile(db, 4.0))
        hi = float(np.percentile(db, 99.6))
        if hi - lo < 8.0:
            hi = lo + 8.0
        frames = db.shape[1]
        duration = frames * float(hop_length) / float(sr)
        im = ax2.imshow(
            db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=[0.0, duration, 0.0, float(db.shape[0])],
            vmin=lo,
            vmax=hi,
            interpolation="nearest",
        )
        ax2.set_xlim(0.0, duration)
        ax2.set_ylim(0.0, float(db.shape[0]))
        ax2.set_xlabel("Time (s)", fontsize=8)
        ax2.set_ylabel("Mel bin", fontsize=8)
        cbar = fig.colorbar(im, ax=ax2, pad=0.018, fraction=0.038)
        cbar.ax.tick_params(colors=PLOT_MUTED, labelsize=7, length=2)
        cbar.set_label("dB", color=PLOT_MUTED, fontsize=8)
        cbar.outline.set_edgecolor("#30363d")
    else:
        ax2.text(0.5, 0.5, "No spectrogram data", ha="center", va="center",
                 color=PLOT_MUTED, transform=ax2.transAxes)


def save_audio_preview_png(
    path: Path | str,
    waveform: np.ndarray,
    logmel_db: np.ndarray,
    sr: int,
    hop_length: int,
    title: str = "MiniAudioFM preview",
    dpi: int = 110,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(8.8, 4.8), dpi=dpi, facecolor=PLOT_BG)
    draw_audio_figure(fig, waveform, logmel_db, sr, hop_length, title=title)
    fig.savefig(str(path), facecolor=fig.get_facecolor(), dpi=dpi)
    fig.clear()
    return path


if __name__ == "__main__":
    # Quick self-test: python dataset.py
    cfg = MelConfig(sample_rate=16000, n_mels=80, clip_seconds=2.0)
    rng = np.random.default_rng(0)
    t = np.arange(cfg.num_samples, dtype=np.float32) / cfg.sample_rate
    sig = (0.6 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
    db = waveform_to_logmel(sig, cfg)
    print("logmel shape:", db.shape, "range:", float(db.min()), float(db.max()))
    rec = griffin_lim_from_logmel(db, cfg, griffin_lim_iters=32, seed=1)
    db2 = waveform_to_logmel(rec, cfg)
    rel = float(np.linalg.norm(np.sqrt(10 ** (db / 10)) - np.sqrt(10 ** (db2 / 10))) /
                np.linalg.norm(np.sqrt(10 ** (db / 10))))
    print("reconstructed waveform:", rec.shape, "peak:", float(np.max(np.abs(rec))), "mel rel err:", round(rel, 4))
    print("clip starts 0%:", compute_clip_starts(1000, 300, 0.0))
    print("clip starts 50%:", compute_clip_starts(1000, 300, 0.5))
