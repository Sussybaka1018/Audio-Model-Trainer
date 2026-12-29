"""MiniAudioFM - a self-contained Tkinter desktop app for training tiny rectified-flow
audio generators on log-mel spectrograms, entirely from scratch (no pretrained models).

Run:
    python app.py
"""

from __future__ import annotations

import math
import os
import queue
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tkinter.font as tkfont

from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from dataset import (
    AudioClipDataset,
    CLIP_SECONDS_CHOICES,
    MEL_BIN_CHOICES,
    MelConfig,
    OVERLAP_PERCENT_CHOICES,
    PLOT_AXES_BG,
    PLOT_BG,
    SAMPLE_RATES,
    DatasetError,
    draw_audio_figure,
    draw_placeholder_figure,
    generate_dummy_dataset,
    save_wav,
)
from model import PRESET_NAMES
from trainer import (
    TrainingRequest,
    checkpoint_info,
    device_banner,
    format_duration,
    generate_clips,
    load_checkpoint,
    run_training,
)

if os.name == "nt":
    import winsound
else:  # pragma: no cover - the target platform is Windows 11
    winsound = None


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

APP_NAME = "MiniAudioFM"
BG = "#0b0f14"
HEADER_BG = "#0d131c"
PANEL = "#111720"
CARD = "#151b24"
CARD_ALT = "#1b2432"
FIELD_BG = "#0b1017"
BORDER = "#273244"
TEXT = "#e6edf3"
MUTED = "#8b98a9"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#22c55e"
WARNING = "#f59e0b"
DANGER = "#ef4444"
DISABLED_BG = "#19212d"
DISABLED_FG = "#5c6b80"

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"
LOG_COLORS = {
    "info": "#c9d1d9",
    "success": "#4ade80",
    "warning": "#fbbf24",
    "error": "#f87171",
    "debug": "#8b98a9",
    "ts": "#5c6b80",
}


def _pil_resample():
    return getattr(Image, "Resampling", Image).LANCZOS


class ImagePanel(tk.Canvas):
    """Canvas that shows a scaled PIL image or a centered placeholder message."""

    def __init__(self, master, height: int = 180, **kwargs):
        super().__init__(master, bg=PLOT_AXES_BG, highlightthickness=0, bd=0, height=height, **kwargs)
        self._pil = None
        self._message = ""
        self._photo = None
        self.bind("<Configure>", lambda _e: self._redraw())

    def show_message(self, message: str) -> None:
        self._pil = None
        self._message = message
        self._redraw()

    def show_pil(self, image: Optional[Image.Image]) -> None:
        self._pil = image.copy() if image is not None else None
        self._message = ""
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 20)
        h = max(self.winfo_height(), 20)
        if self._pil is not None:
            try:
                img = self._pil.copy()
                img.thumbnail((max(w - 6, 1), max(h - 6, 1)), _pil_resample())
                self._photo = ImageTk.PhotoImage(img)
                self.create_image(w // 2, h // 2, image=self._photo, anchor="center")
            except Exception:
                self.create_text(w // 2, h // 2, text="Preview image could not be displayed",
                                 fill=MUTED, font=(FONT_UI, 9), justify="center", width=max(100, w - 32))
        elif self._message:
            self.create_text(w // 2, h // 2, text=self._message, fill=MUTED,
                             font=(FONT_UI, 9), justify="center", width=max(140, w - 40))


class AudioPlayer:
    """Single shared WAV playback controller built on Windows winsound."""

    def __init__(self, root: tk.Tk, on_status):
        self.root = root
        self.on_status = on_status
        self.current_path: Optional[Path] = None
        self._timer = None

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            try:
                self.root.after_cancel(self._timer)
            except Exception:
                pass
            self._timer = None

    def play(self, path, label: str) -> None:
        p = Path(path)
        if not p.exists():
            raise RuntimeError(
                f"Audio file not found: {p}\nFix: generate or load the preview again, then press Play."
            )
        if os.name != "nt" or winsound is None:
            raise RuntimeError(
                "Audio playback uses Windows winsound and is only available on Windows.\n"
                "Fix: run MiniAudioFM on Windows 11, or open the generated WAV/PNG files manually."
            )
        self._cancel_timer()
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        try:
            winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception as exc:
            raise RuntimeError(
                f"Windows could not play '{p.name}'. The file may be in use or audio output is unavailable.\n"
                f"Fix: try Stop, then Play again, and check your default playback device. Details: {exc}"
            ) from exc
        duration = 0.0
        try:
            import soundfile as sf
            info = sf.info(str(p))
            duration = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
        except Exception:
            pass
        self.current_path = p
        self.on_status(f"Playing: {label} ({duration:.1f}s)" if duration > 0 else f"Playing: {label}", "playing")
        delay_ms = int((duration + 0.35) * 1000) if duration > 0 else 5000
        self._timer = self.root.after(max(delay_ms, 400), self._finished)

    def _finished(self) -> None:
        self._timer = None
        self.current_path = None
        self.on_status("Playback finished", "idle")

    def stop(self) -> None:
        self._cancel_timer()
        if os.name == "nt" and winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        was_playing = self.current_path is not None
        self.current_path = None
        if was_playing:
            self.on_status("Playback stopped", "idle")


class Card(tk.Frame):
    """Dark bordered panel with an inner padded body."""

    def __init__(self, master, title: Optional[str] = None, subtitle: Optional[str] = None, **kwargs):
        super().__init__(master, bg=CARD, highlightbackground=BORDER, highlightthickness=1, bd=0, **kwargs)
        self.outer = tk.Frame(self, bg=CARD)
        self.outer.pack(fill="both", expand=True, padx=14, pady=12)
        self.header = None
        if title:
            self.header = tk.Frame(self.outer, bg=CARD)
            self.header.pack(fill="x", pady=(0, 8))
            tk.Label(self.header, text=title, bg=CARD, fg=TEXT, font=(FONT_UI, 11, "bold"),
                     anchor="w").pack(side="left")
            if subtitle:
                tk.Label(self.header, text=subtitle, bg=CARD, fg=MUTED, font=(FONT_UI, 9),
                         anchor="w").pack(side="left", padx=(10, 0), pady=(2, 0))
        self.body = tk.Frame(self.outer, bg=CARD)
        self.body.pack(fill="both", expand=True)


def _label(parent, text="", *, bg=CARD, fg=TEXT, size=10, bold=False, **kwargs) -> tk.Label:
    font = (FONT_UI, size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=font, **kwargs)


def _apply_styles(root: tk.Tk) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(".", background=BG, foreground=TEXT, font=(FONT_UI, 10),
                    borderwidth=0, focuscolor=BG, troughcolor=FIELD_BG)
    style.configure("TFrame", background=BG)

    # Buttons
    style.configure("TButton", background="#243044", foreground=TEXT, padding=(12, 7),
                    borderwidth=0, relief="flat", font=(FONT_UI, 10, "bold"), focusthickness=0)
    style.map("TButton",
              background=[("disabled", DISABLED_BG), ("pressed", "#1b2638"), ("active", "#2f3e56")],
              foreground=[("disabled", DISABLED_FG)])
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff")
    style.map("Accent.TButton",
              background=[("disabled", "#1c2d48"), ("pressed", "#1d4ed8"), ("active", ACCENT_HOVER)],
              foreground=[("disabled", "#68788f")])
    style.configure("Success.TButton", background="#15803d", foreground="#ffffff")
    style.map("Success.TButton",
              background=[("disabled", "#16281d"), ("pressed", "#166534"), ("active", "#16a34a")],
              foreground=[("disabled", "#68788f")])
    style.configure("Danger.TButton", background="#7f1d1d", foreground="#fecaca")
    style.map("Danger.TButton",
              background=[("disabled", "#2a1c1f"), ("pressed", "#991b1b"), ("active", "#b91c1c")],
              foreground=[("disabled", "#786368")])

    # Inputs
    style.configure("TEntry", fieldbackground=FIELD_BG, foreground=TEXT, insertcolor=TEXT,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=5)
    style.map("TEntry",
              bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)],
              fieldbackground=[("disabled", "#11161f")], foreground=[("disabled", MUTED)])
    style.configure("TCombobox", fieldbackground=FIELD_BG, background=CARD_ALT, foreground=TEXT,
                    arrowcolor=TEXT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    padding=4, selectbackground=FIELD_BG, selectforeground=TEXT)
    style.map("TCombobox",
              fieldbackground=[("readonly", FIELD_BG), ("disabled", "#11161f")],
              foreground=[("readonly", TEXT), ("disabled", MUTED)],
              background=[("active", CARD_ALT), ("disabled", CARD)],
              arrowcolor=[("disabled", MUTED), ("active", TEXT)],
              bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)],
              selectbackground=[("readonly", FIELD_BG)], selectforeground=[("readonly", TEXT)])
    style.configure("TSpinbox", fieldbackground=FIELD_BG, background=CARD_ALT, foreground=TEXT,
                    arrowcolor=TEXT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    padding=4, insertcolor=TEXT, selectbackground=FIELD_BG, selectforeground=TEXT)
    style.map("TSpinbox",
              fieldbackground=[("disabled", "#11161f"), ("readonly", FIELD_BG)],
              foreground=[("disabled", MUTED)],
              arrowcolor=[("disabled", MUTED), ("active", TEXT)],
              bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)])

    # Notebook tabs
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(14, 8, 14, 0))
    style.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(20, 9),
                    borderwidth=0, font=(FONT_UI, 10, "bold"), focuscolor=BG)
    style.map("TNotebook.Tab",
              background=[("selected", CARD), ("active", PANEL)],
              foreground=[("selected", TEXT), ("active", TEXT)],
              padding=[("selected", (20, 9))])

    # Progress bars
    for name in ("Train", "Gen"):
        style.configure(f"{name}.Horizontal.TProgressbar", troughcolor=FIELD_BG, background=ACCENT,
                        bordercolor=FIELD_BG, lightcolor=ACCENT, darkcolor=ACCENT, thickness=9)

    # Slider
    style.configure("Horizontal.TScale", background=CARD, troughcolor=FIELD_BG, bordercolor=BORDER,
                    lightcolor=ACCENT, darkcolor=ACCENT)
    style.map("Horizontal.TScale", background=[("active", CARD_ALT), ("disabled", CARD)],
              troughcolor=[("disabled", "#121821")])

    # Checkbutton
    style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT, focuscolor=CARD,
                    font=(FONT_UI, 10))
    style.map("Card.TCheckbutton", background=[("active", CARD)],
              indicatorcolor=[("selected", ACCENT), ("!selected", FIELD_BG)],
              foreground=[("disabled", MUTED)])

    # Scrollbar
    style.configure("Vertical.TScrollbar", background=CARD_ALT, troughcolor=CARD, bordercolor=CARD,
                    arrowcolor=MUTED, lightcolor=CARD_ALT, darkcolor=CARD_ALT, gripcount=0)
    style.map("Vertical.TScrollbar", background=[("active", BORDER), ("pressed", ACCENT)])

    # Combobox dropdown list colors (classic Tk listbox)
    root.option_add("*TCombobox*Listbox.background", FIELD_BG)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", (FONT_UI, 10))


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class MiniAudioFMApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MiniAudioFM - Rectified Flow Audio Generator")
        self.root.geometry("1380x900")
        self.root.minsize(1140, 760)
        self.root.configure(bg=BG)
        try:
            self.root.tk.call("tk", "scaling", max(1.0, self.root.winfo_fpixels("1i") / 72.0))
        except Exception:
            pass

        self.app_dir = Path(__file__).resolve().parent
        self.checkpoints_dir = self.app_dir / "checkpoints"
        self.previews_dir = self.app_dir / "previews"
        self.outputs_dir = self.app_dir / "outputs"
        self.dummy_dir = self.app_dir / "dummy_synth_dataset"
        self.temp_dir = Path(tempfile.gettempdir()) / "MiniAudioFM"
        for d in (self.checkpoints_dir, self.previews_dir, self.outputs_dir, self.temp_dir):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

        _apply_styles(self.root)
        self._configure_fonts()

        # Shared settings variables
        self.var_sample_rate = tk.StringVar(value="16000")
        self.var_mel_bins = tk.StringVar(value="80")
        self.var_clip_seconds = tk.StringVar(value="2")
        self.var_overlap = tk.StringVar(value="0")
        self.var_preset = tk.StringVar(value="Tiny")
        self.var_precision = tk.StringVar(value="auto")
        self.var_epochs = tk.StringVar(value="20")
        self.var_batch_size = tk.StringVar(value="16")
        self.var_grad_accum = tk.StringVar(value="1")
        self.var_seed = tk.StringVar(value="42")
        self.var_lr = tk.StringVar(value="0.0003")
        self.var_weight_decay = tk.StringVar(value="0.0001")
        self.var_scheduler = tk.StringVar(value="cosine")
        self.var_warmup = tk.StringVar(value="50")
        self.var_ckpt_every = tk.StringVar(value="5")
        self.var_preview_every = tk.StringVar(value="2")
        self.var_resume_path = tk.StringVar(value="")
        self.var_folder = tk.StringVar(value="")
        self.var_dummy_count = tk.StringVar(value="64")
        self.var_gen_ckpt = tk.StringVar(value="")
        self.var_gen_seed = tk.StringVar(value="42")
        self.var_gen_steps = tk.StringVar(value="16")
        self.var_gen_gl = tk.StringVar(value="32")
        self.var_gen_clips = tk.StringVar(value="2")
        self.var_gen_png = tk.BooleanVar(value=True)

        # Cross-thread event queue
        self._events: "queue.Queue[tuple]" = queue.Queue()
        self._closing = False
        self._suppress_config = False

        # Dataset state
        self.dataset: Optional[AudioClipDataset] = None
        self._scan_seq = 0
        self._preview_seq = 0
        self._synth_seq = 0
        self._preview_debounce = None
        self._pending_preview_idx = 0
        self._preview_waveform = None
        self._preview_db = None
        self._preview_wav: Optional[Path] = None
        self._last_ds_temp_wav: Optional[Path] = None
        self._scan_busy = False
        self._synth_busy = False

        # Training state
        self.train_active = False
        self.train_paused = False
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self._train_state = "idle"
        self._latest_train_preview_wav: Optional[str] = None
        self._last_progress: Optional[Dict] = None
        self._loss_history: List[Dict] = []
        self._train_pil: Optional[Image.Image] = None

        # Generation state
        self.gen_active = False
        self.gen_cancel_event = threading.Event()
        self.gen_results: List[Dict] = []
        self._geninfo_show_errors = False

        self._build_layout()
        self._install_traces()

        self.player = AudioPlayer(self.root, self._on_player_status)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._poll_events)
        self._init_existing_checkpoint()

    # ------------------------------------------------------------------ fonts
    def _configure_fonts(self) -> None:
        families = set(tkfont.families(self.root))
        global FONT_UI, FONT_MONO
        if "Segoe UI" not in families and "Segoe UI" == FONT_UI:
            FONT_UI = "Arial" if "Arial" in families else "TkDefaultFont"
        if "Consolas" not in families and FONT_MONO == "Consolas":
            FONT_MONO = "Courier New" if "Courier New" in families else "TkFixedFont"
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name).configure(family=FONT_UI, size=10)
            except Exception:
                pass

    # ------------------------------------------------------------------ layout
    def _build_layout(self) -> None:
        # Header
        header = tk.Frame(self.root, bg=HEADER_BG, height=66)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        left = tk.Frame(header, bg=HEADER_BG)
        left.pack(side="left", padx=20, pady=10)
        tk.Label(left, text="MiniAudioFM", bg=HEADER_BG, fg=TEXT,
                 font=(FONT_UI, 18, "bold")).pack(side="left")
        tk.Label(left, text="   Rectified Flow Matching  |  Log-Mel U-Net  |  Griffin-Lim",
                 bg=HEADER_BG, fg=MUTED, font=(FONT_UI, 9)).pack(side="left", pady=(9, 0))
        cuda_ok, banner = device_banner()
        badge_bg = "#0f2419" if cuda_ok else "#2a1f0d"
        badge_fg = "#6ee7a0" if cuda_ok else "#fbbf24"
        self.device_badge = tk.Label(header, text="  " + banner + "  ", bg=badge_bg, fg=badge_fg,
                                     font=(FONT_UI, 9, "bold"), padx=8, pady=5)
        self.device_badge.pack(side="right", padx=20, pady=16)

        # Footer
        footer = tk.Frame(self.root, bg=HEADER_BG, height=28)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        tk.Frame(footer, bg=BORDER, height=1).pack(fill="x", side="top")
        self.footer_status = tk.Label(footer, text="Ready", bg=HEADER_BG, fg=MUTED,
                                      font=(FONT_UI, 9), anchor="w")
        self.footer_status.pack(side="left", padx=14)
        tk.Label(footer, text=f"Project: {self.app_dir}", bg=HEADER_BG, fg=MUTED,
                 font=(FONT_UI, 9), anchor="e").pack(side="right", padx=14)

        # Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)
        self.tab_dataset = ttk.Frame(self.notebook, style="TFrame", padding=(14, 12))
        self.tab_training = ttk.Frame(self.notebook, style="TFrame", padding=(14, 12))
        self.tab_generate = ttk.Frame(self.notebook, style="TFrame", padding=(14, 12))
        self.notebook.add(self.tab_dataset, text="  Dataset  ")
        self.notebook.add(self.tab_training, text="  Training  ")
        self.notebook.add(self.tab_generate, text="  Generate / Inference  ")

        self._build_dataset_tab()
        self._build_training_tab()
        self._build_generate_tab()

    def _combo(self, parent, variable, values, width=9):
        return ttk.Combobox(parent, textvariable=variable, values=[str(v) for v in values],
                            state="readonly", width=width)

    def _spin(self, parent, variable, lo, hi, inc=1, width=8):
        return ttk.Spinbox(parent, from_=lo, to=hi, increment=inc, textvariable=variable,
                           width=width, style="TSpinbox")

    # ------------------------------------------------------------------ Dataset tab
    def _build_dataset_tab(self) -> None:
        tab = self.tab_dataset
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)

        # Folder card
        folder_card = Card(tab)
        folder_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        body = folder_card.body
        body.columnconfigure(1, weight=1)
        _label(body, "Audio folder", bold=True).grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.folder_entry = ttk.Entry(body, textvariable=self.var_folder)
        self.folder_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.btn_browse = ttk.Button(body, text="Browse...", command=self._browse_folder)
        self.btn_browse.grid(row=0, column=2, padx=(0, 8))
        self.btn_scan = ttk.Button(body, text="Scan Folder", style="Accent.TButton", command=self._start_scan)
        self.btn_scan.grid(row=0, column=3)
        _label(body, "Supported: .wav, .mp3, .flac, .ogg (subfolders are scanned too). Files are sliced to mono, "
                      "peak-normalised clips with the settings below.", bg=CARD, fg=MUTED, size=9,
               anchor="w").grid(row=1, column=0, columnspan=4, sticky="w", pady=(7, 0))

        # Shared audio options + dummy synth card
        opt_card = Card(tab, title="Audio settings", subtitle="Shared with the Training tab")
        opt_card.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        body = opt_card.body
        body.columnconfigure(0, weight=1)
        opts = tk.Frame(body, bg=CARD)
        opts.grid(row=0, column=0, sticky="w")

        def add_opt(col, text, var, values, width=8):
            f = tk.Frame(opts, bg=CARD)
            f.grid(row=0, column=col, sticky="w", padx=(0, 16))
            _label(f, text, bg=CARD, fg=MUTED, size=9).pack(anchor="w")
            self._combo(f, var, values, width=width).pack(anchor="w", pady=(3, 0))

        add_opt(0, "Sample rate (Hz)", self.var_sample_rate, SAMPLE_RATES, 8)
        add_opt(1, "Mel bins", self.var_mel_bins, MEL_BIN_CHOICES, 6)
        add_opt(2, "Clip duration (s)", self.var_clip_seconds, [f"{v:g}" for v in CLIP_SECONDS_CHOICES], 6)
        add_opt(3, "Overlap (%)", self.var_overlap, OVERLAP_PERCENT_CHOICES, 6)

        dummy = tk.Frame(body, bg=CARD)
        dummy.grid(row=0, column=1, sticky="e")
        drow = tk.Frame(dummy, bg=CARD)
        drow.pack(anchor="e")
        _label(drow, "Dummy clips", bg=CARD, fg=MUTED, size=9).pack(side="left", padx=(0, 6))
        self.dummy_count_spin = self._spin(drow, self.var_dummy_count, 3, 512, 1, 5)
        self.dummy_count_spin.pack(side="left", padx=(0, 10))
        self.btn_dummy = ttk.Button(drow, text="Generate Dummy Synth Dataset", style="Success.TButton",
                                    command=self._generate_dummy)
        self.btn_dummy.pack(side="left")
        self.synth_status_label = _label(dummy, "Sine sweeps, chords, and filtered-noise bursts - ready in seconds.",
                                         bg=CARD, fg=MUTED, size=9, anchor="e")
        self.synth_status_label.pack(anchor="e", pady=(5, 0))

        # Main area: preview + info
        main = tk.Frame(tab, bg=BG)
        main.grid(row=2, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, minsize=315)
        main.rowconfigure(0, weight=1)

        preview_card = Card(main)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        pbody = preview_card.body
        pbody.rowconfigure(1, weight=1)
        pbody.columnconfigure(0, weight=1)
        phead = tk.Frame(pbody, bg=CARD)
        phead.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        _label(phead, "Waveform & Log-Mel Preview", bold=True, size=11).pack(side="left")
        self.ds_preview_info = _label(phead, "No clip selected", bg=CARD, fg=MUTED, size=9)
        self.ds_preview_info.pack(side="right")

        self.ds_preview_fig = Figure(figsize=(6.2, 3.6), dpi=100, facecolor=PLOT_BG)
        draw_placeholder_figure(
            self.ds_preview_fig,
            "Scan an audio folder or generate the dummy synth dataset\n"
            "to preview a waveform and log-mel spectrogram here.",
        )
        self.ds_preview_canvas = FigureCanvasTkAgg(self.ds_preview_fig, master=pbody)
        ds_canvas_widget = self.ds_preview_canvas.get_tk_widget()
        ds_canvas_widget.configure(bg=PLOT_BG, highlightthickness=0)
        ds_canvas_widget.grid(row=1, column=0, sticky="nsew")
        self.ds_preview_canvas.draw()

        controls = tk.Frame(pbody, bg=CARD)
        controls.grid(row=2, column=0, sticky="ew", pady=(9, 0))
        controls.columnconfigure(0, weight=1)
        self.ds_clip_label = _label(controls, "Clip - / -", bg=CARD, fg=MUTED, size=9, width=12)
        self.ds_clip_label.grid(row=0, column=0, sticky="w")
        self.ds_slider_var = tk.DoubleVar(value=0.0)
        self.ds_slider = ttk.Scale(controls, from_=0, to=1, orient="horizontal",
                                   variable=self.ds_slider_var, command=self._on_clip_slider)
        self.ds_slider.grid(row=0, column=1, sticky="ew", padx=(4, 12))
        controls.columnconfigure(1, weight=1)
        self.btn_play_sample = ttk.Button(controls, text="Play Sample", style="Accent.TButton",
                                          command=self._play_dataset_preview)
        self.btn_play_sample.grid(row=0, column=2, padx=(0, 6))
        ttk.Button(controls, text="Stop", command=self._stop_playback).grid(row=0, column=3)
        self.ds_preview_status = _label(pbody, "", bg=CARD, fg=MUTED, size=9, anchor="w")
        self.ds_preview_status.grid(row=3, column=0, sticky="ew", pady=(7, 0))
        self.ds_slider.state(["disabled"])
        self.btn_play_sample.state(["disabled"])

        info_card = Card(main, title="Dataset Info")
        info_card.grid(row=0, column=1, sticky="nsew")
        ibody = info_card.body
        ibody.columnconfigure(0, weight=1)
        ibody.rowconfigure(5, weight=1)
        metrics = tk.Frame(ibody, bg=CARD)
        metrics.grid(row=0, column=0, sticky="ew")
        for c in range(3):
            metrics.columnconfigure(c, weight=1, uniform="metrics")
        self.ds_metric_files = self._metric_box(metrics, 0, "Files found")
        self.ds_metric_clips = self._metric_box(metrics, 1, "Clips loaded")
        self.ds_metric_skipped = self._metric_box(metrics, 2, "Skipped")
        _label(ibody, "Loaded configuration", bg=CARD, fg=MUTED, size=9).grid(row=1, column=0, sticky="w", pady=(12, 2))
        self.ds_config_label = _label(ibody, "-", bg=CARD, fg=TEXT, size=9, anchor="w", justify="left")
        self.ds_config_label.grid(row=2, column=0, sticky="ew")
        self.ds_folder_label = _label(ibody, "Folder: -", bg=CARD, fg=MUTED, size=9, anchor="w",
                                      justify="left", wraplength=280)
        self.ds_folder_label.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        _label(ibody, "Skipped / unreadable files", bg=CARD, fg=MUTED, size=9).grid(
            row=4, column=0, sticky="w", pady=(12, 3))
        skip_frame = tk.Frame(ibody, bg=FIELD_BG, highlightbackground=BORDER, highlightthickness=1)
        skip_frame.grid(row=5, column=0, sticky="nsew")
        skip_frame.columnconfigure(0, weight=1)
        skip_frame.rowconfigure(0, weight=1)
        self.ds_skipped_list = tk.Listbox(skip_frame, bg=FIELD_BG, fg="#fca5a5", selectbackground=CARD_ALT,
                                          selectforeground=TEXT, relief="flat", bd=0, highlightthickness=0,
                                          font=(FONT_UI, 9), activestyle="none")
        self.ds_skipped_list.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        sk_scroll = ttk.Scrollbar(skip_frame, orient="vertical", command=self.ds_skipped_list.yview)
        sk_scroll.grid(row=0, column=1, sticky="ns")
        self.ds_skipped_list.configure(yscrollcommand=sk_scroll.set)
        self.ds_skipped_list.insert("end", "No skipped files")
        self.ds_skipped_list.configure(fg=MUTED)

    def _metric_box(self, parent, col, caption):
        box = tk.Frame(parent, bg=FIELD_BG, highlightbackground=BORDER, highlightthickness=1)
        box.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0))
        val = _label(box, "-", bg=FIELD_BG, fg=TEXT, size=16, bold=True)
        val.pack(pady=(7, 0))
        _label(box, caption, bg=FIELD_BG, fg=MUTED, size=8).pack(pady=(0, 7))
        return val

    # ------------------------------------------------------------------ Training tab
    def _build_training_tab(self) -> None:
        tab = self.tab_training
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=0)
        tab.columnconfigure(1, weight=1)

        # Left settings card
        settings = Card(tab)
        settings.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        body = settings.body
        body.columnconfigure(0, weight=1, uniform="train_cols")
        body.columnconfigure(1, weight=1, uniform="train_cols")
        _label(body, "Training Settings", bold=True, size=12).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        def field(row, col, text, make_widget):
            f = tk.Frame(body, bg=CARD)
            f.grid(row=row, column=col, sticky="ew", padx=(0, 12 if col == 0 else 0), pady=4)
            f.columnconfigure(0, weight=1)
            _label(f, text, bg=CARD, fg=MUTED, size=9).grid(row=0, column=0, sticky="w")
            widget = make_widget(f)
            widget.grid(row=1, column=0, sticky="ew", pady=(2, 0))
            return widget

        r = 1
        field(r, 0, "Sample rate (Hz)", lambda p: self._combo(p, self.var_sample_rate, SAMPLE_RATES, 9))
        field(r, 1, "Mel bins", lambda p: self._combo(p, self.var_mel_bins, MEL_BIN_CHOICES, 9))
        r += 1
        field(r, 0, "Clip duration (s)",
              lambda p: self._combo(p, self.var_clip_seconds, [f"{v:g}" for v in CLIP_SECONDS_CHOICES], 9))
        field(r, 1, "Overlap (%)", lambda p: self._combo(p, self.var_overlap, OVERLAP_PERCENT_CHOICES, 9))
        r += 1
        field(r, 0, "Model preset", lambda p: self._combo(p, self.var_preset, PRESET_NAMES, 9))
        field(r, 1, "Precision (mixed precision)",
              lambda p: self._combo(p, self.var_precision, ["auto", "bf16", "fp16", "fp32"], 9))
        r += 1
        field(r, 0, "Epochs", lambda p: self._spin(p, self.var_epochs, 1, 10000, 1, 9))
        field(r, 1, "Batch size", lambda p: self._spin(p, self.var_batch_size, 1, 512, 1, 9))
        r += 1
        field(r, 0, "Gradient accumulation steps", lambda p: self._spin(p, self.var_grad_accum, 1, 128, 1, 9))
        field(r, 1, "Random seed", lambda p: self._spin(p, self.var_seed, 0, 2147483647, 1, 9))
        r += 1
        field(r, 0, "Learning rate (AdamW)", lambda p: ttk.Entry(p, textvariable=self.var_lr))
        field(r, 1, "Weight decay", lambda p: ttk.Entry(p, textvariable=self.var_weight_decay))
        r += 1
        field(r, 0, "LR scheduler", lambda p: self._combo(p, self.var_scheduler, ["cosine", "constant"], 9))
        field(r, 1, "Warmup steps", lambda p: self._spin(p, self.var_warmup, 0, 1000000, 10, 9))
        r += 1
        field(r, 0, "Save checkpoint every X epochs (0 = final)",
              lambda p: self._spin(p, self.var_ckpt_every, 0, 1000, 1, 9))
        field(r, 1, "Generate preview every X epochs (0 = off)",
              lambda p: self._spin(p, self.var_preview_every, 0, 1000, 1, 9))
        r += 1

        tk.Frame(body, bg=BORDER, height=1).grid(row=r, column=0, columnspan=2, sticky="ew", pady=(8, 8))
        r += 1
        _label(body, "Resume checkpoint (.pt) - leave blank to use checkpoints/latest.pt",
               bg=CARD, fg=MUTED, size=9, anchor="w").grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        res_row = tk.Frame(body, bg=CARD)
        res_row.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(3, 4))
        res_row.columnconfigure(0, weight=1)
        self.resume_entry = ttk.Entry(res_row, textvariable=self.var_resume_path)
        self.resume_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.btn_resume_browse = ttk.Button(res_row, text="Browse...", command=self._browse_resume_checkpoint)
        self.btn_resume_browse.grid(row=0, column=1)
        r += 1
        self.resume_latest_label = _label(body, "Latest checkpoint: none yet", bg=CARD, fg=MUTED, size=9, anchor="w")
        self.resume_latest_label.grid(row=r, column=0, columnspan=2, sticky="w", pady=(0, 6))
        r += 1

        btns = tk.Frame(body, bg=CARD)
        btns.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        for c, w in enumerate((2, 1, 1, 2)):
            btns.columnconfigure(c, weight=w)
        self.btn_train_start = ttk.Button(btns, text="Start Training", style="Accent.TButton",
                                          command=lambda: self._start_training(resume=False))
        self.btn_train_start.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_train_pause = ttk.Button(btns, text="Pause", command=self._toggle_pause)
        self.btn_train_pause.grid(row=0, column=1, sticky="ew", padx=(0, 4))
        self.btn_train_stop = ttk.Button(btns, text="Stop", style="Danger.TButton", command=self._stop_training)
        self.btn_train_stop.grid(row=0, column=2, sticky="ew", padx=(0, 4))
        self.btn_train_resume = ttk.Button(btns, text="Resume", command=lambda: self._start_training(resume=True))
        self.btn_train_resume.grid(row=0, column=3, sticky="ew")
        r += 1
        _label(body, "Checkpoints include weights, optimizer state, epoch, mel config, sample rate and normalization.",
               bg=CARD, fg=MUTED, size=8, anchor="w", justify="left", wraplength=410).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self._set_train_buttons(active=False)

        # Right monitor column
        mon = tk.Frame(tab, bg=BG)
        mon.grid(row=0, column=1, sticky="nsew")
        mon.columnconfigure(0, weight=1)
        mon.rowconfigure(1, weight=3)
        mon.rowconfigure(2, weight=4)

        # Status / progress card
        status_card = Card(mon)
        status_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        sbody = status_card.body
        sbody.columnconfigure(0, weight=1)
        top = tk.Frame(sbody, bg=CARD)
        top.grid(row=0, column=0, sticky="ew")
        self.train_status_label = _label(top, "Idle - configure settings and press Start Training",
                                         bg=CARD, fg=TEXT, size=11, bold=True, anchor="w")
        self.train_status_label.pack(side="left")
        self.train_eta_label = _label(top, "ETA: --", bg=CARD, fg=MUTED, size=9, anchor="e")
        self.train_eta_label.pack(side="right")
        self.train_progress = ttk.Progressbar(sbody, style="Train.Horizontal.TProgressbar",
                                              mode="determinate", maximum=100.0)
        self.train_progress.grid(row=1, column=0, sticky="ew", pady=(8, 9))
        metrics = tk.Frame(sbody, bg=CARD)
        metrics.grid(row=2, column=0, sticky="ew")
        self.train_metrics = {}
        specs = [("Epoch", "epoch"), ("Batch", "batch"), ("Loss", "loss"), ("LR", "lr"), ("Elapsed", "elapsed")]
        for i, (cap, key) in enumerate(specs):
            metrics.columnconfigure(i, weight=1, uniform="tm")
            box = tk.Frame(metrics, bg=CARD_ALT, highlightbackground=BORDER, highlightthickness=1)
            box.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            _label(box, cap, bg=CARD_ALT, fg=MUTED, size=8).pack(anchor="w", padx=8, pady=(5, 0))
            val = _label(box, "--", bg=CARD_ALT, fg=TEXT, size=10, bold=True, anchor="w")
            val.pack(anchor="w", padx=8, pady=(0, 5))
            self.train_metrics[key] = val

        # Loss card
        loss_card = Card(mon, title="Training Loss")
        loss_card.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        self.train_loss_fig = Figure(figsize=(5.5, 2.2), dpi=100, facecolor=CARD)
        self._loss_ax = self.train_loss_fig.add_subplot(111)
        self.train_loss_canvas = FigureCanvasTkAgg(self.train_loss_fig, master=loss_card.body)
        lw = self.train_loss_canvas.get_tk_widget()
        lw.configure(bg=CARD, highlightthickness=0)
        lw.pack(fill="both", expand=True)
        self._draw_loss_plot([])

        # Bottom row: preview + log
        bottom = tk.Frame(mon, bg=BG)
        bottom.grid(row=2, column=0, sticky="nsew")
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)
        bottom.rowconfigure(0, weight=1)

        prev_card = Card(bottom)
        prev_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        pbody = prev_card.body
        pbody.columnconfigure(0, weight=1)
        pbody.rowconfigure(1, weight=1)
        ph = tk.Frame(pbody, bg=CARD)
        ph.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        _label(ph, "Latest Preview", bold=True, size=11).pack(side="left")
        self.train_preview_epoch_label = _label(ph, "no preview yet", bg=CARD, fg=MUTED, size=9)
        self.train_preview_epoch_label.pack(side="right")
        self.train_preview_panel = ImagePanel(pbody, height=140)
        self.train_preview_panel.grid(row=1, column=0, sticky="nsew")
        self.train_preview_panel.show_message("Spectrogram previews appear here every X epochs\nand at the end of training.")
        pfoot = tk.Frame(pbody, bg=CARD)
        pfoot.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        pfoot.columnconfigure(1, weight=1)
        self.btn_play_preview = ttk.Button(pfoot, text="Play Latest Preview", style="Accent.TButton",
                                           command=self._play_latest_train_preview)
        self.btn_play_preview.grid(row=0, column=0, padx=(0, 8))
        self.btn_play_preview.state(["disabled"])
        self.train_preview_file_label = _label(pfoot, "-", bg=CARD, fg=MUTED, size=8, anchor="w")
        self.train_preview_file_label.grid(row=0, column=1, sticky="ew")

        log_card = Card(bottom, title="Training Log")
        log_card.grid(row=0, column=1, sticky="nsew")
        lbody = log_card.body
        lbody.columnconfigure(0, weight=1)
        lbody.rowconfigure(0, weight=1)
        log_frame = tk.Frame(lbody, bg=FIELD_BG, highlightbackground=BORDER, highlightthickness=1)
        log_frame.grid(row=0, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.train_log = tk.Text(log_frame, bg=FIELD_BG, fg=LOG_COLORS["info"], insertbackground=TEXT,
                                 relief="flat", bd=0, highlightthickness=0, wrap="word",
                                 font=(FONT_MONO, 9), padx=8, pady=6, state="disabled", height=8)
        self.train_log.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.train_log.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.train_log.configure(yscrollcommand=log_scroll.set)
        for tag, color in LOG_COLORS.items():
            self.train_log.tag_configure(tag, foreground=color)
        self._append_train_log("Log console ready. Training progress, checkpoints, and errors appear here.", "debug")

    # ------------------------------------------------------------------ Generate tab
    def _build_generate_tab(self) -> None:
        tab = self.tab_generate
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=0)
        tab.columnconfigure(1, weight=1)

        left = Card(tab)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        body = left.body
        body.columnconfigure(0, weight=1, uniform="gen_cols")
        body.columnconfigure(1, weight=1, uniform="gen_cols")
        _label(body, "Generate Audio", bold=True, size=12).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        _label(body, "Checkpoint (.pt)", bg=CARD, fg=MUTED, size=9).grid(row=1, column=0, columnspan=2, sticky="w")
        ck_row = tk.Frame(body, bg=CARD)
        ck_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        ck_row.columnconfigure(0, weight=1)
        self.gen_ckpt_entry = ttk.Entry(ck_row, textvariable=self.var_gen_ckpt)
        self.gen_ckpt_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(ck_row, text="Browse...", command=self._browse_gen_checkpoint).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(ck_row, text="Load", command=lambda: self._inspect_gen_checkpoint(show_error=True)).grid(row=0, column=2)

        self.gen_info_label = _label(body, "Select a checkpoint and click Load to inspect it.",
                                     bg=FIELD_BG, fg=MUTED, size=9, anchor="w", justify="left",
                                     padx=8, pady=7, wraplength=385)
        self.gen_info_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 10))

        def field(row, col, text, make_widget):
            f = tk.Frame(body, bg=CARD)
            f.grid(row=row, column=col, sticky="ew", padx=(0, 12 if col == 0 else 0), pady=4)
            f.columnconfigure(0, weight=1)
            _label(f, text, bg=CARD, fg=MUTED, size=9).grid(row=0, column=0, sticky="w")
            widget = make_widget(f)
            widget.grid(row=1, column=0, sticky="ew", pady=(2, 0))
            return widget

        r = 4
        field(r, 0, "Seed", lambda p: self._spin(p, self.var_gen_seed, 0, 2147483647, 1, 9))
        field(r, 1, "ODE sampling steps (10-25)", lambda p: self._spin(p, self.var_gen_steps, 10, 25, 1, 9))
        r += 1
        field(r, 0, "Griffin-Lim iterations", lambda p: self._spin(p, self.var_gen_gl, 4, 512, 4, 9))
        field(r, 1, "Number of clips", lambda p: self._spin(p, self.var_gen_clips, 1, 32, 1, 9))
        r += 1
        self.chk_save_png = ttk.Checkbutton(body, text="Also save spectrogram .png", style="Card.TCheckbutton",
                                            variable=self.var_gen_png)
        self.chk_save_png.grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 8))
        r += 1
        gbtns = tk.Frame(body, bg=CARD)
        gbtns.grid(row=r, column=0, columnspan=2, sticky="ew")
        gbtns.columnconfigure(0, weight=3)
        gbtns.columnconfigure(1, weight=1)
        self.btn_generate = ttk.Button(gbtns, text="Generate Audio", style="Accent.TButton", command=self._start_generation)
        self.btn_generate.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.btn_gen_cancel = ttk.Button(gbtns, text="Cancel", command=self._cancel_generation)
        self.btn_gen_cancel.grid(row=0, column=1, sticky="ew")
        self.btn_gen_cancel.state(["disabled"])
        r += 1
        self.gen_progress = ttk.Progressbar(body, style="Gen.Horizontal.TProgressbar", mode="determinate", maximum=100.0)
        self.gen_progress.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        r += 1
        self.gen_status_label = _label(body, "Outputs are saved to the outputs/ folder as WAV (+ optional PNG).",
                                       bg=CARD, fg=MUTED, size=9, anchor="w", justify="left", wraplength=390)
        self.gen_status_label.grid(row=r, column=0, columnspan=2, sticky="ew")
        r += 1
        tk.Frame(body, bg=BORDER, height=1).grid(row=r, column=0, columnspan=2, sticky="ew", pady=(10, 8))
        r += 1
        _label(body, "Generated clips (select a row to play)", bold=True).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        list_frame = tk.Frame(body, bg=FIELD_BG, highlightbackground=BORDER, highlightthickness=1)
        list_frame.grid(row=r, column=0, columnspan=2, sticky="nsew", pady=(4, 8))
        body.rowconfigure(r, weight=1)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.gen_listbox = tk.Listbox(list_frame, bg=FIELD_BG, fg=TEXT, selectbackground=ACCENT,
                                      selectforeground="#ffffff", relief="flat", bd=0, highlightthickness=0,
                                      font=(FONT_MONO, 9), activestyle="none", height=6, exportselection=False)
        self.gen_listbox.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.gen_listbox.bind("<Double-Button-1>", lambda _e: self._play_selected_generated())
        self.gen_listbox.bind("<<ListboxSelect>>", self._on_gen_list_select)
        gl_scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.gen_listbox.yview)
        gl_scroll.grid(row=0, column=1, sticky="ns")
        self.gen_listbox.configure(yscrollcommand=gl_scroll.set)
        r += 1
        pbtns = tk.Frame(body, bg=CARD)
        pbtns.grid(row=r, column=0, columnspan=2, sticky="ew")
        self.btn_gen_play = ttk.Button(pbtns, text="Play Selected", style="Accent.TButton",
                                       command=self._play_selected_generated)
        self.btn_gen_play.pack(side="left", padx=(0, 6))
        ttk.Button(pbtns, text="Stop", command=self._stop_playback).pack(side="left", padx=(0, 6))
        ttk.Button(pbtns, text="Open Outputs Folder", command=self._open_outputs_folder).pack(side="left")
        self.btn_gen_play.state(["disabled"])
        r += 1
        _label(body, f"Output folder: {self.outputs_dir}", bg=CARD, fg=MUTED, size=8, anchor="w",
               wraplength=390, justify="left").grid(row=r, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        # Right preview card
        prev = Card(tab)
        prev.grid(row=0, column=1, sticky="nsew")
        pbody = prev.body
        pbody.columnconfigure(0, weight=1)
        pbody.rowconfigure(1, weight=1)
        ph = tk.Frame(pbody, bg=CARD)
        ph.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        _label(ph, "Generated Audio Preview", bold=True, size=11).pack(side="left")
        self.gen_preview_caption = _label(ph, "nothing generated yet", bg=CARD, fg=MUTED, size=9)
        self.gen_preview_caption.pack(side="right")
        self.gen_fig = Figure(figsize=(7.0, 4.6), dpi=100, facecolor=PLOT_BG)
        draw_placeholder_figure(
            self.gen_fig,
            "Generated waveform + log-mel preview will appear here.\n"
            "Pick a checkpoint, set a seed and ODE steps, then press Generate Audio.",
        )
        self.gen_canvas = FigureCanvasTkAgg(self.gen_fig, master=pbody)
        gw = self.gen_canvas.get_tk_widget()
        gw.configure(bg=PLOT_BG, highlightthickness=0)
        gw.grid(row=1, column=0, sticky="nsew")
        self.gen_canvas.draw()
        _label(pbody, "Rectified Flow: straight-line noise -> data trajectory, Euler ODE sampler, then "
                      "mel inversion + Griffin-Lim (no pretrained vocoder required).",
               bg=CARD, fg=MUTED, size=9, anchor="w", justify="left", wraplength=700).grid(
            row=2, column=0, sticky="ew", pady=(8, 0))

    # ------------------------------------------------------------------ traces / existing files
    def _install_traces(self) -> None:
        for var in (self.var_sample_rate, self.var_mel_bins, self.var_clip_seconds, self.var_overlap):
            var.trace_add("write", self._on_config_changed)

    def _init_existing_checkpoint(self) -> None:
        latest = self.checkpoints_dir / "latest.pt"
        if latest.exists():
            self.var_resume_path.set(str(latest))
            self.var_gen_ckpt.set(str(latest))
            self.resume_latest_label.configure(text=f"Latest checkpoint: {latest.name}")
            self._inspect_gen_checkpoint(show_error=False)

    def _on_config_changed(self, *_args) -> None:
        if self._suppress_config or self._closing:
            return
        if self.dataset is None:
            return
        try:
            cfg = self._mel_config_from_vars()
            overlap = self._overlap_from_vars()
        except Exception:
            return
        if self.dataset.matches(cfg, overlap):
            if self.dataset.clips:
                self.ds_preview_status.configure(text="Settings match the loaded dataset.", fg=MUTED)
        else:
            self.ds_preview_status.configure(
                text="Audio settings changed - click Scan Folder to rebuild clips with the new settings.",
                fg=WARNING,
            )


    # ------------------------------------------------------------------ parsing / helpers
    def _mel_config_from_vars(self) -> MelConfig:
        return MelConfig(
            sample_rate=int(str(self.var_sample_rate.get()).strip()),
            n_mels=int(str(self.var_mel_bins.get()).strip()),
            clip_seconds=float(str(self.var_clip_seconds.get()).strip()),
        )

    def _overlap_from_vars(self) -> float:
        try:
            pct = float(str(self.var_overlap.get()).strip())
        except ValueError:
            pct = 0.0
        return float(min(max(pct, 0.0), 75.0)) / 100.0

    def _parse_int(self, var, label: str, lo: int, hi: int) -> int:
        raw = str(var.get()).strip()
        if raw == "":
            raise ValueError(f"{label} is empty.\nFix: enter a whole number between {lo} and {hi}.")
        try:
            val = int(raw)
        except ValueError:
            raise ValueError(f"{label} must be a whole number, but got '{raw}'.\n"
                             f"Fix: enter a whole number between {lo} and {hi}.")
        if not (lo <= val <= hi):
            raise ValueError(f"{label} must be between {lo} and {hi}, but got {val}.\n"
                             f"Fix: enter a value from {lo} to {hi}.")
        return val

    def _parse_float(self, var, label: str, lo: float, hi: float) -> float:
        raw = str(var.get()).strip()
        if raw == "":
            raise ValueError(f"{label} is empty.\nFix: enter a number between {lo:g} and {hi:g}.")
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f"{label} must be a number, but got '{raw}'.\n"
                             f"Fix: enter a number between {lo:g} and {hi:g}.")
        if not (lo <= val <= hi):
            raise ValueError(f"{label} must be between {lo:g} and {hi:g}, but got {raw}.\n"
                             f"Fix: enter a value from {lo:g} to {hi:g}.")
        return val

    def _ensure_fix(self, message: str, fallback: str = "Review the highlighted setting and try again.") -> str:
        text = str(message)
        if "fix:" not in text.lower():
            text += f"\nFix: {fallback}"
        return text

    def _show_error(self, title: str, message: str, fallback_fix: str = "Review the highlighted setting and try again.") -> None:
        messagebox.showerror(title, self._ensure_fix(message, fallback_fix), parent=self.root)

    # ------------------------------------------------------------------ thread events
    def _submit(self, tag: str, fn) -> None:
        """Run fn(emit) on a daemon thread; emit pushes (tag, event) into the GUI queue."""
        def runner():
            try:
                result = fn(lambda event: self._events.put((tag, event)))
                self._events.put((tag, {"type": "__done__", "result": result}))
            except Exception as exc:  # noqa: BLE001 - delivered to the UI thread
                self._events.put((tag, {"type": "__error__", "error": exc,
                                        "traceback": traceback.format_exc()}))
        threading.Thread(target=runner, daemon=True, name=f"miniaudiofm-{tag}").start()

    def _poll_events(self) -> None:
        if self._closing:
            return
        for _ in range(300):
            try:
                tag, event = self._events.get_nowait()
            except queue.Empty:
                break
            try:
                self._dispatch_event(tag, event)
            except Exception:
                traceback.print_exc()
        try:
            self.root.after(40, self._poll_events)
        except tk.TclError:
            pass

    def _dispatch_event(self, tag: str, event: Dict) -> None:
        if tag == "scan":
            self._handle_scan_event(event)
        elif tag == "preview":
            self._handle_preview_event(event)
        elif tag == "synth":
            self._handle_synth_event(event)
        elif tag == "train":
            self._handle_train_event(event)
        elif tag == "gen":
            self._handle_gen_event(event)
        elif tag == "geninfo":
            self._handle_geninfo_event(event)

    # ------------------------------------------------------------------ playback
    def _play_file(self, path, label: str) -> None:
        try:
            self.player.play(path, label)
        except Exception as exc:
            self._show_error("Playback Error", str(exc), "Choose an existing WAV file and check your audio device.")

    def _stop_playback(self) -> None:
        self.player.stop()

    def _on_player_status(self, text: str, state: str) -> None:
        try:
            color = SUCCESS if state == "playing" else (DANGER if state == "error" else MUTED)
            self.footer_status.configure(text=text, fg=color)
        except tk.TclError:
            pass

    def _play_latest_train_preview(self) -> None:
        if not self._latest_train_preview_wav or not Path(self._latest_train_preview_wav).exists():
            messagebox.showinfo("No preview yet",
                                "No preview audio is available yet.\n"
                                "Fix: set 'Generate preview every X epochs' above 0 and run training.", parent=self.root)
            return
        self._play_file(self._latest_train_preview_wav, "Training preview")

    # ------------------------------------------------------------------ dataset tab actions
    def _browse_folder(self) -> None:
        initial = self.var_folder.get().strip() or str(self.app_dir)
        chosen = filedialog.askdirectory(parent=self.root, title="Choose audio folder", initialdir=initial)
        if chosen:
            self.var_folder.set(str(Path(chosen)))
            self._start_scan(str(Path(chosen)))

    def _set_scan_busy(self, busy: bool) -> None:
        self._scan_busy = busy
        if busy:
            self.btn_scan.state(["disabled"])
            self.btn_browse.state(["disabled"])
            self.btn_dummy.state(["disabled"])
        else:
            self.btn_scan.state(["!disabled"])
            self.btn_browse.state(["!disabled"])
            if not self._synth_busy:
                self.btn_dummy.state(["!disabled"])

    def _set_synth_busy(self, busy: bool) -> None:
        self._synth_busy = busy
        if busy:
            self.btn_dummy.state(["disabled"])
            self.btn_scan.state(["disabled"])
            self.btn_browse.state(["disabled"])
        else:
            if not self._scan_busy:
                self.btn_dummy.state(["!disabled"])
                self.btn_scan.state(["!disabled"])
                self.btn_browse.state(["!disabled"])

    def _start_scan(self, folder: Optional[str] = None) -> None:
        if self._scan_busy:
            return
        raw = (folder if folder is not None else self.var_folder.get()).strip().strip('"')
        if not raw:
            self._show_error("No Audio Folder",
                             "No audio folder is selected.\nFix: click Browse... to choose a folder containing "
                             ".wav, .mp3, .flac, or .ogg files, or click 'Generate Dummy Synth Dataset'.")
            return
        path = Path(raw).expanduser()
        if not path.exists():
            self._show_error("Folder Not Found",
                             f"Audio folder does not exist: {path}\nFix: click Browse... and choose an existing folder.")
            return
        if not path.is_dir():
            self._show_error("Not A Folder",
                             f"The selected path is not a folder: {path}\nFix: choose a folder, not a single audio file.")
            return
        self.var_folder.set(str(path))
        try:
            cfg = self._mel_config_from_vars()
            overlap = self._overlap_from_vars()
        except Exception as exc:
            self._show_error("Invalid Audio Settings", str(exc))
            return
        self._scan_seq += 1
        seq = self._scan_seq
        self._preview_seq += 1  # invalidate in-flight preview responses
        self._set_scan_busy(True)
        self.ds_preview_status.configure(text=f"Scanning {path.name} ...", fg=MUTED)
        self.footer_status.configure(text=f"Scanning audio folder: {path.name} ...", fg=MUTED)

        def job(emit):
            def progress(done, total, name, clips, skipped):
                emit({"type": "progress", "seq": seq, "done": done, "total": total,
                      "name": Path(name).name, "clips": clips, "skipped": skipped})
            ds = AudioClipDataset(path, cfg, overlap, progress_cb=progress)
            return {"seq": seq, "dataset": ds}

        self._submit("scan", job)

    def _handle_scan_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "progress":
            if ev.get("seq") != self._scan_seq:
                return
            self.ds_preview_status.configure(
                text=f"Scanning {ev['done']}/{ev['total']}: {ev['name']}  |  clips: {ev['clips']}  |  skipped: {ev['skipped']}",
                fg=MUTED,
            )
        elif etype == "__done__":
            res = ev.get("result") or {}
            if res.get("seq") != self._scan_seq:
                return
            self._set_scan_busy(False)
            ds: AudioClipDataset = res["dataset"]
            self._apply_dataset(ds, reset_preview=True)
            if len(ds) == 0:
                if ds.audio_files_found == 0:
                    msg = ("No supported audio files were found in this folder.\n\n"
                           "Fix: choose a folder containing .wav, .mp3, .flac, or .ogg files (subfolders are scanned), "
                           "or click 'Generate Dummy Synth Dataset' to create test audio.")
                else:
                    msg = (f"Found {ds.audio_files_found} audio file(s), but none could be loaded "
                           f"({len(ds.skipped)} skipped as unreadable/corrupt).\n\n"
                           "Fix: make sure the files are valid audio (try opening them in a media player), "
                           "or click 'Generate Dummy Synth Dataset' to test with clean audio.")
                self._show_error("No Usable Audio Clips", msg)
                self.footer_status.configure(text="Scan finished - no usable clips", fg=WARNING)
            else:
                extra = f", {len(ds.skipped)} skipped" if ds.skipped else ""
                self.footer_status.configure(
                    text=f"Loaded {len(ds)} clip(s) from {len(ds.files)} file(s){extra}  |  {ds.cfg.describe(ds.overlap)}",
                    fg=SUCCESS,
                )
                self.ds_preview_status.configure(text=f"Dataset loaded: {len(ds)} clips ready.", fg=MUTED)
        elif etype == "__error__":
            self._set_scan_busy(False)
            self.ds_preview_status.configure(text="Scan failed - see error message.", fg=DANGER)
            self.footer_status.configure(text="Scan failed", fg=DANGER)
            self._show_error("Scan Error", str(ev.get("error")),
                             "Use the Audio Folder Browse button to pick a readable folder and try again.")

    def _apply_dataset(self, ds: AudioClipDataset, reset_preview: bool = True) -> None:
        self.dataset = ds
        n_clips = len(ds)
        self.ds_metric_files.configure(text=str(ds.audio_files_found))
        self.ds_metric_clips.configure(text=str(n_clips))
        self.ds_metric_skipped.configure(text=str(len(ds.skipped)))
        cfg_text = (f"{ds.cfg.describe(ds.overlap)}\n"
                    f"{ds.cfg.num_samples:,} samples/clip  |  {ds.cfg.num_frames} mel frames")
        self.ds_config_label.configure(text=cfg_text)
        self.ds_folder_label.configure(text=f"Folder: {ds.root}")

        self.ds_skipped_list.delete(0, "end")
        if ds.skipped:
            self.ds_skipped_list.configure(fg="#fca5a5")
            for p, reason in ds.skipped[:300]:
                self.ds_skipped_list.insert("end", f"{p.name}: {reason[:110]}")
        else:
            self.ds_skipped_list.configure(fg=MUTED)
            self.ds_skipped_list.insert("end", "No skipped files")

        self._preview_waveform = None
        self._preview_db = None
        self._preview_wav = None
        self.btn_play_sample.state(["disabled"])
        if n_clips > 0:
            self._suppress_preview_slider = True
            try:
                self.ds_slider.configure(from_=0, to=max(n_clips - 1, 1))
                self.ds_slider_var.set(0.0)
            finally:
                self._suppress_preview_slider = False
            self.ds_slider.state(["!disabled"])
            if reset_preview:
                draw_placeholder_figure(self.ds_preview_fig, "Loading preview...")
                self.ds_preview_canvas.draw_idle()
                self._request_preview(0, immediate=True)
        else:
            self.ds_slider.state(["disabled"])
            self.ds_clip_label.configure(text="Clip 0 / 0")
            self.ds_preview_info.configure(text="No clip selected")
            if reset_preview:
                draw_placeholder_figure(
                    self.ds_preview_fig,
                    "No audio clips loaded.\nChoose a folder with valid audio files or generate the dummy synth dataset.",
                )
                self.ds_preview_canvas.draw_idle()

    def _request_preview(self, index: int, immediate: bool = False) -> None:
        if self.dataset is None or len(self.dataset) == 0:
            return
        index = max(0, min(int(index), len(self.dataset) - 1))
        self._pending_preview_idx = index
        self.ds_clip_label.configure(text=f"Clip {index + 1} / {len(self.dataset)}")
        if self._preview_debounce is not None:
            try:
                self.root.after_cancel(self._preview_debounce)
            except Exception:
                pass
            self._preview_debounce = None
        if immediate:
            self._launch_preview()
        else:
            self._preview_debounce = self.root.after(180, self._launch_preview)

    def _on_clip_slider(self, _value) -> None:
        if getattr(self, "_suppress_preview_slider", False):
            return
        try:
            idx = int(round(float(self.ds_slider_var.get())))
        except Exception:
            return
        self._request_preview(idx, immediate=False)

    def _launch_preview(self) -> None:
        self._preview_debounce = None
        ds = self.dataset
        if ds is None or len(ds) == 0:
            return
        idx = max(0, min(self._pending_preview_idx, len(ds) - 1))
        self._preview_seq += 1
        seq = self._preview_seq
        self.ds_preview_status.configure(text=f"Loading preview for clip {idx + 1}...", fg=MUTED)
        self.btn_play_sample.state(["disabled"])

        def job(_emit):
            wave = ds.load_clip(idx)
            db = ds.get_logmel_db(idx)
            wav_path = self.temp_dir / f"dataset_preview_{seq}.wav"
            save_wav(wav_path, wave, ds.cfg.sample_rate)
            return {
                "seq": seq, "index": idx, "wave": wave, "db": db, "wav": str(wav_path),
                "file": ds.clips[idx][0].name, "cfg": ds.cfg, "total": len(ds),
            }

        self._submit("preview", job)

    def _handle_preview_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "__done__":
            res = ev.get("result") or {}
            if res.get("seq") != self._preview_seq:
                return
            old = self._last_ds_temp_wav
            new_wav = Path(res["wav"])
            if old is not None and old != new_wav:
                current = self.player.current_path if hasattr(self, "player") else None
                if current != old:
                    try:
                        old.unlink()
                    except OSError:
                        pass
            self._last_ds_temp_wav = new_wav
            self._preview_waveform = res["wave"]
            self._preview_db = res["db"]
            self._preview_wav = new_wav
            idx = int(res["index"])
            cfg: MelConfig = res["cfg"]
            total = int(res["total"])
            draw_audio_figure(
                self.ds_preview_fig, res["wave"], res["db"], cfg.sample_rate, cfg.hop_length,
                title=f"Dataset preview - clip {idx + 1}/{total} - {res['file']}",
            )
            self.ds_preview_canvas.draw_idle()
            self.ds_preview_info.configure(text=f"{res['file']}  |  {cfg.clip_seconds:g}s  |  {cfg.sample_rate} Hz")
            self.ds_preview_status.configure(text="Preview ready - press Play Sample to listen.", fg=MUTED)
            self.btn_play_sample.state(["!disabled"])
        elif etype == "__error__":
            msg = str(ev.get("error") or "Unknown preview error.")
            self.ds_preview_info.configure(text="Preview unavailable")
            draw_placeholder_figure(self.ds_preview_fig,
                                    "Could not build the preview.\n" + msg[:350] +
                                    "\nFix: skip this clip, rescan the folder, or verify the audio file is valid.")
            self.ds_preview_canvas.draw_idle()
            self.ds_preview_status.configure(text=f"Preview failed: {msg[:140]}", fg=DANGER)
            self.btn_play_sample.state(["disabled"])

    def _play_dataset_preview(self) -> None:
        if self._preview_wav is None or not self._preview_wav.exists():
            messagebox.showinfo("No Preview Audio",
                                "The dataset preview is not ready yet.\nFix: scan a folder and wait for the preview image to appear.",
                                parent=self.root)
            return
        self._play_file(self._preview_wav, f"Dataset preview (clip {self._pending_preview_idx + 1})")

    # ------------------------------------------------------------------ dummy synth
    def _generate_dummy(self) -> None:
        if self._synth_busy:
            return
        try:
            count = self._parse_int(self.var_dummy_count, "Dummy clip count", 3, 512)
            cfg = self._mel_config_from_vars()
        except ValueError as exc:
            self._show_error("Invalid Dummy Dataset Settings", str(exc))
            return
        self._synth_seq += 1
        seq = self._synth_seq
        self._set_synth_busy(True)
        self.synth_status_label.configure(text=f"Generating {count} synth clips at {cfg.sample_rate} Hz / {cfg.clip_seconds:g}s...",
                                          fg=WARNING)
        t0 = time.monotonic()

        def job(emit):
            def progress(cur, total, name):
                emit({"type": "progress", "seq": seq, "cur": cur, "total": total, "name": name})
            paths = generate_dummy_dataset(
                self.dummy_dir, cfg, count=count, seed=1337, progress_cb=progress,
                should_cancel=lambda: seq != self._synth_seq,
            )
            return {"seq": seq, "count": len(paths), "folder": str(self.dummy_dir),
                    "seconds": time.monotonic() - t0}

        self._submit("synth", job)

    def _handle_synth_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "progress":
            if ev.get("seq") != self._synth_seq:
                return
            self.synth_status_label.configure(
                text=f"Generating synth clip {ev['cur']}/{ev['total']}: {ev['name']}...", fg=WARNING)
            self.footer_status.configure(text=f"Generating dummy synth dataset ({ev['cur']}/{ev['total']})...", fg=WARNING)
        elif etype == "__done__":
            res = ev.get("result") or {}
            if res.get("seq") != self._synth_seq:
                return
            self._set_synth_busy(False)
            self._set_scan_busy(False)
            self.synth_status_label.configure(
                text=f"Created {res['count']} clips in dummy_synth_dataset/ ({res['seconds']:.1f}s) - scanning...",
                fg=SUCCESS)
            self.var_folder.set(res["folder"])
            self._start_scan(res["folder"])
        elif etype == "__error__":
            if ev.get("traceback"):
                print(ev["traceback"], file=sys.stderr)
            self._set_synth_busy(False)
            self._set_scan_busy(False)
            self.synth_status_label.configure(text="Dummy dataset generation failed.", fg=DANGER)
            self._show_error("Dummy Dataset Error", str(ev.get("error")),
                             "Check free disk space and write permissions for the dummy_synth_dataset folder.")

    def _handle_geninfo_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "__done__":
            res = ev.get("result") or {}
            if res.get("seq") != getattr(self, "_geninfo_seq", 0):
                return
            if res.get("error") is not None:
                msg = self._ensure_fix(str(res["error"]),
                                       "Choose a valid MiniAudioFM .pt checkpoint and click Load again.")
                self.gen_info_label.configure(text="Could not read checkpoint:\n" + msg[:500], fg=DANGER)
                if getattr(self, "_geninfo_show_errors", False):
                    self._show_error("Checkpoint Error", msg, "Choose a valid MiniAudioFM .pt checkpoint.")
                self._geninfo_show_errors = False
                return
            info = res["info"]
            self.gen_info_label.configure(text=self._format_ckpt_info(info), fg=TEXT)
            self._geninfo_show_errors = False
        elif etype == "__error__":
            msg = self._ensure_fix(str(ev.get("error")), "Choose a valid MiniAudioFM .pt checkpoint and click Load again.")
            self.gen_info_label.configure(text="Could not read checkpoint:\n" + msg[:500], fg=DANGER)
            if getattr(self, "_geninfo_show_errors", False):
                self._show_error("Checkpoint Error", msg, "Choose a valid MiniAudioFM .pt checkpoint.")
            self._geninfo_show_errors = False

    def _format_ckpt_info(self, info: Dict) -> str:
        mc: MelConfig = info["mel_config"]
        saved = info.get("saved_at") or "unknown"
        return (
            f"Preset: {info['preset']}  |  {info['params']:,} params\n"
            f"Epoch: {info['epoch']}  |  optimizer steps: {info['global_step']}  |  saved {saved}\n"
            f"Mel config: {mc.sample_rate} Hz, {mc.n_mels} mels, {mc.clip_seconds:g}s clips "
            f"({mc.num_frames} frames)\n"
            f"Normalization: mean {info['mean']:.2f} dB, std {info['std']:.2f} dB"
        )


    # ------------------------------------------------------------------ training tab actions
    def _set_train_buttons(self, active: bool, paused: bool = False) -> None:
        if active:
            self.btn_train_start.state(["disabled"])
            self.btn_train_resume.state(["disabled"])
            self.btn_train_pause.state(["!disabled"])
            self.btn_train_stop.state(["!disabled"])
            self.btn_train_pause.configure(text="Continue" if paused else "Pause")
        else:
            self.btn_train_start.state(["!disabled"])
            self.btn_train_resume.state(["!disabled"])
            self.btn_train_pause.state(["disabled"])
            self.btn_train_stop.state(["disabled"])
            self.btn_train_pause.configure(text="Pause")

    def _clear_train_log(self) -> None:
        try:
            self.train_log.configure(state="normal")
            self.train_log.delete("1.0", "end")
            self.train_log.configure(state="disabled")
        except tk.TclError:
            pass

    def _append_train_log(self, message: str, level: str = "info") -> None:
        level = level if level in LOG_COLORS else "info"
        stamp = time.strftime("%H:%M:%S")
        try:
            self.train_log.configure(state="normal")
            self.train_log.insert("end", f"[{stamp}] ", ("ts",))
            self.train_log.insert("end", f"{message}\n", (level,))
            line_count = int(self.train_log.index("end-1c").split(".")[0])
            if line_count > 1200:
                self.train_log.delete("1.0", f"{line_count - 900}.0")
            self.train_log.see("end")
            self.train_log.configure(state="disabled")
        except tk.TclError:
            pass

    def _collect_training_request(self, resume: bool) -> TrainingRequest:
        cfg = self._mel_config_from_vars()
        overlap = self._overlap_from_vars()
        epochs = self._parse_int(self.var_epochs, "Epochs", 1, 10000)
        batch_size = self._parse_int(self.var_batch_size, "Batch size", 1, 512)
        grad_accum = self._parse_int(self.var_grad_accum, "Gradient accumulation steps", 1, 128)
        warmup = self._parse_int(self.var_warmup, "Warmup steps", 0, 1000000)
        ckpt_every = self._parse_int(self.var_ckpt_every, "Checkpoint interval", 0, 1000)
        preview_every = self._parse_int(self.var_preview_every, "Preview interval", 0, 1000)
        seed = self._parse_int(self.var_seed, "Random seed", 0, 2147483647)
        lr = self._parse_float(self.var_lr, "Learning rate", 1e-7, 0.1)
        weight_decay = self._parse_float(self.var_weight_decay, "Weight decay", 0.0, 1.0)
        scheduler = str(self.var_scheduler.get()).strip().lower()
        if scheduler not in ("cosine", "constant"):
            raise ValueError("LR scheduler must be 'cosine' or 'constant'.\nFix: choose one of the scheduler options.")
        preset = str(self.var_preset.get()).strip()
        precision = str(self.var_precision.get()).strip().lower()
        if preset not in PRESET_NAMES:
            raise ValueError(f"Unknown model preset '{preset}'.\nFix: choose Tiny, Small, or Medium.")
        if precision not in ("auto", "bf16", "fp16", "fp32"):
            raise ValueError(f"Unknown precision '{precision}'.\nFix: choose auto, bf16, fp16, or fp32.")

        folder_raw = self.var_folder.get().strip().strip('"')
        if not folder_raw and self.dataset is not None:
            folder_raw = str(self.dataset.root)
        if not folder_raw:
            raise ValueError(
                "No audio folder is selected.\n"
                "Fix: open the Dataset tab, choose a folder containing audio (or click 'Generate Dummy "
                "Synth Dataset' and let it scan), then return to the Training tab."
            )
        folder = Path(folder_raw).expanduser()
        if not folder.exists():
            raise ValueError(
                f"Audio folder does not exist: {folder}\n"
                "Fix: open the Dataset tab, choose an existing folder, and scan it again."
            )
        if not folder.is_dir():
            raise ValueError(
                f"Audio path is not a folder: {folder}\n"
                "Fix: choose a folder containing .wav/.mp3/.flac/.ogg files."
            )

        resume_path: Optional[str] = None
        if resume:
            raw = self.var_resume_path.get().strip().strip('"')
            if not raw:
                latest = self.checkpoints_dir / "latest.pt"
                if latest.exists():
                    raw = str(latest)
                else:
                    raise ValueError(
                        "No checkpoint is available to resume from.\n"
                        "Fix: click Start Training to run a fresh session first, or choose a .pt checkpoint "
                        "with the Resume Browse... button."
                    )
            p = Path(raw).expanduser()
            if not p.exists():
                raise ValueError(
                    f"Resume checkpoint not found: {p}\n"
                    "Fix: click Browse... next to Resume checkpoint to choose an existing .pt file, or "
                    "leave the field blank to use checkpoints/latest.pt."
                )
            if not p.is_file():
                raise ValueError(
                    f"Resume checkpoint path is not a file: {p}\nFix: choose a MiniAudioFM .pt checkpoint file."
                )
            resume_path = str(p)

        return TrainingRequest(
            folder=str(folder),
            mel_config=cfg,
            overlap=overlap,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=lr,
            weight_decay=weight_decay,
            scheduler=scheduler,
            warmup_steps=warmup,
            precision=precision,
            preset=preset,
            checkpoint_every=ckpt_every,
            preview_every=preview_every,
            seed=seed,
            checkpoint_dir=str(self.checkpoints_dir),
            preview_dir=str(self.previews_dir),
            resume_checkpoint=resume_path,
        )

    def _browse_resume_checkpoint(self) -> None:
        initial = self.var_resume_path.get().strip() or str(self.checkpoints_dir)
        initial_dir = str(Path(initial).parent) if Path(initial).is_file() else initial
        if not Path(initial_dir).exists():
            initial_dir = str(self.app_dir)
        chosen = filedialog.askopenfilename(
            parent=self.root, title="Choose checkpoint to resume from", initialdir=initial_dir,
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if chosen:
            self.var_resume_path.set(str(Path(chosen)))

    def _cancel_loss_redraw(self) -> None:
        job = getattr(self, "_loss_redraw_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._loss_redraw_job = None

    def _start_training(self, resume: bool) -> None:
        if self.train_active:
            return
        try:
            req = self._collect_training_request(resume=resume)
        except ValueError as exc:
            self._append_train_log("Cannot start training: " + str(exc).replace("\n", " "), "error")
            self._show_error("Invalid Training Settings", str(exc), "Review the training settings and try again.")
            return

        self.pause_event.clear()
        self.stop_event.clear()
        self.train_active = True
        self.train_paused = False
        self._train_state = "preparing"
        self._last_progress = None
        self._set_train_buttons(True, paused=False)

        self._clear_train_log()
        self._cancel_loss_redraw()
        self._loss_history = []
        self._live_points = []
        self._draw_loss_plot([], [])
        self.train_progress.configure(value=0.0)
        self.train_status_label.configure(text="Preparing training...", fg=TEXT)
        self.train_eta_label.configure(text="ETA: --", fg=MUTED)
        for key in ("epoch", "batch", "loss", "lr", "elapsed"):
            self.train_metrics[key].configure(text="--")
        self._latest_train_preview_wav = None
        self.btn_play_preview.state(["disabled"])
        self.train_preview_epoch_label.configure(text="no preview yet")
        self.train_preview_file_label.configure(text="-")
        self.train_preview_panel.show_message(
            "Spectrogram previews appear here every X epochs\nand at the end of training."
        )
        self.footer_status.configure(text="Resuming training..." if resume else "Starting training...", fg=WARNING)
        mode = "Resuming checkpoint" if resume else "Starting fresh run"
        self._append_train_log(
            f"{mode}: {req.preset} preset | {req.mel_config.describe(req.overlap)} | "
            f"target {req.epochs} epoch(s) | batch {req.batch_size} x accum {req.grad_accum} | "
            f"precision {req.precision}"
        )

        existing = self.dataset
        pause_event = self.pause_event
        stop_event = self.stop_event

        def job(emit):
            return run_training(req, emit, pause_event, stop_event, existing_dataset=existing)

        self._submit("train", job)

    def _toggle_pause(self) -> None:
        if not self.train_active:
            return
        if self.train_paused:
            self.pause_event.clear()
            self.train_paused = False
            self.btn_train_pause.configure(text="Pause")
            self.train_status_label.configure(text="Resuming training...", fg=TEXT)
            self._append_train_log("Resume requested.", "info")
        else:
            self.pause_event.set()
            self.train_paused = True
            self.btn_train_pause.configure(text="Continue")
            self.train_status_label.configure(text="Paused - press Continue to keep training", fg=WARNING)
            self.train_eta_label.configure(text="ETA: paused", fg=WARNING)
            self._append_train_log("Pause requested (takes effect at the next batch).", "warning")
            self.footer_status.configure(text="Training paused", fg=WARNING)

    def _stop_training(self) -> None:
        if not self.train_active:
            return
        self.stop_event.set()
        self.pause_event.clear()
        if self.train_paused:
            self.train_paused = False
            self.btn_train_pause.configure(text="Pause")
        self.btn_train_stop.state(["disabled"])
        self.train_status_label.configure(text="Stopping - finishing the current batch and saving a checkpoint...",
                                          fg=WARNING)
        self.train_eta_label.configure(text="ETA: stopping...", fg=WARNING)
        self._append_train_log("Stop requested - finishing the current batch and saving a checkpoint...", "warning")
        self.footer_status.configure(text="Stopping training...", fg=WARNING)

    def _apply_resume_settings(self, settings: Dict) -> None:
        mapping = {
            "sample_rate": self.var_sample_rate,
            "n_mels": self.var_mel_bins,
            "clip_seconds": self.var_clip_seconds,
            "overlap_percent": self.var_overlap,
            "preset": self.var_preset,
            "batch_size": self.var_batch_size,
            "grad_accum": self.var_grad_accum,
            "lr": self.var_lr,
            "weight_decay": self.var_weight_decay,
            "scheduler": self.var_scheduler,
            "warmup_steps": self.var_warmup,
            "seed": self.var_seed,
        }
        self._suppress_config = True
        try:
            for key, var in mapping.items():
                if key in settings and settings[key] is not None:
                    var.set(str(settings[key]))
        finally:
            self._suppress_config = False
        try:
            if self.dataset is not None and self.dataset.matches(
                self._mel_config_from_vars(), self._overlap_from_vars()
            ):
                self.ds_preview_status.configure(
                    text="Audio settings and dataset loaded from the checkpoint.", fg=MUTED
                )
        except Exception:
            pass

    # ------------------------------------------------------------------ training event handlers
    def _handle_train_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "__done__":
            self._finish_training_ui(ev.get("result") or {})
        elif etype == "__error__":
            self._fail_training_ui(ev)
        elif etype == "log":
            level = str(ev.get("level", "info"))
            self._append_train_log(str(ev.get("message", "")), level)
            if level in ("error", "warning"):
                self.footer_status.configure(text=str(ev.get("message", ""))[:150], fg=DANGER if level == "error" else WARNING)
        elif etype == "state":
            self._on_train_state(ev)
        elif etype == "settings":
            if ev.get("apply"):
                self._apply_resume_settings(ev.get("settings") or {})
        elif etype == "dataset":
            ds = ev.get("dataset")
            if isinstance(ds, AudioClipDataset):
                self._apply_dataset(ds, reset_preview=True)
        elif etype == "progress":
            self._on_train_progress(ev)
        elif etype == "epoch":
            self._on_train_epoch(ev)
        elif etype == "checkpoint":
            self._on_train_checkpoint(ev)
        elif etype == "preview":
            self._on_train_preview(ev)

    def _on_train_state(self, ev: Dict) -> None:
        state = str(ev.get("state", ""))
        self._train_state = state
        if not self.train_active:
            return
        if state == "preparing":
            self.train_status_label.configure(text="Preparing dataset, normalization, and model...", fg=TEXT)
            self.footer_status.configure(text="Preparing training...", fg=WARNING)
        elif state == "running":
            self.train_paused = False
            self.btn_train_pause.configure(text="Pause")
            if self._last_progress is None:
                self.train_status_label.configure(text="Training...", fg=TEXT)
            self.train_eta_label.configure(fg=MUTED)
            self.footer_status.configure(text="Training in progress...", fg=SUCCESS)
        elif state == "paused":
            self.train_paused = True
            self.btn_train_pause.configure(text="Continue")
            self.train_status_label.configure(text="Paused - press Continue to keep training", fg=WARNING)
            self.train_eta_label.configure(text="ETA: paused", fg=WARNING)
            self.footer_status.configure(text="Training paused", fg=WARNING)
        elif state == "stopped":
            self.train_status_label.configure(text="Stopped - saving checkpoint...", fg=WARNING)
            self.train_eta_label.configure(text="ETA: --", fg=MUTED)
            self.footer_status.configure(text="Training stopped", fg=WARNING)
        elif state == "completed":
            self.train_status_label.configure(text="Training completed - saving final outputs...", fg=SUCCESS)
            self.train_eta_label.configure(text="ETA: done", fg=SUCCESS)

    def _on_train_progress(self, ev: Dict) -> None:
        self._last_progress = ev
        epoch = int(ev.get("epoch", 0))
        total_epochs = int(ev.get("total_epochs", 0))
        step = int(ev.get("step", 0))
        total_steps = int(ev.get("total_steps", 0))
        gstep = int(ev.get("global_step", 0))
        tgstep = int(ev.get("total_global_steps", 0))
        loss = float(ev.get("loss", 0.0))
        lr = float(ev.get("lr", 0.0))
        eta = ev.get("eta_seconds", float("nan"))
        elapsed = ev.get("elapsed_seconds", float("nan"))
        fraction = float(ev.get("progress_fraction", 0.0))

        self.train_progress.configure(value=max(0.0, min(100.0, fraction * 100.0)))
        self.train_metrics["epoch"].configure(text=f"{epoch}/{total_epochs}")
        self.train_metrics["batch"].configure(text=f"{step}/{total_steps}")
        self.train_metrics["loss"].configure(text=f"{loss:.5f}")
        self.train_metrics["lr"].configure(text=f"{lr:.2e}")
        self.train_metrics["elapsed"].configure(text=format_duration(elapsed))
        if self.train_paused:
            self.train_eta_label.configure(text="ETA: paused", fg=WARNING)
        else:
            self.train_eta_label.configure(text=f"ETA: {format_duration(eta)}", fg=MUTED)
            self.train_status_label.configure(
                text=f"Training - epoch {epoch}/{total_epochs} | batch {step}/{total_steps} | step {gstep}/{tgstep}",
                fg=TEXT,
            )
        self.footer_status.configure(
            text=f"Training: epoch {epoch}/{total_epochs}, batch {step}/{total_steps}, loss {loss:.4f}", fg=SUCCESS
        )
        if not hasattr(self, "_live_points"):
            self._live_points = []
        x = float(epoch - 1) + float(step) / max(float(total_steps), 1.0)
        self._live_points.append((x, loss))
        if len(self._live_points) > 8000:
            self._live_points = self._live_points[-8000:]
        self._schedule_loss_redraw()

    def _schedule_loss_redraw(self) -> None:
        if getattr(self, "_loss_redraw_job", None) is not None:
            return
        now = time.monotonic()
        last = float(getattr(self, "_last_loss_draw", 0.0) or 0.0)
        wait = 0.18 - (now - last)
        if wait <= 0.0:
            self._redraw_live_loss()
        else:
            self._loss_redraw_job = self.root.after(int(wait * 1000) + 1, self._redraw_live_loss)

    def _redraw_live_loss(self) -> None:
        self._loss_redraw_job = None
        self._last_loss_draw = time.monotonic()
        self._draw_loss_plot(getattr(self, "_loss_history", []), getattr(self, "_live_points", []))

    def _on_train_epoch(self, ev: Dict) -> None:
        epoch = int(ev.get("epoch", 0))
        total_epochs = int(ev.get("total_epochs", 0))
        loss = float(ev.get("loss", 0.0))
        lr = float(ev.get("lr", 0.0))
        eta = ev.get("eta_seconds", float("nan"))
        elapsed = ev.get("elapsed_seconds", float("nan"))
        fraction = float(ev.get("progress_fraction", 0.0))
        history = list(ev.get("history") or [])
        self._loss_history = history
        self._live_points = []
        self._cancel_loss_redraw()
        self._draw_loss_plot(self._loss_history, [])
        self.train_progress.configure(value=max(0.0, min(100.0, fraction * 100.0)))
        self.train_metrics["epoch"].configure(text=f"{epoch}/{total_epochs}")
        self.train_metrics["batch"].configure(text="epoch done")
        self.train_metrics["loss"].configure(text=f"{loss:.5f}")
        self.train_metrics["lr"].configure(text=f"{lr:.2e}")
        self.train_metrics["elapsed"].configure(text=format_duration(elapsed))
        self.train_eta_label.configure(text=f"ETA: {format_duration(eta)}", fg=MUTED)
        if self.train_active:
            self.train_status_label.configure(
                text=f"Epoch {epoch}/{total_epochs} complete | loss {loss:.5f} | lr {lr:.2e}", fg=TEXT
            )

    def _on_train_checkpoint(self, ev: Dict) -> None:
        path = str(ev.get("path", ""))
        epoch = ev.get("epoch", "?")
        if not path:
            return
        p = Path(path)
        self.var_resume_path.set(path)
        self.var_gen_ckpt.set(path)
        self.resume_latest_label.configure(text=f"Latest checkpoint: {p.name} (epoch {epoch})")
        self.gen_info_label.configure(
            text=f"Checkpoint updated: {p.name} (epoch {epoch}). Click Load to inspect.", fg=MUTED
        )
        self.footer_status.configure(text=f"Checkpoint saved: {p.name}", fg=SUCCESS)

    def _on_train_preview(self, ev: Dict) -> None:
        epoch = ev.get("epoch", "?")
        wav = ev.get("wav")
        png = ev.get("png")
        if wav:
            self._latest_train_preview_wav = str(wav)
        self.train_preview_epoch_label.configure(text=f"epoch {epoch}")
        self.train_preview_file_label.configure(text=Path(wav).name if wav else "-")
        shown = False
        if png and Path(png).exists():
            try:
                with Image.open(png) as img:
                    self._train_pil = img.convert("RGB").copy()
                self.train_preview_panel.show_pil(self._train_pil)
                shown = True
            except Exception as exc:
                self._append_train_log(f"Could not display preview image: {exc}", "warning")
        if not shown:
            self.train_preview_panel.show_message(
                f"Preview for epoch {epoch} is ready.\nThe PNG image could not be displayed."
            )
        if wav and Path(wav).exists():
            self.btn_play_preview.state(["!disabled"])
        else:
            self.btn_play_preview.state(["disabled"])

    def _finish_training_ui(self, res: Dict) -> None:
        self.train_active = False
        self.train_paused = False
        self.pause_event.clear()
        self._set_train_buttons(False)
        self._cancel_loss_redraw()
        status = str(res.get("status", "completed"))
        ckpt = res.get("checkpoint")
        final_epoch = res.get("epoch", "?")
        if ckpt:
            p = Path(str(ckpt))
            self.var_resume_path.set(str(p))
            self.var_gen_ckpt.set(str(p))
            self.resume_latest_label.configure(text=f"Latest checkpoint: {p.name} (epoch {final_epoch})")
            self._inspect_gen_checkpoint(show_error=False)
        if status == "completed":
            self.train_progress.configure(value=100.0)
            self.train_status_label.configure(
                text=f"Training complete - {final_epoch} epoch(s). Checkpoint ready in the Generate tab.", fg=SUCCESS
            )
            self.train_eta_label.configure(text="ETA: done", fg=SUCCESS)
            self.footer_status.configure(text="Training complete - checkpoint saved", fg=SUCCESS)
        else:
            total_epochs = res.get("total_epochs", "?")
            if ckpt:
                fix = "Set Epochs higher than the checkpoint epoch and click Resume to continue."
            else:
                fix = "No checkpoint was saved; click Start Training to run again."
            self.train_status_label.configure(
                text=f"Training stopped at epoch {final_epoch}/{total_epochs}. {fix}", fg=WARNING
            )
            self.train_eta_label.configure(text="ETA: --", fg=MUTED)
            self.footer_status.configure(text=f"Training stopped at epoch {final_epoch}/{total_epochs}", fg=WARNING)
        self._train_state = status
        self._last_progress = None

    def _fail_training_ui(self, ev: Dict) -> None:
        self.train_active = False
        self.train_paused = False
        self.pause_event.clear()
        self._set_train_buttons(False)
        self._cancel_loss_redraw()
        msg = str(ev.get("error") or "Unknown training error.")
        tb = ev.get("traceback") or ""
        if tb:
            print(tb, file=sys.stderr)
        self._append_train_log("ERROR: " + msg.replace("\n", " | "), "error")
        self.train_status_label.configure(text="Training failed - see the error message and log.", fg=DANGER)
        self.train_eta_label.configure(text="ETA: --", fg=DANGER)
        self.footer_status.configure(text="Training failed", fg=DANGER)
        self._train_state = "failed"
        title = "Training Failed (CUDA Out of Memory)" if "out of memory" in msg.lower() else "Training Error"
        self._show_error(title, msg, "Review the training settings and log, then try again.")

    def _draw_loss_plot(self, history, live_points=None) -> None:
        ax = self._loss_ax
        ax.clear()
        self.train_loss_fig.patch.set_facecolor(CARD)
        ax.set_facecolor(CARD_ALT)
        ax.grid(True, color=BORDER, linewidth=0.55, alpha=0.75)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(0.8)
        ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.7)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)

        epochs: List[float] = []
        losses: List[float] = []
        for item in history or []:
            try:
                e = float(item["epoch"])
                v = float(item["loss"])
            except Exception:
                continue
            if math.isfinite(e) and math.isfinite(v):
                epochs.append(e)
                losses.append(v)
        live: List[tuple] = []
        for point in live_points or []:
            try:
                x = float(point[0])
                y = float(point[1])
            except Exception:
                continue
            if math.isfinite(x) and math.isfinite(y):
                live.append((x, y))

        if not epochs and not live:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Loss curve appears here once training starts",
                    transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=9)
            self.train_loss_fig.subplots_adjust(left=0.04, right=0.98, top=0.96, bottom=0.10)
            self.train_loss_canvas.draw_idle()
            return

        if live:
            ax.plot([p[0] for p in live], [p[1] for p in live], color=WARNING, linewidth=1.15,
                    alpha=0.95, label="Current run (per step)")
        if epochs:
            ax.plot(epochs, losses, color="#4fd1c5", linewidth=1.8, marker="o", markersize=3.2,
                    label="Epoch loss")
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("MSE loss", fontsize=8)
        if len(epochs) + (1 if live else 0) > 0 and (len(epochs) > 1 or live):
            ax.legend(loc="upper right", fontsize=7, facecolor=CARD, edgecolor=BORDER,
                      labelcolor=TEXT, framealpha=0.92)
        self.train_loss_fig.subplots_adjust(left=0.13, right=0.98, top=0.94, bottom=0.24)
        self.train_loss_canvas.draw_idle()


    # ------------------------------------------------------------------ generate tab actions
    def _browse_gen_checkpoint(self) -> None:
        initial = self.var_gen_ckpt.get().strip() or str(self.checkpoints_dir)
        initial_dir = str(Path(initial).parent) if Path(initial).is_file() else initial
        if not Path(initial_dir).exists():
            initial_dir = str(self.app_dir)
        chosen = filedialog.askopenfilename(
            parent=self.root, title="Choose a MiniAudioFM checkpoint", initialdir=initial_dir,
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if chosen:
            self.var_gen_ckpt.set(str(Path(chosen)))
            self._inspect_gen_checkpoint(show_error=True)

    def _inspect_gen_checkpoint(self, show_error: bool = False) -> None:
        raw = self.var_gen_ckpt.get().strip().strip('"')
        if not raw:
            self.gen_info_label.configure(text="Select a checkpoint and click Load to inspect it.", fg=MUTED)
            if show_error:
                self._show_error(
                    "No Checkpoint Selected",
                    "No checkpoint file is selected.\nFix: click Browse... to choose a .pt file, or train a model "
                    "in the Training tab first.",
                )
            return
        path = Path(raw).expanduser()
        self._geninfo_seq = int(getattr(self, "_geninfo_seq", 0)) + 1
        seq = self._geninfo_seq
        self._geninfo_show_errors = bool(show_error)
        if show_error:
            self.gen_info_label.configure(text="Loading checkpoint...", fg=MUTED)

        def job(_emit):
            try:
                ckpt = load_checkpoint(path)
                info = checkpoint_info(ckpt, str(path))
                return {"seq": seq, "info": info}
            except Exception as exc:
                return {"seq": seq, "error": str(exc)}

        self._submit("geninfo", job)

    def _start_generation(self) -> None:
        if self.gen_active:
            return
        try:
            seed = self._parse_int(self.var_gen_seed, "Seed", 0, 2147483647)
            steps = self._parse_int(self.var_gen_steps, "ODE sampling steps", 10, 25)
            gl = self._parse_int(self.var_gen_gl, "Griffin-Lim iterations", 4, 512)
            clips = self._parse_int(self.var_gen_clips, "Number of clips", 1, 32)
        except ValueError as exc:
            self._show_error("Invalid Generation Settings", str(exc), "Enter valid numbers for the generation settings.")
            return

        raw = self.var_gen_ckpt.get().strip().strip('"')
        if not raw:
            latest = self.checkpoints_dir / "latest.pt"
            if latest.exists():
                raw = str(latest)
                self.var_gen_ckpt.set(raw)
            else:
                self._show_error(
                    "No Checkpoint Selected",
                    "No checkpoint is selected, and no trained checkpoint exists yet.\n"
                    "Fix: train a model in the Training tab first (checkpoints/latest.pt is saved automatically), "
                    "or click Browse... to choose an existing .pt file.",
                )
                return
        path = Path(raw).expanduser()
        if not path.exists():
            self._show_error(
                "Checkpoint Not Found",
                f"Checkpoint file does not exist: {path}\n"
                "Fix: click Browse... to choose an existing .pt file, or train a model in the Training tab first.",
            )
            return
        if not path.is_file():
            self._show_error(
                "Invalid Checkpoint Path",
                f"Checkpoint path is not a file: {path}\nFix: choose a MiniAudioFM .pt checkpoint file.",
            )
            return

        save_png = bool(self.var_gen_png.get())
        self.player.stop()
        self.gen_cancel_event = threading.Event()
        cancel_event = self.gen_cancel_event
        self.gen_active = True
        self._gen_requested = clips
        self._gen_seq = int(getattr(self, "_gen_seq", 0)) + 1
        seq = self._gen_seq
        self.gen_results = []
        self.gen_listbox.delete(0, "end")
        self.btn_generate.state(["disabled"])
        self.btn_gen_cancel.state(["!disabled"])
        self.btn_gen_play.state(["disabled"])
        self.gen_progress.configure(value=0.0)
        self.gen_status_label.configure(text=f"Loading {path.name} and starting generation...", fg=MUTED)
        self.gen_preview_caption.configure(text="starting...")
        draw_placeholder_figure(
            self.gen_fig,
            "Generating audio...\nSampling with rectified flow and reconstructing with Griffin-Lim.",
        )
        self.gen_canvas.draw_idle()
        self.footer_status.configure(text="Generating audio...", fg=WARNING)
        output_dir = str(self.outputs_dir)

        def job(emit):
            res = generate_clips(
                path, output_dir, seed=seed, steps=steps, griffin_lim_iters=gl, num_clips=clips,
                save_png=save_png, emit=emit, cancel_event=cancel_event,
            )
            return {"seq": seq, "result": res, "cancelled": cancel_event.is_set(), "requested": clips}

        self._submit("gen", job)

    def _cancel_generation(self) -> None:
        if not self.gen_active:
            return
        self.gen_cancel_event.set()
        self.btn_gen_cancel.state(["disabled"])
        self.gen_status_label.configure(text="Cancelling - finishing the current clip...", fg=WARNING)
        self.footer_status.configure(text="Cancelling generation...", fg=WARNING)

    def _add_gen_result(self, ev: Dict) -> None:
        result = dict(ev)
        result.pop("type", None)
        self.gen_results.append(result)
        row = len(self.gen_results) - 1
        index = result.get("index", row + 1)
        seed = result.get("seed", "?")
        wav_name = Path(str(result.get("wav", "output.wav"))).name
        self.gen_listbox.insert("end", f"{int(index):02d}  seed {seed}  {wav_name}")
        self.gen_listbox.selection_clear(0, "end")
        self.gen_listbox.selection_set(row)
        self.gen_listbox.see(row)
        self.btn_gen_play.state(["!disabled"])
        self._show_generated_preview(result)

    def _show_generated_preview(self, result: Dict) -> None:
        try:
            sr = int(result["sample_rate"])
            hop = int(result["hop_length"])
            wave = result["waveform"]
            db = result["mel_db"]
            draw_audio_figure(
                self.gen_fig, wave, db, sr, hop,
                title=f"Generated clip {result.get('index', '?')} - seed {result.get('seed', '?')}",
            )
            self.gen_canvas.draw_idle()
            duration = len(wave) / float(sr) if sr else 0.0
            self.gen_preview_caption.configure(
                text=f"clip {result.get('index', '?')}/{result.get('total', '?')}  |  "
                     f"seed {result.get('seed', '?')}  |  {sr} Hz  |  {duration:.1f}s"
            )
        except Exception as exc:
            draw_placeholder_figure(self.gen_fig, "Could not render generated preview.\n" + str(exc)[:300])
            self.gen_canvas.draw_idle()
            self.gen_preview_caption.configure(text="preview unavailable")

    def _on_gen_list_select(self, _event=None) -> None:
        if not self.gen_results:
            return
        sel = self.gen_listbox.curselection()
        if not sel:
            return
        i = int(sel[0])
        if 0 <= i < len(self.gen_results):
            self._show_generated_preview(self.gen_results[i])

    def _handle_gen_event(self, ev: Dict) -> None:
        etype = ev.get("type")
        if etype == "progress":
            clip = int(ev.get("clip", 0))
            total = int(ev.get("total", 0))
            fraction = float(ev.get("fraction", 0.0))
            self.gen_progress.configure(value=max(0.0, min(100.0, fraction * 100.0)))
            self.gen_status_label.configure(text=str(ev.get("message", "Generating...")), fg=MUTED)
            self.footer_status.configure(text=f"Generating clip {clip}/{total}...", fg=WARNING)
        elif etype == "log":
            msg = str(ev.get("message", ""))
            level = str(ev.get("level", "info"))
            color = DANGER if level == "error" else (
                SUCCESS if level == "success" else (WARNING if level == "warning" else MUTED)
            )
            self.gen_status_label.configure(text=msg[:240], fg=color)
            if level in ("success", "warning", "error"):
                self.footer_status.configure(text=msg[:160], fg=color)
        elif etype == "result":
            self._add_gen_result(ev)
        elif etype == "__done__":
            resinfo = ev.get("result") or {}
            res = resinfo.get("result") or {}
            results = list(res.get("results") or [])
            self.gen_active = False
            self.btn_generate.state(["!disabled"])
            self.btn_gen_cancel.state(["disabled"])
            cancelled = bool(resinfo.get("cancelled"))
            requested = int(resinfo.get("requested", len(results)))
            if results:
                extra = "WAV + PNG" if any(r.get("png") for r in results) else "WAV"
                if cancelled or len(results) < requested:
                    self.gen_status_label.configure(
                        text=f"Generation cancelled - saved {len(results)} of {requested} clip(s) to outputs/ ({extra}).",
                        fg=WARNING,
                    )
                    self.footer_status.configure(
                        text=f"Generation cancelled - {len(results)} clip(s) saved", fg=WARNING
                    )
                else:
                    self.gen_status_label.configure(
                        text=f"Generated {len(results)} clip(s) to outputs/ ({extra}). Select a row to play.",
                        fg=SUCCESS,
                    )
                    self.footer_status.configure(text=f"Generated {len(results)} clip(s) in outputs/", fg=SUCCESS)
                    self.gen_progress.configure(value=100.0)
            else:
                if cancelled:
                    self.gen_status_label.configure(text="Generation cancelled - no clips were saved.", fg=WARNING)
                    self.footer_status.configure(text="Generation cancelled", fg=WARNING)
                else:
                    self.gen_status_label.configure(text="Generation finished but no clips were produced.", fg=WARNING)
                    self.footer_status.configure(text="Generation finished - no clips", fg=WARNING)
            self._inspect_gen_checkpoint(show_error=False)
        elif etype == "__error__":
            msg = str(ev.get("error") or "Unknown generation error.")
            tb = ev.get("traceback") or ""
            if tb:
                print(tb, file=sys.stderr)
            self.gen_active = False
            self.btn_generate.state(["!disabled"])
            self.btn_gen_cancel.state(["disabled"])
            self.gen_status_label.configure(text="Generation failed - see error message.", fg=DANGER)
            self.footer_status.configure(text="Generation failed", fg=DANGER)
            self.gen_progress.configure(value=0.0)
            title = ("Generation Failed (CUDA Out of Memory)" if "out of memory" in msg.lower()
                     else "Generation Error")
            self._show_error(title, msg, "Check the checkpoint, generation settings, and output folder, then try again.")

    def _play_selected_generated(self) -> None:
        if not self.gen_results:
            messagebox.showinfo(
                "No Generated Audio",
                "No generated clips yet.\nFix: configure the settings and click Generate Audio first.",
                parent=self.root,
            )
            return
        sel = self.gen_listbox.curselection()
        if not sel:
            idx = len(self.gen_results) - 1
            self.gen_listbox.selection_set(idx)
            self.gen_listbox.see(idx)
            self._show_generated_preview(self.gen_results[idx])
        else:
            idx = int(sel[0])
        if not (0 <= idx < len(self.gen_results)):
            self._show_error(
                "Playback Error",
                "The selected clip is no longer available.\nFix: generate a new clip and select it in the list.",
            )
            return
        result = self.gen_results[idx]
        wav = Path(str(result.get("wav", "")))
        self._play_file(wav, f"Generated clip {result.get('index', '?')} (seed {result.get('seed', '?')})")

    def _open_outputs_folder(self) -> None:
        try:
            self.outputs_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(self.outputs_dir))  # type: ignore[attr-defined]
            else:  # pragma: no cover - target platform is Windows
                import subprocess
                subprocess.Popen(["xdg-open", str(self.outputs_dir)])
        except Exception as exc:
            self._show_error(
                "Could Not Open Outputs Folder",
                f"Could not open '{self.outputs_dir}'. Details: {exc}\n"
                f"Fix: open File Explorer and navigate to: {self.outputs_dir}",
            )

    # ------------------------------------------------------------------ window close
    def _on_close(self) -> None:
        if self._closing:
            return
        if self.train_active:
            ok = messagebox.askyesno(
                "Training In Progress",
                "Training is still running.\n\nStop training and exit now?\n"
                "Progress since the last saved checkpoint will be lost.\n\n"
                "Tip: click Stop in the Training tab first to save a checkpoint before exiting.",
                parent=self.root,
            )
            if not ok:
                return
        elif self.gen_active:
            ok = messagebox.askyesno(
                "Generation In Progress",
                "Audio generation is still running.\n\nCancel generation and exit?\n"
                "Clips that already finished stay in the outputs/ folder.",
                parent=self.root,
            )
            if not ok:
                return
        self._closing = True
        try:
            self.stop_event.set()
            self.pause_event.clear()
            self.gen_cancel_event.set()
        except Exception:
            pass
        try:
            self._cancel_loss_redraw()
            if self._preview_debounce is not None:
                try:
                    self.root.after_cancel(self._preview_debounce)
                except Exception:
                    pass
                self._preview_debounce = None
        except Exception:
            pass
        try:
            self.player.stop()
        except Exception:
            pass
        if self._last_ds_temp_wav is not None:
            try:
                self._last_ds_temp_wav.unlink()
            except OSError:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print("MiniAudioFM could not start the Tkinter GUI:", exc)
        print("Fix: run on Windows 11 with a desktop session and a working Tk installation "
              "(test it with: python -m tkinter).")
        raise SystemExit(1)
    MiniAudioFMApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
