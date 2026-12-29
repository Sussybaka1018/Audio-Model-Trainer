# MiniAudioFM

MiniAudioFM is a self-contained Windows 11 Tkinter desktop app for training a tiny audio generation model **from scratch** with Rectified Flow Matching on log-mel spectrograms, then generating `.wav` audio through Griffin-Lim. There is no web UI, no pretrained model, and no pretrained vocoder.

This README's first line installs only the extra packages MiniAudioFM needs; it intentionally leaves your existing PyTorch installation untouched. If PyTorch is not installed yet, install a CUDA-enabled build for your NVIDIA GPU through the official PyTorch installation selector. Confirm that `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` prints `True` before training.

## Quick start

```bat
pip install numpy scipy soundfile librosa matplotlib pillow
python app.py
```

The app header shows the detected device, for example `CUDA ready | NVIDIA GeForce RTX 3060 | 12.0 GB VRAM | bf16: yes`. If CUDA is reported as unavailable, training still works on CPU, but it is much slower.

## Typical workflow

1. **Dataset tab**
   - Click **Browse...** to pick a folder, or click **Generate Dummy Synth Dataset** to create sine sweeps, chords, and filtered noise bursts with no external files needed.
   - **Scan Folder** recursively searches for `.wav`, `.mp3`, `.flac`, and `.ogg` files, splits them into fixed-duration mono, peak-normalized clips, and reports files found, clips loaded, and skipped files.
   - Corrupt or unreadable files are skipped and listed on the right instead of aborting the scan.
   - Choose **Sample rate**, **Mel bins**, **Clip duration**, and **Overlap** first. These audio settings are shared with the Training tab, so rescan after changing them.
   - Use the slider to step through clips, inspect the waveform and log-mel preview, and click **Play Sample** / **Stop** to listen through Windows `winsound`.
2. **Training tab**
   - Pick the model preset, precision, epochs, batch size, gradient accumulation, learning rate, weight decay, schedule, warmup, checkpoint interval, and preview interval.
   - Click **Start Training** for a fresh run. Training runs in a background thread, so the window stays responsive.
   - Use **Pause** (the button becomes **Continue**), **Stop** (finishes the current batch and saves a checkpoint), or **Resume** (continues from the selected checkpoint or `checkpoints/latest.pt`).
   - Watch the live loss curve, log console, ETA, and metrics. Every preview interval saves `previews/preview_epoch_XXXX.wav` plus `.png`, displays the spectrogram, and enables **Play Latest Preview**.
3. **Generate / Inference tab**
   - Select a `.pt` checkpoint and click **Load** to inspect its preset, parameter count, epoch, mel config, and normalization statistics. A blank field automatically falls back to `checkpoints/latest.pt`.
   - Set the seed, ODE sampling steps (10-25, default 16), Griffin-Lim iterations (default 32), number of clips, and whether to also save a spectrogram `.png`.
   - Click **Generate Audio**. Each finished clip appears in the list and is saved to `outputs/` as `miniaudiofm_YYYYmmdd_HHMMSS_NN.wav` (plus `.png` when enabled).
   - Select a row, double-click it, or click **Play Selected** to listen; **Stop** ends playback. **Cancel** stops generation after the clip currently being processed.

## How it works

- **Audio front end:** mono loading, peak normalization, an STFT with `n_fft=1024`, `hop_length=256`, `win_length=1024`, a Slaney-normalized mel filterbank, power-to-dB conversion, and per-dataset z-score normalization with clipping to `[-6, 6]`. Normalization statistics are stored in every checkpoint and reused at generation time.
- **Rectified Flow Matching:** for data `x1` and Gaussian noise `x0 ~ N(0, I)`, training samples `t ~ Uniform(0, 1)`, builds `x_t = (1 - t) * x0 + t * x1`, asks the network to predict the velocity `v = x1 - x0`, and minimizes the mean-squared error between the predicted and target velocity.
- **Model:** a lightweight time-conditioned 2D U-Net with FiLM-style residual blocks, downsampling/upsampling paths, a bottleneck self-attention block, and a zero-initialized output projection. The model is tiny enough for a single consumer GPU.
- **Sampling:** an Euler ODE solver integrates the learned velocity field from pure noise at `t = 0` to a denormalized log-mel spectrogram at `t = 1` (default 16 steps).
- **Vocoding:** no neural vocoder or pretrained audio model is used. The generated mel power spectrogram is converted to a magnitude spectrogram with cached non-negative multiplicative updates, then inverted to a waveform with Griffin-Lim (`librosa`), peak-normalized, and faded at the edges.

### Presets

| Preset | Base channels | Blocks per level | Parameters |
| --- | ---: | ---: | ---: |
| Tiny | 32 | 1 | 5,628,513 |
| Small | 48 | 2 | 17,464,465 |
| Medium | 64 | 2 | 31,035,585 |

All presets use channel multipliers `(1, 2, 4, 8)` and a 2D bottleneck attention block. The parameter count assumes the default 80 mel bins; changing mel bins changes the first/last convolution size slightly.

### Defaults and options

| Setting | Default | Notes |
| --- | --- | --- |
| Sample rate | 16000 Hz | 16000 or 22050 |
| Mel bins | 80 | 64, 80, or 128 |
| Clip duration | 2 s | 2, 4, or 8 s (overlap 0% by default; up to 75%) |
| Model preset | Tiny | Tiny, Small, Medium |
| Mixed precision | auto | Resolves to bf16 autocast when supported, otherwise fp16 autocast with GradScaler; bf16, fp16, and fp32 can be forced |
| Optimizer | AdamW | Learning rate 3e-4, weight decay 1e-4 by default |
| LR scheduler | cosine | Or constant; optional linear warmup (50 steps by default) |
| Gradient accumulation | 1 | Effective batch size is batch size times accumulation steps |
| Checkpoint every X epochs | 5 | 0 saves only at completion |
| Preview every X epochs | 2 | 0 disables periodic previews |
| ODE sampling steps | 16 | 10-25 in the Generate tab |
| Griffin-Lim iterations | 32 | Increase for cleaner but slower reconstruction |
| Clips per generation run | 2 | 1-32 |

## Files and folders

```text
app.py          Tkinter GUI, background task dispatch, audio playback
model.py        Rectified flow U-Net, presets, flow-matching loss, Euler sampler
dataset.py      Mel front end, dataset scanner, dummy synth generator, mel inversion
trainer.py      Training loop, checkpoints, previews, generation engine
requirements.txt
README.md
```

Created automatically while you use the app:

- `checkpoints/miniaudiofm_epoch_XXXX.pt` - epoch checkpoints
- `checkpoints/latest.pt` - copy of the most recently saved checkpoint
- `previews/preview_epoch_XXXX.wav` and `.png` - training previews
- `outputs/miniaudiofm_YYYYmmdd_HHMMSS_NN.wav` and optional `.png` - generated clips
- `dummy_synth_dataset/` - synthetic audio from **Generate Dummy Synth Dataset**
- `<temp>/MiniAudioFM/` - temporary dataset preview WAVs

## Audio Examples

- **Original (OG):** https://github.com/user-attachments/assets/02ed71ad-1294-43ac-8f11-d5a57f4565a5 ([OG.mp3](Examples/OG.mp3) · ![OG.png](Examples/OG.png))
- **Trained:** https://github.com/user-attachments/assets/feca7f5d-c950-4e99-a7a4-85297eac450c ([Trained.wav](Examples/Trained.wav) · ![Trained.png](Examples/Trained.png))

### Checkpoint contents

Each `.pt` checkpoint is a plain PyTorch dictionary saved with CPU tensors and written atomically. It contains:

- model weights (`model_state`) and full model architecture config (`model_config`)
- optimizer state (`optimizer_state`) and gradient scaler state (`scaler_state`)
- epoch counter (`epoch`) and global optimizer step (`global_step`)
- mel configuration (`mel_config`, including `n_fft`, hop length, mel bins, clip duration, and frame count) and top-level `sample_rate`
- clip overlap and normalization statistics (`normalization`: mean and standard deviation)
- training configuration (`train_config`), epoch history (`history`), app version, format version, and save timestamp

Resuming restores the model, optimizer, scaler, normalization, mel configuration, and data settings from the checkpoint. Set **Epochs** in the UI to the new total target (it must be larger than the checkpoint's epoch) and pick the desired precision; the app updates the relevant fields from the checkpoint before training continues. Model weights, mel configuration, and normalization statistics are also read from the checkpoint when generating audio, so a checkpoint is all you need to reproduce a generation setup.

## Troubleshooting

**CUDA out of memory during training**
Stop training and resume from `checkpoints/latest.pt` after applying the fixes shown in the error dialog: lower **Batch size** (for example from 16 to 8) and raise **Gradient accumulation steps** to keep the effective batch size similar, choose **Precision** `bf16`, pick the **Tiny** preset, lower **Clip duration** (for example from 8 s to 4 s or 2 s), and close other GPU applications. The app prints exact before/after values in the error message.

**CUDA out of memory during generation**
Close other GPU applications, lower **ODE sampling steps** within 10-25 (or lower **Griffin-Lim iterations**), or use a checkpoint with a smaller preset. Generation always processes one clip at a time.

**"No supported audio files" or empty folder**
Pick a folder that contains `.wav`, `.mp3`, `.flac`, or `.ogg` files; subfolders are scanned recursively. Audio settings are only scanned when you click **Scan Folder**. If you have no audio ready, use **Generate Dummy Synth Dataset** to test the complete pipeline.

**Audio files skipped as corrupt/unreadable**
The Dataset tab lists skipped files and the reason. Verify the file plays in a media player, or convert it to WAV/FLAC. Damaged files are skipped automatically and do not stop the scan. If every file in a folder fails, the scan shows an error with the number of skipped files.

**`.mp3` or `.ogg` cannot be decoded**
Update `soundfile` (libsndfile 1.2+ includes MP3 support) and `librosa`; MP3 loading falls back to `audioread`/ffmpeg when available.

**"Checkpoint has already completed N epoch(s)"**
Click **Resume** only after setting **Epochs** to a number larger than the checkpoint's epoch. The error dialog states the minimum value to enter.

**Playback fails**
Playback uses the Windows-only `winsound` module. Make sure a default output device is connected and the WAV file is not locked by another program. The generated WAV/PNG files remain usable even if playback is unavailable.

**PyTorch is missing or CUDA reports unavailable**
The packages installed by the first line of this README are the audio/GUI helpers only. Install a CUDA-enabled PyTorch build for your GPU, verify `torch.cuda.is_available()` returns `True`, and restart MiniAudioFM. Without CUDA the app still runs in CPU `fp32` mode, with a warning and much slower training.

**Where did my files go?**
Everything is relative to the project folder shown in the footer: `checkpoints/`, `previews/`, `outputs/`, and `dummy_synth_dataset/`. Use **Open Outputs Folder** in the Generate tab to jump straight to `outputs/`.
