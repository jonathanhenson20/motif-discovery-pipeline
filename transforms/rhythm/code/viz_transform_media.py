#!/usr/bin/env python3
"""Rhythm-transform demos: quantized MIDI, engraved PNG scores, MP3 + MP4.

Pipeline per sampled measure from ``jsonl/<dataset>.jsonl``:

  1. Apply transforms, then **quantize** to 1/12-beat grid (``rhythm_transform.GRID``).
  2. Write quantized MIDI, synthesize MP3, render **sheet-music PNG** (Lilypond).
  3. For each transform, write ``demo.mp4``: ref score → pause → transform score,
     with a playhead synced via **beat time** (``t_sec * bpm / 60``) so audio and
     video stay aligned on quantized patterns at a fixed tempo.

Output layout::

    transform_demos/<dataset>/pattern_XX/
        meta.json
        ref/
            pattern.mid   score.png   audio.mp3
        transforms/<slug>/
            pattern.mid   score.png   audio.mp3   compare.png   demo.mp4

Requires ``ffmpeg`` (``module load ffmpeg/4.1.1``) and Lilypond at
``/scratch/clabian2/tools/lilypond-2.24.4/bin/lilypond``.

Usage (via SLURM — preferred on BlueHive)::

    sbatch slurm/viz_transform_media.sbatch

Or directly::

    module load ffmpeg/4.1.1
    python viz_transform_media.py --dataset cocopops --num 2 --seed 0
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import json
import math
import random
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from music21 import environment, meter, note, stream, tempo as mtempo
from PIL import Image, ImageDraw, ImageFont

import rhythm_transform as R

BASE = Path(__file__).resolve().parent.parent
LILYPOND = Path(_os.path.join(_P.CONNOR_SCRATCH, "tools/lilypond-2.24.4/bin/lilypond"))
CONVERT = shutil.which("convert") or "/usr/bin/convert"
OUT_ROOT_NAME = "transform_demos"
DATASETS = ("cocopops", "essen", "nottingham")

TEMPO_BPM = 120
RT_AUG = 2.0
RT_DIM = 0.5
PAUSE_SEC = 0.5
TAIL_PAD_SEC = 0.5
FPS = 12
SAMPLE_RATE = 22050
MP3_BITRATE = "192k"
SCORE_DPI = 300

LY_INJECT = r"""
\paper {
  indent = 0\mm
  line-width = 150\mm
  tagline = ##f
  print-all-headers = ##f
  system-system-spacing = #'((basic-distance . 10) (padding . 0))
}
\layout {
  \context {
    \Score
    \override Staff.StaffSymbol.staff-space = #(dim 1.3 1)
    \override Staff.StaffSymbol.thickness = #1.2
  }
}
"""


def setup_lilypond() -> None:
    # Only write ~/.music21rc when the path isn't already correct. Concurrent
    # array tasks all writing this shared file can race and leave it momentarily
    # empty, which crashes music21 at import; skipping redundant writes avoids it.
    if not LILYPOND.exists():
        return
    try:
        us = environment.UserSettings()
        if str(us.get("lilypondPath") or "") == str(LILYPOND):
            return
        us["lilypondPath"] = str(LILYPOND)
    except Exception as exc:
        print(f"    music21 settings skip: {exc}")


setup_lilypond()


# ---------------------------------------------------------------------------
# Pattern prep
# ---------------------------------------------------------------------------

def prepare_pattern(pattern: R.Pattern, anchor_zero: bool = True) -> R.Pattern:
    """Quantize to grid and keep strict monophonic order.

    With ``anchor_zero`` (default) the earliest onset is shifted to 0. Pass
    ``anchor_zero=False`` to preserve absolute onsets, so a fragment that starts
    partway through its window keeps the leading rest where notes were dropped.
    """
    q = R.quantize_pattern(pattern)
    base = min((r for _, r, _ in q), default=0.0) if anchor_zero else 0.0
    out: R.Pattern = []
    for p, r, d in sorted(q, key=lambda n: (n[1], n[0])):
        rr = float(r) - base
        if out and rr <= out[-1][1]:
            rr = out[-1][1] + R.GRID
        out.append((int(p), rr, max(float(d), R.GRID)))
    return out


def pattern_span_beats(pattern: R.Pattern) -> float:
    return max((r + d for _, r, d in pattern), default=1.0)


def sec_to_beat(t_sec: float) -> float:
    return t_sec * TEMPO_BPM / 60.0


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def iter_candidates(jsonl_path: Path, min_notes: int, chunk_bars: int = 4):
    """Yield N-bar windows from a compiled ``<dataset>_processed.jsonl``.

    Slides a window of ``chunk_bars`` consecutive measures, makes note starts
    absolute (``measure["start"]`` is a piece-beat offset), shifts the earliest
    onset to 0, and reports the source bar length (``measure["dur"]``) so the
    score can be engraved in the original metric.
    """
    with jsonl_path.open() as f:
        for song_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            piece = song.get("metadata", {}).get("piece_name", f"song{song_index}")
            measures = song.get("measures", [])
            for start_m in range(len(measures) - chunk_bars + 1):
                window = measures[start_m:start_m + chunk_bars]
                bar_beats = float(window[0].get("dur") or 4.0)
                combined = []
                for m in window:
                    m_start = float(m.get("start", 0.0))
                    for nd in m.get("notes", []):
                        combined.append({**nd, "start": m_start + float(nd["start"])})
                if len(combined) < min_notes:
                    continue
                base = min(n["start"] for n in combined)
                for n in combined:
                    n["start"] = n["start"] - base
                yield (song_index, piece, start_m, window[0].get("num"),
                       bar_beats, combined)


def transform_pairs(
    ref: R.Pattern, seed: int, bar_beats: float, ref_span: float
) -> List[Tuple[str, str, R.Pattern, float, bool]]:
    """Return (slug, label, pattern, total_beats, anchor_zero) per transform.

    ``total_beats`` (whole-bar multiple) and ``anchor_zero=False`` are set for
    fragmentation so it renders inside the full reference window with the dropped
    notes shown as rests; for the others ``total_beats`` is None and onsets are
    re-anchored to 0.
    """
    frag_total = math.ceil(ref_span / bar_beats) * bar_beats if bar_beats > 0 else ref_span
    return [
        ("rt_aug", f"RT augmentation (×{RT_AUG})",
         prepare_pattern(R.rt(ref, alpha=RT_AUG)), None, True),
        ("rt_dim", f"RT diminution (×{RT_DIM})",
         prepare_pattern(R.rt(ref, alpha=RT_DIM)), None, True),
        ("ra", "RA (random time-warp)",
         prepare_pattern(R.ra(ref, seed=seed)), None, True),
        ("raoff", "RA-Off (altered durations)",
         prepare_pattern(R.ra_off(ref, seed=seed)), None, True),
        # "frag" excluded from the rhythm-only stage (compound transform). The
        # frag rendering path (frag_total / anchor_zero) is kept for later use.
        # ("frag", "Fragmentation",
        #  prepare_pattern(R.frag(ref, seed=seed), anchor_zero=False), frag_total, False),
    ]


# ---------------------------------------------------------------------------
# Sheet music → PNG
# ---------------------------------------------------------------------------

def pattern_to_stream(
    pattern: R.Pattern, bar_beats: float, total_beats: float | None = None
) -> stream.Part:
    """Engrave a pattern in a FIXED meter taken from the source bar length.

    The time signature is ``{round(bar_beats)}/4`` and never changes: a note that
    overflows a bar is tied across the barline into the next bar instead of
    inflating the meter. ``total_beats`` pads the part so trailing rests render
    (used by fragmentation to keep the full window length).
    """
    ts_num = max(1, int(round(bar_beats)))

    part = stream.Part()
    part.append(mtempo.MetronomeMark(number=TEMPO_BPM))
    part.append(meter.TimeSignature(f"{ts_num}/4"))
    for p, r, d in pattern:
        part.insert(float(r), note.Note(int(p), quarterLength=float(d)))
    # Pad to the full window so leading/trailing rests (e.g. dropped fragment
    # notes) are engraved; makeNotation fills gaps between notes with rests.
    span = pattern_span_beats(pattern)
    if total_beats and total_beats > span:
        part.insert(float(span), note.Rest(quarterLength=float(total_beats - span)))
    part.makeNotation(inPlace=True)
    return part


def inject_ly_layout(ly_text: str) -> str:
    if "\\paper" in ly_text:
        return ly_text
    return ly_text.replace("\\version", f"\\version\n{LY_INJECT}", 1)


def ensure_dir(path: Path) -> None:
    if path.exists() and not path.is_dir():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def flatten_png_white(png_path: Path) -> None:
    """Composite any transparency onto a white background."""
    img = Image.open(png_path).convert("RGBA")
    bg = Image.new("RGB", img.size, "white")
    bg.paste(img, mask=img.split()[3])
    bg.save(png_path, format="PNG", optimize=True)


def render_score_png(pattern: R.Pattern, out_png: Path, bar_beats: float = 4.0,
                     total_beats: float | None = None) -> bool:
    if not LILYPOND.exists():
        print(f"    Lilypond missing: {LILYPOND}")
        return False
    try:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ly_path = td_path / "score.ly"
            pattern_to_stream(pattern, bar_beats, total_beats).write("lily", fp=str(ly_path))
            ly_path.write_text(inject_ly_layout(ly_path.read_text()))
            pdf_base = td_path / "score"
            proc = subprocess.run(
                [str(LILYPOND), "-o", str(pdf_base), str(ly_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(f"    Lilypond: {proc.stderr[:180]}")
                return False
            pdf_path = td_path / "score.pdf"
            if not pdf_path.exists():
                return False
            tmp_png = td_path / "score_raw.png"
            subprocess.run(
                [CONVERT, "-density", str(SCORE_DPI), "-trim", "+repage",
                 str(pdf_path), str(tmp_png)],
                check=True,
                capture_output=True,
            )
            if not tmp_png.exists():
                return False
            shutil.copy(tmp_png, out_png)
            flatten_png_white(out_png)
        return out_png.exists() and out_png.stat().st_size > 500
    except Exception as exc:
        print(f"    score PNG skip: {exc}")
        return False


def make_compare_png(
    ref_png: Path,
    trans_png: Path,
    out_png: Path,
    ref_label: str,
    trans_label: str,
) -> None:
    """Stack ref + transform scores with clean labels."""
    ref = Image.open(ref_png).convert("RGB")
    trans = Image.open(trans_png).convert("RGB")
    width = max(ref.width, trans.width)
    header = 44
    gap = 18
    height = header + ref.height + gap + header + trans.height + 16
    canvas = Image.new("RGB", (width + 32, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    def paste_row(img: Image.Image, y: int, label: str) -> int:
        draw.text((16, y), label, fill="#222222", font=font)
        y += header
        x = 16 + (width - img.width) // 2
        canvas.paste(img, (x, y))
        return y + img.height

    y = 8
    y = paste_row(ref, y, f"Reference — {ref_label}")
    y += gap
    paste_row(trans, y, f"Transformed — {trans_label}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def synthesize_midi(midi_path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    audio = np.asarray(pm.synthesize(fs=sr), dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = np.max(np.abs(audio))
    if peak > 1e-9:
        audio = audio / peak * 0.9
    return audio


def write_wav(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    audio_i16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_i16.tobytes())


def midi_to_mp3(midi_path: Path, mp3_path: Path, ffmpeg: str) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "clip.wav"
        write_wav(wav_path, synthesize_midi(midi_path))
        subprocess.run(
            [ffmpeg, "-y", "-i", str(wav_path),
             "-codec:a", "libmp3lame", "-b:a", MP3_BITRATE, str(mp3_path)],
            check=True, capture_output=True,
        )


def load_mp3_audio(mp3_path: Path, ffmpeg: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode MP3 to mono float32 — same bytes you hear in audio.mp3."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        wav_path = Path(tmp.name)
        subprocess.run(
            [ffmpeg, "-y", "-i", str(mp3_path), "-ar", str(sr), "-ac", "1", str(wav_path)],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav_path), "r") as wf:
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return samples.astype(np.float32) / 32767.0


def build_playback_from_mp3(mp3_path: Path, ffmpeg: str, tail_pad: float, sr: int) -> Tuple[np.ndarray, float]:
    audio = load_mp3_audio(mp3_path, ffmpeg, sr)
    if tail_pad > 0:
        gap = np.zeros(int(round(tail_pad * sr)), dtype=np.float32)
        audio = np.concatenate([audio, gap])
    return audio, len(audio) / sr


def _audio_identity_check(
    ref_audio: np.ndarray,
    trans_audio: np.ndarray,
    label: str,
) -> None:
    """Warn if ref and transform clips are nearly identical."""
    n = min(len(ref_audio), len(trans_audio))
    if n < 100:
        return
    corr = float(np.corrcoef(ref_audio[:n], trans_audio[:n])[0, 1])
    if corr > 0.98:
        print(f"    WARNING {label}: ref/trans audio corr={corr:.4f} — clips may sound identical")


# ---------------------------------------------------------------------------
# MP4 — playhead synced on beat timeline; audio from standalone MP3 clips
# ---------------------------------------------------------------------------

def load_score_img(png_path: Path) -> np.ndarray:
    img = Image.open(png_path).convert("RGB")
    return np.asarray(img) / 255.0


def init_score_panel(ax, img: np.ndarray, title: str):
    """Set up static artists for one score panel. Returns artists to update per frame."""
    from matplotlib.patches import Rectangle as MplRect
    h, w = img.shape[0], img.shape[1]
    im = ax.imshow(img, aspect="auto", interpolation="bilinear",
                   extent=[0, w, h, 0], zorder=1)
    dim = ax.imshow(np.zeros((h, w, 4), dtype=np.float32),
                    aspect="auto", interpolation="nearest",
                    extent=[0, w, h, 0], zorder=2)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left", pad=6, fontweight="bold")
    # Progress bar in a child axes using axes-fraction coordinates so it doesn't
    # disturb the score ylim. Rectangle.set_width(frac) is used each frame.
    bar_ax = ax.inset_axes([0.0, -0.06, 1.0, 0.04])
    bar_ax.axis("off")
    bar_ax.add_patch(MplRect((0, 0), 1, 1, color="#dddddd", zorder=1,
                              transform=bar_ax.transAxes))
    bar_fill = MplRect((0, 0), 0, 1, color="#d32f2f", zorder=2,
                        transform=bar_ax.transAxes)
    bar_ax.add_patch(bar_fill)
    return {"im": im, "dim": dim, "bar_fill": bar_fill}


def update_score_panel(artists, cursor_beat: float, span_beats: float,
                       *, active: bool, show_playhead: bool):
    """Update per-frame state without clearing/redrawing static artists."""
    dim_alpha = 0.0 if active else 0.45
    # Only reallocate the overlay array on state transitions (active ↔ inactive).
    if artists.get("_dim_alpha") != dim_alpha:
        h, w = artists["im"].get_array().shape[:2]
        overlay = np.ones((h, w, 4), dtype=np.float32)
        overlay[:, :, 3] = dim_alpha
        artists["dim"].set_data(overlay)
        artists["_dim_alpha"] = dim_alpha

    frac = 0.0
    if show_playhead and span_beats > 0:
        frac = min(max(cursor_beat / span_beats, 0.0), 1.0)
    artists["bar_fill"].set_width(frac)


def make_demo_mp4(
    ref_png: Path,
    trans_png: Path,
    ref_mp3: Path,
    trans_mp3: Path,
    ref_pat: R.Pattern,
    trans_pat: R.Pattern,
    ref_label: str,
    trans_label: str,
    title: str,
    out_mp4: Path,
    ffmpeg: str,
) -> None:
    if not ref_mp3.exists():
        raise FileNotFoundError(f"ref audio missing: {ref_mp3}")
    if not trans_mp3.exists():
        raise FileNotFoundError(f"transform audio missing: {trans_mp3}")

    ref_img = load_score_img(ref_png)
    trans_img = load_score_img(trans_png)
    ref_span = pattern_span_beats(ref_pat)
    trans_span = pattern_span_beats(trans_pat)

    # Audio from the standalone MP3 clips (ref rendered first in main loop).
    ref_audio, ref_dur = build_playback_from_mp3(ref_mp3, ffmpeg, TAIL_PAD_SEC, SAMPLE_RATE)
    trans_audio, trans_dur = build_playback_from_mp3(trans_mp3, ffmpeg, TAIL_PAD_SEC, SAMPLE_RATE)
    _audio_identity_check(ref_audio, trans_audio, title)

    pause = np.zeros(int(round(PAUSE_SEC * SAMPLE_RATE)), dtype=np.float32)
    audio = np.concatenate([ref_audio, pause, trans_audio])
    total_dur = len(audio) / SAMPLE_RATE
    n_frames = max(1, int(math.ceil(total_dur * FPS)))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Tell matplotlib's animation writer where ffmpeg lives.
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    from matplotlib.animation import FFMpegWriter

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wav_path = td_path / "audio.wav"
        write_wav(wav_path, audio)

        fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
        fig.patch.set_facecolor("white")
        fig.suptitle(title, fontsize=11, y=0.98)
        status = fig.text(0.5, 0.01, "", ha="center", fontsize=9, color="#555555")

        # Initialize artists once; update in-place each frame (avoids tight_layout in loop).
        ref_artists = init_score_panel(axes[0], ref_img, f"Reference — {ref_label}")
        trans_artists = init_score_panel(axes[1], trans_img, f"Transformed — {trans_label}")
        fig.tight_layout(rect=[0, 0.03, 1, 0.93])

        # Stream frames directly to ffmpeg — no per-frame PNG files written to disk.
        silent = td_path / "silent.mp4"
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p",
                                          "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
        with writer.saving(fig, str(silent), dpi=90):
            for frame in range(n_frames):
                t = frame / FPS
                if t < ref_dur:
                    beat_ref = sec_to_beat(t)
                    beat_trans = 0.0
                    ref_active, trans_active = True, False
                    ref_ph, trans_ph = True, False
                    phase = "Reference"
                elif t < ref_dur + PAUSE_SEC:
                    beat_ref = ref_span
                    beat_trans = 0.0
                    ref_active, trans_active = True, False
                    ref_ph, trans_ph = True, False
                    phase = "—"
                else:
                    t2 = min(t - ref_dur - PAUSE_SEC, trans_dur)
                    beat_ref = ref_span
                    beat_trans = sec_to_beat(t2)
                    ref_active, trans_active = False, True
                    ref_ph, trans_ph = False, True
                    phase = "Transformed"

                update_score_panel(ref_artists, beat_ref, ref_span,
                                   active=ref_active, show_playhead=ref_ph)
                update_score_panel(trans_artists, beat_trans, trans_span,
                                   active=trans_active, show_playhead=trans_ph)
                status.set_text(phase)
                writer.grab_frame()
        plt.close(fig)

        subprocess.run(
            [ffmpeg, "-y", "-i", str(silent), "-i", str(wav_path),
             "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
             "-t", f"{total_dur:.6f}", str(td_path / "final.mp4")],
            check=True, capture_output=True,
        )
        shutil.move(str(td_path / "final.mp4"), str(out_mp4))


def make_comparison_mp4(
    ref_art: dict,
    trans_records: list,
    ref_pat: R.Pattern,
    title: str,
    out_mp4: Path,
    ffmpeg: str,
) -> None:
    """Single MP4 cycling through all transforms: ref plays, then each transform in turn.

    Top panel always shows the reference score; bottom panel swaps to each
    transform's score when that segment plays.
    """
    ref_mp3 = ref_art.get("mp3")
    ref_png = ref_art.get("png")
    if not (ref_mp3 and ref_mp3.exists() and ref_png and ref_png.exists()):
        return

    valid = [(r["slug"], r["label"], r["trans_pat"], r["png"], r["mp3"])
             for r in trans_records
             if r.get("png") and r["png"] and r["png"].exists()
             and r.get("mp3") and r["mp3"] and r["mp3"].exists()]
    if not valid:
        return

    ref_audio, ref_dur = build_playback_from_mp3(ref_mp3, ffmpeg, TAIL_PAD_SEC, SAMPLE_RATE)
    pause_samp = np.zeros(int(round(PAUSE_SEC * SAMPLE_RATE)), dtype=np.float32)
    ref_span = pattern_span_beats(ref_pat)

    trans_audios, trans_durs, trans_spans, trans_labels, trans_imgs_paths = [], [], [], [], []
    for slug, label, tpat, tpng, tmp3 in valid:
        ta, td = build_playback_from_mp3(tmp3, ffmpeg, TAIL_PAD_SEC, SAMPLE_RATE)
        trans_audios.append(ta)
        trans_durs.append(td)
        trans_spans.append(pattern_span_beats(tpat))
        trans_labels.append(label)
        trans_imgs_paths.append(tpng)

    # Audio: ref + pause + trans0 + pause + trans1 + ...
    audio_parts = [ref_audio, pause_samp]
    for ta in trans_audios:
        audio_parts.extend([ta, pause_samp])
    audio = np.concatenate(audio_parts[:-1])
    total_dur = len(audio) / SAMPLE_RATE
    n_frames = max(1, int(math.ceil(total_dur * FPS)))

    # Build playback timeline: (t_start, t_end, is_ref, trans_idx)
    segs: list = []
    t_cur = 0.0
    segs.append((t_cur, t_cur + ref_dur, True, -1))
    t_cur += ref_dur + PAUSE_SEC
    for i, td in enumerate(trans_durs):
        segs.append((t_cur, t_cur + td, False, i))
        t_cur += td + PAUSE_SEC

    ref_img = load_score_img(ref_png)
    trans_imgs = [load_score_img(p) for p in trans_imgs_paths]

    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    from matplotlib.animation import FFMpegWriter

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td_:
        td_path = Path(td_)
        wav_path = td_path / "audio.wav"
        write_wav(wav_path, audio)

        fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
        fig.patch.set_facecolor("white")
        fig.suptitle(title, fontsize=11, y=0.98)
        status = fig.text(0.5, 0.01, "", ha="center", fontsize=9, color="#555555")

        ref_artists = init_score_panel(axes[0], ref_img, "Reference")
        trans_artists = init_score_panel(axes[1], trans_imgs[0], trans_labels[0])
        fig.tight_layout(rect=[0, 0.03, 1, 0.93])

        cur_trans = 0

        silent = td_path / "silent.mp4"
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p",
                                          "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
        with writer.saving(fig, str(silent), dpi=90):
            for frame in range(n_frames):
                t = frame / FPS
                beat_ref, beat_trans = 0.0, 0.0
                ref_active = trans_active = False
                ref_ph = trans_ph = False
                phase = "—"
                active_trans_idx = cur_trans

                for t_start, t_end, is_ref, tidx in segs:
                    if t_start <= t <= t_end:
                        elapsed = t - t_start
                        if is_ref:
                            beat_ref = sec_to_beat(elapsed)
                            ref_active = ref_ph = True
                            phase = "Reference"
                        else:
                            beat_trans = sec_to_beat(elapsed)
                            trans_active = trans_ph = True
                            active_trans_idx = tidx
                            phase = trans_labels[tidx]
                        break

                # Swap bottom panel when transform changes.
                if active_trans_idx != cur_trans:
                    new_img = trans_imgs[active_trans_idx]
                    h, w = new_img.shape[:2]
                    trans_artists["im"].set_data(new_img)
                    trans_artists["im"].set_extent([0, w, h, 0])
                    axes[1].set_xlim(0, w)
                    axes[1].set_ylim(h, 0)
                    axes[1].set_title(trans_labels[active_trans_idx],
                                      fontsize=10, loc="left", pad=6, fontweight="bold")
                    trans_artists["_dim_alpha"] = None  # force overlay redraw
                    cur_trans = active_trans_idx

                active_span = trans_spans[cur_trans]
                update_score_panel(ref_artists, beat_ref, ref_span,
                                   active=ref_active, show_playhead=ref_ph)
                update_score_panel(trans_artists, beat_trans, active_span,
                                   active=trans_active, show_playhead=trans_ph)
                status.set_text(phase)
                writer.grab_frame()
        plt.close(fig)

        subprocess.run(
            [ffmpeg, "-y", "-i", str(silent), "-i", str(wav_path),
             "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
             "-t", f"{total_dur:.6f}", str(td_path / "final.mp4")],
            check=True, capture_output=True,
        )
        shutil.move(str(td_path / "final.mp4"), str(out_mp4))


# ---------------------------------------------------------------------------
# Piano roll → PNG
# ---------------------------------------------------------------------------

# One colour per transform type so the combined PNG is easy to read at a glance.
ROLL_COLORS = {
    "ref":    "#2196f3",
    "rt_aug": "#e53935",
    "rt_dim": "#fb8c00",
    "ra":     "#8e24aa",
    "raoff":  "#00897b",
    "frag":   "#6d4c41",
}
ROLL_DEFAULT_COLOR = "#546e7a"


def render_piano_roll_png(
    pattern: R.Pattern,
    out_png: Path,
    title: str = "",
    color: str = ROLL_DEFAULT_COLOR,
) -> bool:
    """Render a piano-roll PNG: time (beats) on X, MIDI pitch on Y."""
    if not pattern:
        return False
    try:
        from matplotlib.patches import Rectangle as MplRect
        pitches = [p for p, _, _ in pattern]
        p_min, p_max = min(pitches), max(pitches)
        span = pattern_span_beats(pattern)

        fig_w = max(5.0, span * 0.9)
        fig, ax = plt.subplots(figsize=(fig_w, 2.8))
        ax.set_facecolor("#f4f4f4")
        fig.patch.set_facecolor("white")

        for p, r, d in pattern:
            ax.add_patch(MplRect((r, p - 0.45), d, 0.9,
                                  facecolor=color, alpha=0.88,
                                  edgecolor="white", linewidth=0.4))

        # Beat grid
        for b in range(int(math.ceil(span)) + 1):
            ax.axvline(b, color="#cccccc", linewidth=0.5, zorder=0)

        margin = 1.5
        ax.set_xlim(-0.05, span + 0.05)
        ax.set_ylim(p_min - margin, p_max + margin)
        ax.set_xlabel("beats", fontsize=7)
        ax.set_ylabel("pitch", fontsize=7)
        ax.tick_params(labelsize=6)
        if title:
            ax.set_title(title, fontsize=8, fontweight="bold", pad=3)

        fig.tight_layout(pad=0.4)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out_png.exists() and out_png.stat().st_size > 200
    except Exception as exc:
        print(f"    piano roll skip: {exc}")
        plt.close("all")
        return False


# ---------------------------------------------------------------------------
# Combined comparison PNGs (reuses already-generated individual PNGs)
# ---------------------------------------------------------------------------

def make_combined_png(rows: List[Tuple[str, Path]], out_png: Path, header: str = "") -> None:
    """Stack (label, image_path) pairs vertically into one comparison PNG.

    Reuses images already on disk — no re-rendering.
    """
    loaded = [(lbl, Image.open(p).convert("RGB")) for lbl, p in rows
              if p and p.exists()]
    if not loaded:
        return

    label_h = 28
    gap = 6
    pad = 10
    width = max(img.width for _, img in loaded)
    total_h = gap
    if header:
        total_h += label_h
    for _, img in loaded:
        total_h += label_h + img.height + gap

    canvas = Image.new("RGB", (width + pad * 2, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    y = gap
    if header:
        draw.text((pad, y), header, fill="#111111", font=font)
        y += label_h

    for lbl, img in loaded:
        draw.text((pad, y), lbl, fill="#333333", font=font)
        y += label_h
        x = pad + (width - img.width) // 2
        canvas.paste(img, (x, y))
        y += img.height + gap

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Per-pattern render
# ---------------------------------------------------------------------------

def render_variant(
    pattern: R.Pattern,
    out_dir: Path,
    ffmpeg: str | None,
    slug: str = "ref",
    midi_program: int = 48,  # 48 = String Ensemble 1; sustains until note-off
    bar_beats: float = 4.0,
    total_beats: float | None = None,
    anchor_zero: bool = True,
) -> dict:
    ensure_dir(out_dir)
    mid = out_dir / "pattern.mid"
    png = out_dir / "score.png"
    roll = out_dir / "piano_roll.png"
    mp3 = out_dir / "audio.mp3"
    R.pattern_to_midi(pattern, mid, tempo=TEMPO_BPM, program=midi_program,
                      anchor_zero=anchor_zero)
    ok_png = render_score_png(pattern, png, bar_beats=bar_beats, total_beats=total_beats)
    if ok_png and not png.exists():
        ok_png = False
    color = ROLL_COLORS.get(slug, ROLL_DEFAULT_COLOR)
    ok_roll = render_piano_roll_png(pattern, roll, color=color)
    ok_mp3 = False
    if ffmpeg:
        try:
            midi_to_mp3(mid, mp3, ffmpeg)
            ok_mp3 = mp3.exists()
        except subprocess.CalledProcessError:
            pass
    return {"midi": mid,
            "png": png if ok_png else None,
            "roll": roll if ok_roll else None,
            "mp3": mp3 if ok_mp3 else None,
            "pattern": pattern}


def main():
    parser = argparse.ArgumentParser(description="Quantized transform demos: scores + piano rolls + MP3s")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--num", type=int, default=1)
    parser.add_argument("--min-notes", type=int, default=4)
    parser.add_argument("--chunk-bars", type=int, default=4, choices=[1, 2, 4, 8],
                        help="bars per demo window (sourced from compiled_jsonl)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jsonl-dir", type=Path, default=BASE / "compiled_jsonl")
    parser.add_argument("--out-dir", type=Path, default=BASE / OUT_ROOT_NAME)
    parser.add_argument("--ffmpeg", type=str, default=None)
    parser.add_argument("--clean-dataset", action="store_true",
                        help="remove existing output dir for this dataset before rendering")
    args = parser.parse_args()

    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        print("WARNING: ffmpeg not found — MP3s will be skipped. Run: module load ffmpeg/4.1.1")

    jsonl_path = args.jsonl_dir / f"{args.dataset}_processed.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(jsonl_path)

    ds_root = args.out_dir / args.dataset
    if args.clean_dataset and ds_root.exists():
        shutil.rmtree(ds_root)

    candidates = list(iter_candidates(jsonl_path, args.min_notes, args.chunk_bars))
    if not candidates:
        print(f"[{args.dataset}] no {args.chunk_bars}-bar candidates")
        return

    rng = random.Random(args.seed)
    chosen = rng.sample(candidates, min(args.num, len(candidates)))

    manifest = []
    for i, (song_index, piece, m_idx, m_num, bar_beats, notes) in enumerate(chosen):
        pat_id = f"pattern_{i:02d}"
        work = ds_root / pat_id
        ensure_dir(work)
        ref = prepare_pattern(R.notes_to_pattern(notes))
        ref_span = pattern_span_beats(ref)
        # Mix the dataset into the transform seed so the per-dataset demo patterns
        # don't all draw the identical random transform (e.g. the same fragment).
        ds_off = sum(ord(c) for c in args.dataset) * 101
        seed = args.seed + ds_off + i
        title = f"{args.dataset} · {piece} · m.{m_num} · {args.chunk_bars}-bar"

        ref_dir = work / "ref"
        ref_art = render_variant(ref, ref_dir, ffmpeg, slug="ref", bar_beats=bar_beats)

        entry = {
            "pattern_id": pat_id,
            "dataset": args.dataset,
            "piece_name": piece,
            "song_index": song_index,
            "measure_index": m_idx,
            "measure_num": m_num,
            "n_notes": len(ref),
            "chunk_bars": args.chunk_bars,
            "bar_beats": bar_beats,
            "tempo_bpm": TEMPO_BPM,
            "quantization_grid": R.GRID,
            "ref": {"dir": "ref", "files": _file_list(ref_art)},
            "transforms": [],
        }

        # score rows and piano-roll rows for combined PNGs (ref first, then transforms).
        score_rows: List[Tuple[str, Path]] = []
        roll_rows:  List[Tuple[str, Path]] = []
        if ref_art.get("png"):
            score_rows.append(("Reference", ref_art["png"]))
        if ref_art.get("roll"):
            roll_rows.append(("Reference", ref_art["roll"]))

        for slug, label, trans, total_beats, anchor_zero in transform_pairs(
            ref, seed, bar_beats, ref_span
        ):
            tdir = work / "transforms" / slug
            tart = render_variant(trans, tdir, ffmpeg, slug=slug, bar_beats=bar_beats,
                                  total_beats=total_beats, anchor_zero=anchor_zero)
            trec = {"slug": slug, "label": label, "dir": f"transforms/{slug}",
                    "files": _file_list(tart)}
            entry["transforms"].append(trec)

            if tart.get("png"):
                score_rows.append((label, tart["png"]))
            if tart.get("roll"):
                roll_rows.append((label, tart["roll"]))

        # Combined PNGs — reuse individual PNGs already on disk, no re-rendering.
        if score_rows:
            make_combined_png(score_rows, work / "combined_score.png", header=title)
            print(f"  [{pat_id}] combined_score.png")
        if roll_rows:
            make_combined_png(roll_rows, work / "combined_piano_roll.png", header=title)
            print(f"  [{pat_id}] combined_piano_roll.png")

        meta_path = work / "meta.json"
        with meta_path.open("w") as f:
            json.dump(entry, f, indent=2)
        manifest.append(entry)

    with (ds_root / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    n_mp3 = sum(
        f.count(".mp3")
        for e in manifest
        for flist in [e["ref"]["files"]] + [t["files"] for t in e["transforms"]]
        for f in flist
    )
    print(f"[{args.dataset}] {len(manifest)} patterns -> {ds_root}")
    print(f"  scores + piano rolls + {n_mp3} MP3s")


def _file_list(art: dict) -> List[str]:
    files = []
    if art.get("midi"):
        files.append("pattern.mid")
    if art.get("png"):
        files.append("score.png")
    if art.get("roll"):
        files.append("piano_roll.png")
    if art.get("mp3"):
        files.append("audio.mp3")
    return files


if __name__ == "__main__":
    main()
