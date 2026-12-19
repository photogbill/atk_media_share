"""The analysis decode command lines (pure functions; the bench measures
exactly what the analyser runs)."""
from __future__ import annotations

from . import ffbin

#: analysis rates: name -> seconds between samples (None = keyframes only)
MODES = {"standard": 0.25, "fast": None, "thorough": 0.1}
#: the analysis picture: small and grey (plan M3: 320 px wide). 192 high so
#: a 32x32 grid gets whole 10x6 pixel cells (aspect is not needed for change)
ANALYSIS_W, ANALYSIS_H = 320, 192


def analysis_argv(ffmpeg, path, mode="standard", hw="", start=0.0,
                  w=ANALYSIS_W, h=ANALYSIS_H, threads=0):
    """ffmpeg -> raw grey w x h pictures on stdout, one per sample, with a
    showinfo line per picture on stderr carrying its container timestamp.

    Sampling uses `select` on the REAL timestamps, not the fps filter: fps
    would invent duplicate pictures across a recording break, and a stretch
    that was never recorded would then read as quiet (rule 4: honesty)."""
    step = MODES.get(mode, 0.25)
    argv = [str(ffmpeg), "-hide_banner", "-nostdin", "-nostats",
            "-loglevel", "level+info"]
    if threads:
        argv += ["-threads", str(int(threads))]
    if hw:
        argv += ["-hwaccel", hw]
    if step is None:
        argv += ["-skip_frame", "nokey"]
    if start and start > 0:
        argv += ["-ss", "%.3f" % start]
    argv += ["-copyts", "-i", str(path), "-an", "-sn", "-dn", "-map", "0:v:0"]
    vf = []
    if step is not None:
        # keep a picture when >= 95 % of the step has passed since the last
        # kept one; the first picture is always kept
        vf.append("select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,%g)'"
                  % (step * 0.95))
    vf += ["scale=%d:%d:flags=area" % (w, h), "format=gray", "showinfo"]
    argv += ["-vf", ",".join(vf), ] + ffbin.passthrough_args(ffmpeg) + [
             "-f", "rawvideo", "pipe:1"]
    return argv


def pcm_argv(ffmpeg, path, rate=16000):
    """ffmpeg -> mono s16le PCM at `rate` on stdout (the sound lanes)."""
    return [str(ffmpeg), "-hide_banner", "-nostdin", "-nostats",
            "-loglevel", "error", "-i", str(path), "-vn", "-sn", "-dn",
            "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "s16le",
            "pipe:1"]
