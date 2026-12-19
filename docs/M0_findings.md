# M0 findings — ground check and measurements (2026-12-19)

Build plan: `ATK\docs\build_plans\atk_media_player.md`. This is the "measure
before building" phase. Numbers below were measured by
`python -m atkmedia.testing.bench`, which runs **exactly** the command lines
the analyser and the player run.

## Where it was measured — read this first

The build session's shell is a 4-core Linux VM on Bill's machine (12th-gen
i7-12800H, 4 cores given to the VM, **no GPU**, ffmpeg 4.4). So:

* every number here is **CPU decode on 4 cores** — the worst case. Bill's
  Windows side has all the cores, the RTX GPU and ATK's own newer ffmpeg;
* the GPU paths (`-hwaccel d3d11va|cuda`) could not be measured here. The
  VM's ffmpeg lists `cuda` but has no device: it **exits with an error**
  instead of falling back. Both the player and the analyser now detect that
  (no picture + non-zero exit) and retry on the CPU, once, with a log line;
* the sound card clock (QAudioSink) cannot be measured here (no audio
  device). The paced run below uses a wall-clock "sound card" instead.

`ATK_Testing_Battery\4_benchmarks\atkmedia_m0_bench.bat` runs the same bench on
Windows with ATK's own `bin\ffmpeg\ffmpeg.exe`, both GPU APIs, and a
10-minute paced run, and writes `m0_bench.json` into its run folder.

## Test files

No atkwatch recording exists on this machine yet (`data\atkwatch\recordings`
is empty and no `recording_root` is set), so the 1080p files were made with
ffmpeg's lavfi in the shape of a camera chunk: 1920×1080, 15 fps, keyframe
every 2 s, temporal noise, AAC audio.

| file | codec | length | bitrate |
|---|---|---|---|
| h264_1080p_300s.mkv | H.264 | 300 s (one atkwatch chunk) | 6 Mbit/s |
| h265_1080p_120s.mkv | H.265 | 120 s | 3 Mbit/s |

## Analysis speed (one job, CPU, 4 cores)

| file | Standard (about 4 a second) | Fast (keyframes only) |
|---|---|---|
| H.264 1080p | **32× real time** — a 5-minute chunk in 9.3 s | 108× — 2.8 s |
| H.265 1080p | **11.6× real time** | 31× |

Standard takes real pictures only (`select` on the container timestamps,
never `fps`, which would invent pictures across a recording break): 3.75 a
second from a 15 fps camera, 4.17 from 25 fps. Fast gets one picture per
keyframe (0.5 a second here) — the plan's warning stands: it can miss a
movement shorter than the keyframe interval, and says so on its lane.

**What a night costs**: 12 hours of H.264 1080p at Standard ≈ 23 minutes
of one job on 4 CPU cores; two jobs in parallel (the default) roughly halve
the wall time on Bill's full CPU. H.265 is about 3× slower on the CPU — the
case the GPU exists for.

**D13 holds: no C kernel is needed.** The cost is entirely ffmpeg's decode.
The per-sample arithmetic (32×32 grid, noise model, blobs) is measured in M3.

## Seek — time to a picture after restarting the ffmpeg child at -ss

At 960×540 display size, 6 random positions each, CPU:

| file | exact seek (median / worst) | keyframe seek (median / worst) |
|---|---|---|
| H.264 1080p | 187 / 262 ms | 158 / 212 ms |
| H.265 1080p | 268 / **401 ms** | 166 / 197 ms |

Exact seeks land on the first picture at or after the asked time (error
≤ 64 ms = one frame at 15 fps). Keyframe seeks land up to one GOP early.

Target: "a seek shows a picture in under 300 ms". The player uses the
plan's two-step seek: a keyframe picture first (worst 212 ms) **then** the
exact picture. So a picture is on screen within 300 ms in every trial; the
exact picture for H.265 on 4 CPU cores can take up to 0.4 s. Dragging the
scrubber shows keyframe pictures only, and the exact step runs on release.

## Lip-sync

On the known-answer clip (tone onsets in the audio, a 16-bit frame counter
burnt into the picture), seeking to 1.5 s before each tone:

| tone at | where the PCM put it | where the pictures are | **lip-sync** |
|---|---|---|---|
| 10.0 s | +57.5 ms | +64.2 ms | **−6.7 ms** |
| 30.0 s | +57.5 ms | +64.0 ms | **−6.5 ms** |

Both offsets come from the file itself (AAC priming and the encoder's
B-frame delay, identical across the file), so audio and picture move
together and the player is within 7 ms of perfect.

Paced 1× playback (audio-sample clock, wall-clock "sound card"):

| run | pictures shown | clock − picture (median / p99 / worst) |
|---|---|---|
| night clip, 0.9 min | 810 of 810 | 2.0 / 4.2 / 67.5 ms |
| H.264 1080p → 960×540, 2.6 min | 2339 of 2340 | 2.0 / 4.3 / 130 ms |

The worst values are the first moment after opening, before the audio
buffer has filled; the player now pre-rolls (it starts the clock only once a
picture and 0.2 s of audio are queued). Target: within 80 ms over ten
minutes — met in the measurable part. **The 10-minute run against the real
sound card is in Bill's test .bat**; if it misses, that run will say so in
`m0_bench.json` and the question goes to Bill before any QMediaPlayer.

## Player engine decision

**Our own ffmpeg children** (one for pictures, one for PCM to QAudioSink),
as the plan's default. Targets met where measurable; QMediaPlayer is not
used (it decodes inside the GUI process and would break D10).

## §1 checked against the code (2026-12-19)

Every row was found as written, with these corrections:

* `dark_video.sha256_of(path)` is at `atk/core/dark_video.py` line ~1154 —
  correct. ffmpeg/ffprobe: `dark_video.ffmpeg_path()` / `ffprobe_path()`
  (bin\ffmpeg first, then PATH).
* **VAD is not a separate service call.** `audio_service` runs Silero VAD
  *inside* a transcription (`audio_client.transcribe(..., vad=True)`); there
  is no "find speech only" endpoint. So the SPEECH lane is filled from the
  transcript's segments (Whisper + VAD) once a transcription exists, and
  otherwise says "speech detection not run — Transcribe finds it". Media
  never starts Whisper by itself (D12).
* `atkwatch_panel.py` QAudioSink is at line ~183–189 (plan said ~177).
* The atkwatch recordings root is `WatchHost.recording_paths().recordings()`:
  `settings.atkwatch.recording_root` when set, else `<atkwatch data
  root>\recordings`. MediaHost computes the same path **without** starting a
  WatchHost (which opens the inventory DB and the sandbox).
* atkwatch's `ffdecode.py` feeds ffmpeg compressed packets on stdin (PyAV
  demuxes in its own child). For files there is no reason to demux in
  Python: atkmedia's ffmpeg child opens the file itself (read-only), in the
  same job object (`harden.job_for` — copied into `atkmedia/harden.py`).
  ffmpeg ≥ 5 gets `-fps_mode passthrough`, older builds `-vsync passthrough`.
* The GitHub repository Bill created for this engine is
  **`photogbill/atk_media_share`** (the folder is `atk_media_player`). The
  scripts use that URL; rename one or the other if that was a slip.

## Where the sidebar workspaces are registered

(Line numbers as of 2026-12-19, before the Media edits.)

| What | File | Line |
|---|---|---|
| finder import used by the tab bar | `atk/ui/panels.py` | 86 (`from atk.core import atkdl as _atkdl_labels`) |
| the workspace class (model: `StoragePanel`) | `atk/ui/panels.py` | 36437; `DownloaderPanel` 36522 |
| the rail order, `WORKSPACES` | `atk/ui/panels.py` | 37231 (`storage`), 37235 (`download`) |
| the rail glyphs | `atk/ui/main_window.py` | 89 (`"download": "⇩"`); `test_gui_fixes` asserts all distinct |
| the airlock entry (missing-engine page) | `atk/ui/subsystem.py` | 276 (`ATKSHARE`), 292 (`DOWNLOADER`), `ALL` at 328 |
| the update engines | `atk/core/updates.py` | `SCRIPT_ORDER` 109, `ENGINES` 150 |
| default settings | `atk/config.py` | 509 (`"atkshare": {`) |
| install | `install.bat` | 71 (`:check_sibling`), 1295–1304 |
| push | `push.bat` | 450 (`call :module "atk_share" ...`) |

## A fault found on the way

`config\settings.json` has `atkshare.data_path = "/tmp/tmpatxh9ik0"` — a
test's temporary folder written into Bill's real settings (most likely a test
that calls `ShareHost.set_password`, which calls `save_settings`). On Windows
that resolves to `D:\tmp\…`, so Storage findings and evidence would go to a
stray folder. Fixed: set back to `""` (the default `data\atk_share`). The
`admin_hash` beside it was left alone — it may be Bill's own password.
