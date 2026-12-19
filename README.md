# atk_media_player — `atkmedia`, the engine behind ATK's Media workspace

Review recorded video **by source** — atkwatch camera recordings, atk_share
(Storage) downloads, and any folder the operator adds — see at a glance where
anything **moved** or made a **sound**, jump from event to event, and keep
**timestamped notes** that are written to a markdown file and a subtitle file
beside the video.

Build plan: `ATK\docs\build_plans\atk_media_player.md`. M0 measurements:
`docs/M0_findings.md`.

## Rules the package keeps

* **The original video is never modified** — opened read-only, never renamed,
  never re-muxed. Notes and analysis are separate files.
* **Every decode runs in an ffmpeg child process** (ATK's own `bin\ffmpeg`),
  in a locked-down Windows Job Object (`harden.py`, copied from atkwatch).
* **Nothing on C:** or in a user-profile folder (`paths.py`).
* Standard library + numpy. **No Qt, no `atk` import** — ATK's
  `atk/core/atkmedia_host.py` passes in every path.

## Layout

| module | what |
|---|---|
| `paths.py`, `logging_setup.py`, `harden.py` | D:-only data root, rotating log + one log per job, child lock-down |
| `ffbin.py`, `decodeargs.py` | ffmpeg / ffprobe children, probe, the analysis command lines |
| `sources.py`, `library.py`, `identity.py`, `sidecar.py` | sources (cameras / storage / folder), lazy listing, size+mtime and SHA-256 identity, where notes live |
| `player/engine.py` | the in-ATK player: one ffmpeg child for pictures, one for PCM |
| `activity.py`, `events.py`, `zones.py` | the movement cache (32×32 cells in noise units, MOTION vs LIGHT), events at draw time, ignore/watch zones, presets |
| `sound.py`, `transcript.py` | sound levels + spectrogram, sound events; transcripts already beside a video |
| `notes.py` | the notes journal (truth) and its `.notes.md` / `.notes.srt` |
| `reels.py`, `track.py` | one camera, one night, one timeline; gaps |
| `jobs.py`, `jobrun.py` | the analysis queue — each job its own low-priority process |
| `thumbs.py`, `export.py`, `review.py` | thumbnails + snapshots, clip export (one file, or joined across a reel's chunks) with custody, reports, reviewed state |
| `vision.py` | M9: a vision model looks at each event peak → suggested notes kept or dropped; the WHO lanes (people / vehicles / animals) |
| `player/dewarp.py` | fisheye dewarp, view only, run in the player's reader thread (copied from atkwatch) |
| `facelane.py` | the Lab: faces at event peaks (detector injected by the host), sightings beside each video, grouping over a scope (clustering injected by the host) — **grouping only, never names** |
| `audiolab.py` | the Lab: what Media keeps of the Forensics audio runs per video (faint sounds, HARK voices, Voice Print **leads**) and the audio stream-copy command line |
| `service.py` | everything behind one Qt-free object for the host |
| `testing/make_clips.py`, `testing/bench.py` | synthetic known-answer clips; the M0 bench |

## Tests

    python -m unittest discover -s tests -t .

Quick tests only, against synthetic clips with known answers
(`ATK_Testing_Battery\1_suites\atk_media_player.bat` runs them on Windows and
writes a timestamped run folder).
