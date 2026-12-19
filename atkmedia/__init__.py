"""atkmedia -- the engine behind ATK's Media workspace.

Review recorded video by source (atkwatch recordings, atk_share downloads,
any folder the operator adds), see where the movement and the sound are,
jump from event to event, and keep timestamped notes that are written to a
markdown file and a subtitle file beside the video.

Rules this package keeps (build plan atk_media_player.md, 2026-12-18):
  * the original video is NEVER modified (opened read-only, never renamed);
  * every decode runs in an ffmpeg CHILD process, never in the caller;
  * nothing is written to C:\\ or a user-profile folder;
  * standard library + numpy only; no Qt, no `atk` import -- the host
    (ATK's atk/core/atkmedia_host.py) passes in every path it needs.
"""
__version__ = "0.1.0"
