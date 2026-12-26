#!/usr/bin/env python3
"""Download YouTube playlist videos locally and pre-process 2-stage PPE detection into outputs/det_cache/.

Usage:
  python3 scripts/preprocess_ppe_playlist.py
  python3 scripts/preprocess_ppe_playlist.py --playlist https://www.youtube.com/playlist?list=PLXqzOB4EgSUs --include-samples
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from web.engine import PersonDetectionEngine  # noqa: E402
from web.ppe import PPEClassifierEngine, PPEConfig, preprocess_video_ppe  # noqa: E402
from web.stream import (  # noqa: E402
    DetectionResultCache,
    YouTubeVideoCache,
    extract_youtube_video_id,
    resolve_youtube_source,
)

DEFAULT_PLAYLIST = "https://www.youtube.com/playlist?list=PLXqzOB4EgSUs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download YouTube playlist & offline pre-process 2-stage PPE")
    parser.add_argument("--playlist", default=DEFAULT_PLAYLIST)
    parser.add_argument("--model", default=os.getenv("DEFAULT_MODEL", "yolo26n"))
    parser.add_argument("--conf", type=float, default=float(os.getenv("DEFAULT_CONF", "0.35")))
    parser.add_argument("--tracker", default=os.getenv("TRACKER_TYPE", "bytetrack"), choices=["bytetrack", "botsort"])
    parser.add_argument("--force", action="store_true", help="Re-process even if PPE cache already exists")
    parser.add_argument("--include-samples", action="store_true", help="Also pre-process samples/videos/*.mp4")
    args = parser.parse_args()

    engine = PersonDetectionEngine(PROJECT_ROOT)
    ppe_engine = PPEClassifierEngine(PROJECT_ROOT)
    det_cache = DetectionResultCache(PROJECT_ROOT)
    yt_cache = YouTubeVideoCache(PROJECT_ROOT)
    ppe_cfg = PPEConfig.from_env()

    be = engine.backend_for_model(args.model, True)
    fp = det_cache.make_model_fingerprint(
        model_name=args.model,
        pose_enabled=True,
        tracker_enabled=True,
        tracker_type=args.tracker,
        conf_threshold=args.conf,
        runtime_backend=be,
    )

    jobs = []
    if args.playlist.strip():
        entries, pl_title = resolve_youtube_source(args.playlist.strip(), max_items=50)
        print(f"[playlist] {pl_title}: {len(entries)} unique video(s)", flush=True)
        for e in entries:
            url = e["url"]
            vid = extract_youtube_video_id(url)
            if not vid:
                continue
            print(f"[download] {vid} ({e.get('title', vid)}) ...", flush=True)
            local_mp4 = yt_cache.download_sync(url)
            if not local_mp4:
                print(f"[skip]     {vid} unavailable/private, skipping.", flush=True)
                continue
            jobs.append((Path(local_mp4), f"yt_{vid}", e.get("title", vid)))

    if args.include_samples:
        for mp4 in sorted((PROJECT_ROOT / "samples" / "videos").glob("*.mp4")):
            vkey = det_cache.make_video_key(str(mp4))
            if vkey:
                jobs.append((mp4, vkey, mp4.name))

    summaries = []
    for path, vkey, title in jobs:
        if not args.force:
            cached = det_cache.load(vkey, fp)
            if cached and cached.get("meta", {}).get("ppe_preprocessed"):
                print(f"[skip]     {title} ({vkey}) already pre-processed ({cached.get('frame_count')}f)", flush=True)
                summaries.append({
                    "video_key": vkey,
                    "title": title,
                    "skipped": True,
                    "frames": cached.get("frame_count"),
                })
                continue

        print(f"[process]  {title} ({path.name} -> {vkey}, model={args.model} {be} + PPE {ppe_engine.active_backend}) ...", flush=True)

        def _cb(done, total, pct):
            if total and (done == total or done % 100 == 0):
                print(f"           {title}: {done}/{total} ({pct}%)", flush=True)

        summary = preprocess_video_ppe(
            video_path=path,
            video_key=vkey,
            engine=engine,
            ppe_engine=ppe_engine,
            det_cache=det_cache,
            model_name=args.model,
            tracker_enabled=True,
            tracker_type=args.tracker,
            conf_threshold=args.conf,
            config=ppe_cfg,
            progress_cb=_cb,
        )
        summary["title"] = title
        print(f"[done]     {json.dumps(summary)}", flush=True)
        summaries.append(summary)

    print(f"[SUMMARY]  {json.dumps(summaries, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
