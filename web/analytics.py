import random
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


TIMEFRAME_SECONDS = {
    "1d": 86400,
    "1w": 7 * 86400,
    "1m": 30 * 86400,
    "1y": 365 * 86400,
    "2y": 2 * 365 * 86400,
    "3y": 3 * 365 * 86400,
    "4y": 4 * 365 * 86400,
    "5y": 5 * 365 * 86400,
}


class SightingsAnalyticsDB:
    """SQLite-backed multi-year sighting store for GPS movement timelines and companion analysis."""

    def __init__(self, project_root: Path):
        self.db_path = project_root / "outputs" / "sightings.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        with self.lock:
            cur = self.conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_name TEXT NOT NULL,
                    is_unknown INTEGER NOT NULL DEFAULT 0,
                    camera TEXT NOT NULL,
                    stream_source TEXT NOT NULL DEFAULT '',
                    slot_id INTEGER NOT NULL DEFAULT 0,
                    location_name TEXT NOT NULL DEFAULT '',
                    lat REAL,
                    lng REAL,
                    similarity REAL NOT NULL DEFAULT 0.0,
                    capture_url TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL,
                    ts_iso TEXT NOT NULL,
                    is_demo INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_sightings_person_ts ON sightings(person_name, ts);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_sightings_camera_ts ON sightings(camera, ts);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_sightings_ts ON sightings(ts);")
            self.conn.commit()

    def record_sighting(
        self,
        person_name: str,
        is_unknown: bool,
        camera: str,
        stream_source: str = "",
        slot_id: int = 0,
        location_name: str = "",
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        similarity: float = 0.0,
        capture_url: str = "",
        ts: Optional[float] = None,
        ts_iso: Optional[str] = None,
        is_demo: bool = False,
    ):
        now_ts = float(ts if ts is not None else time.time())
        iso = ts_iso or datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO sightings (
                    person_name, is_unknown, camera, stream_source, slot_id,
                    location_name, lat, lng, similarity, capture_url, ts, ts_iso, is_demo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_name or "Unknown",
                    1 if is_unknown else 0,
                    camera or "CAM",
                    stream_source or "",
                    int(slot_id),
                    location_name or camera or "Unknown Location",
                    float(lat) if lat is not None else None,
                    float(lng) if lng is not None else None,
                    round(float(similarity), 2),
                    capture_url or "",
                    now_ts,
                    iso,
                    1 if is_demo else 0,
                ),
            )
            self.conn.commit()

    def adopt_unknown_sighting(self, capture_url: str, person_name: str, similarity: float) -> bool:
        """Turn an existing unknown capture into a known sighting. The crop is not re-enrolled."""
        if not capture_url or not person_name:
            return False
        with self.lock:
            cur = self.conn.execute(
                """
                UPDATE sightings
                SET person_name = ?, is_unknown = 0, similarity = ?
                WHERE capture_url = ? AND is_unknown = 1
                """,
                (person_name, round(float(similarity), 2), capture_url),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def rename_person(self, old_name: str, new_name: str):
        if not old_name or not new_name or old_name == new_name:
            return
        with self.lock:
            self.conn.execute(
                "UPDATE sightings SET person_name = ? WHERE person_name = ?",
                (new_name, old_name),
            )
            self.conn.commit()

    def delete_person(self, name: str):
        if not name:
            return
        with self.lock:
            self.conn.execute("DELETE FROM sightings WHERE person_name = ?", (name,))
            self.conn.commit()

    def update_camera_location(
        self,
        camera_or_source: str,
        location_name: str,
        lat: Optional[float],
        lng: Optional[float],
    ):
        """Backfill updated GPS coordinates onto existing sightings for that stream/camera."""
        if not camera_or_source:
            return
        with self.lock:
            self.conn.execute(
                """
                UPDATE sightings
                SET location_name = ?, lat = ?, lng = ?
                WHERE stream_source = ? OR camera = ?
                """,
                (
                    location_name,
                    float(lat) if lat is not None else None,
                    float(lng) if lng is not None else None,
                    camera_or_source,
                    camera_or_source,
                ),
            )
            self.conn.commit()

    @staticmethod
    def _resolve_time_range(
        timeframe: str = "lifetime",
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
    ) -> Tuple[float, float]:
        now = time.time()
        e_ts = float(end_ts) if end_ts is not None else (now + 3600.0)
        if start_ts is not None:
            return float(start_ts), e_ts
        tf = (timeframe or "lifetime").strip().lower()
        if tf in TIMEFRAME_SECONDS:
            return now - TIMEFRAME_SECONDS[tf], e_ts
        return 0.0, e_ts

    def get_summary(self) -> dict:
        with self.lock:
            cur = self.conn.cursor()
            total = cur.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
            known = cur.execute("SELECT COUNT(*) FROM sightings WHERE is_unknown = 0").fetchone()[0]
            demo = cur.execute("SELECT COUNT(*) FROM sightings WHERE is_demo = 1").fetchone()[0]
            cams = [
                r[0]
                for r in cur.execute(
                    "SELECT DISTINCT camera FROM sightings ORDER BY camera ASC"
                ).fetchall()
            ]
            people = [
                r[0]
                for r in cur.execute(
                    "SELECT DISTINCT person_name FROM sightings WHERE is_unknown = 0 ORDER BY person_name ASC"
                ).fetchall()
            ]
            return {
                "total_sightings": total,
                "known_sightings": known,
                "demo_sightings": demo,
                "cameras": cams,
                "people": people,
            }

    def get_person_timeline(
        self,
        person_name: str,
        timeframe: str = "lifetime",
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        limit: int = 1000,
    ) -> dict:
        s_ts, e_ts = self._resolve_time_range(timeframe, start_ts, end_ts)
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, camera, stream_source, slot_id,
                       location_name, lat, lng, similarity, capture_url, ts, ts_iso, is_demo
                FROM sightings
                WHERE person_name = ? AND is_unknown = 0 AND ts >= ? AND ts <= ?
                ORDER BY ts ASC
                LIMIT ?
                """,
                (person_name, s_ts, e_ts, max(1, min(5000, int(limit)))),
            ).fetchall()

        events = [dict(r) for r in rows]
        transitions = []
        unique_locs = []
        seen_locs = set()
        for ev in events:
            loc_key = (ev["location_name"] or ev["camera"], ev["lat"], ev["lng"])
            if loc_key not in seen_locs:
                seen_locs.add(loc_key)
                unique_locs.append(
                    {
                        "location_name": ev["location_name"] or ev["camera"],
                        "camera": ev["camera"],
                        "lat": ev["lat"],
                        "lng": ev["lng"],
                    }
                )
            if not transitions or (
                transitions[-1]["location_name"] != (ev["location_name"] or ev["camera"])
                or (ev["ts"] - transitions[-1]["end_ts"]) > 300
            ):
                transitions.append(
                    {
                        "location_name": ev["location_name"] or ev["camera"],
                        "camera": ev["camera"],
                        "lat": ev["lat"],
                        "lng": ev["lng"],
                        "start_ts": ev["ts"],
                        "end_ts": ev["ts"],
                        "start_iso": ev["ts_iso"],
                        "end_iso": ev["ts_iso"],
                        "count": 1,
                        "capture_url": ev["capture_url"],
                        "similarity": ev["similarity"],
                    }
                )
            else:
                transitions[-1]["end_ts"] = ev["ts"]
                transitions[-1]["end_iso"] = ev["ts_iso"]
                transitions[-1]["count"] += 1

        return {
            "person_name": person_name,
            "timeframe": timeframe,
            "total_events": len(events),
            "unique_locations": unique_locs,
            "stops": transitions,
            "events": events,
        }

    def get_person_dossier(
        self,
        person_name: str,
        timeframe: str = "lifetime",
        granularity: str = "day",
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        person_thumbs: Optional[Dict[str, str]] = None,
    ) -> dict:
        """Return granular (hour/day/week/month/year) sighting buckets, visited GPS locations, and companions for one person."""
        gran = (granularity or "day").strip().lower()
        if gran not in {"hour", "day", "week", "month", "year"}:
            gran = "day"
        s_ts, e_ts = self._resolve_time_range(timeframe, start_ts, end_ts)
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, camera, stream_source, slot_id,
                       location_name, lat, lng, similarity, capture_url, ts, ts_iso, is_demo
                FROM sightings
                WHERE person_name = ? AND is_unknown = 0 AND ts >= ? AND ts <= ?
                ORDER BY ts ASC
                LIMIT 3000
                """,
                (person_name, s_ts, e_ts),
            ).fetchall()

        events = [dict(r) for r in rows]
        buckets_map: Dict[str, dict] = {}
        loc_map: Dict[str, dict] = {}
        streams_set = set()

        for ev in events:
            dt = datetime.fromtimestamp(float(ev["ts"]), tz=timezone.utc)
            if gran == "hour":
                bkey = dt.strftime("%Y-%m-%d %H:00")
                blbl = dt.strftime("%m/%d %H:00")
            elif gran == "day":
                bkey = dt.strftime("%Y-%m-%d")
                blbl = bkey
            elif gran == "week":
                iso_y, iso_w, _ = dt.isocalendar()
                bkey = f"{iso_y}-W{iso_w:02d}"
                blbl = bkey
            elif gran == "month":
                bkey = dt.strftime("%Y-%m")
                blbl = bkey
            else:
                bkey = dt.strftime("%Y")
                blbl = bkey

            loc_name = ev["location_name"] or ev["camera"] or "Unknown Location"
            cam = ev["camera"] or loc_name
            streams_set.add(cam)

            b = buckets_map.get(bkey)
            if b is None:
                b = {
                    "key": bkey,
                    "label": blbl,
                    "count": 0,
                    "locations": set(),
                    "streams": set(),
                }
                buckets_map[bkey] = b
            b["count"] += 1
            b["locations"].add(loc_name)
            b["streams"].add(cam)
            ev["bucket_key"] = bkey

            lkey = f"{loc_name}|{ev['lat']}|{ev['lng']}"
            loc_rec = loc_map.get(lkey)
            if loc_rec is None:
                loc_rec = {
                    "location_name": loc_name,
                    "camera": cam,
                    "lat": ev["lat"],
                    "lng": ev["lng"],
                    "visits": 0,
                    "last_seen_iso": ev["ts_iso"],
                }
                loc_map[lkey] = loc_rec
            loc_rec["visits"] += 1
            loc_rec["last_seen_iso"] = ev["ts_iso"]

        buckets = [
            {
                "key": b["key"],
                "label": b["label"],
                "count": b["count"],
                "locations": sorted(b["locations"]),
                "streams": sorted(b["streams"]),
            }
            for _, b in sorted(buckets_map.items(), key=lambda x: x[0])
        ]
        locations = sorted(loc_map.values(), key=lambda x: x["visits"], reverse=True)

        comp = self.get_companion_analysis(
            timeframe=timeframe,
            window_sec=30.0,
            top_x=5,
            focus_person=person_name,
            start_ts=start_ts,
            end_ts=end_ts,
            person_thumbs=person_thumbs,
        )
        friends = []
        for pr in comp.get("pairs") or []:
            other = pr["person_b"] if pr["person_a"] == person_name else pr["person_a"]
            other_thumb = pr["thumb_b"] if pr["person_a"] == person_name else pr["thumb_a"]
            friends.append(
                {
                    "name": other,
                    "thumb_url": other_thumb,
                    "encounters": pr["encounters"],
                    "locations": pr["locations"],
                    "last_seen_iso": pr["last_seen_iso"],
                }
            )

        return {
            "person_name": person_name,
            "timeframe": timeframe,
            "granularity": gran,
            "total_sightings": len(events),
            "unique_locations": len(locations),
            "unique_streams": len(streams_set),
            "first_seen_iso": events[0]["ts_iso"] if events else "",
            "last_seen_iso": events[-1]["ts_iso"] if events else "",
            "buckets": buckets,
            "locations": locations,
            "friends": friends[:8],
            "events": list(reversed(events)),
        }

    def get_companion_analysis(
        self,
        timeframe: str = "lifetime",
        window_sec: float = 30.0,
        top_x: int = 10,
        focus_person: str = "",
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        person_thumbs: Optional[Dict[str, str]] = None,
    ) -> dict:
        s_ts, e_ts = self._resolve_time_range(timeframe, start_ts, end_ts)
        win = max(1.0, min(3600.0, float(window_sec)))
        burst_gap = max(win, 15.0)
        thumbs = person_thumbs or {}

        with self.lock:
            rows = self.conn.execute(
                """
                SELECT person_name, camera, location_name, ts, ts_iso
                FROM sightings
                WHERE is_unknown = 0 AND ts >= ? AND ts <= ?
                ORDER BY camera ASC, ts ASC
                """,
                (s_ts, e_ts),
            ).fetchall()

        person_counts: Counter = Counter()
        person_locs: Dict[str, set] = defaultdict(set)
        person_last: Dict[str, Tuple[float, str]] = {}
        by_camera: Dict[str, List[Tuple[str, float, str, str]]] = defaultdict(list)

        for r in rows:
            pname = r["person_name"]
            cam = r["camera"]
            loc = r["location_name"] or cam
            ts = float(r["ts"])
            iso = r["ts_iso"]
            person_counts[pname] += 1
            person_locs[pname].add(loc)
            if pname not in person_last or ts > person_last[pname][0]:
                person_last[pname] = (ts, iso)
            by_camera[cam].append((pname, ts, iso, loc))

        # Sliding-window co-appearance detection per camera with encounter deduplication
        pair_stats: Dict[Tuple[str, str], dict] = {}
        pair_last_cam_ts: Dict[Tuple[str, str, str], float] = {}

        for cam, seq in by_camera.items():
            n = len(seq)
            for i in range(n):
                p1, t1, iso1, loc1 = seq[i]
                j = i + 1
                while j < n and (seq[j][1] - t1) <= win:
                    p2, t2, iso2, _ = seq[j]
                    if p1 != p2:
                        a, b = (p1, p2) if p1 < p2 else (p2, p1)
                        burst_key = (a, b, cam)
                        prev_t = pair_last_cam_ts.get(burst_key, -1e18)
                        if (t2 - prev_t) >= burst_gap:
                            pair_last_cam_ts[burst_key] = t2
                            st = pair_stats.get((a, b))
                            if st is None:
                                st = {
                                    "person_a": a,
                                    "person_b": b,
                                    "encounters": 0,
                                    "cameras": set(),
                                    "locations": set(),
                                    "last_seen_ts": 0.0,
                                    "last_seen_iso": "",
                                }
                                pair_stats[(a, b)] = st
                            st["encounters"] += 1
                            st["cameras"].add(cam)
                            st["locations"].add(loc1)
                            if t2 >= st["last_seen_ts"]:
                                st["last_seen_ts"] = t2
                                st["last_seen_iso"] = iso2
                    j += 1

        focus = (focus_person or "").strip()
        pairs_list = []
        friends_map: Dict[str, List[dict]] = defaultdict(list)

        for st in pair_stats.values():
            a, b = st["person_a"], st["person_b"]
            item = {
                "person_a": a,
                "person_b": b,
                "thumb_a": thumbs.get(a, ""),
                "thumb_b": thumbs.get(b, ""),
                "encounters": st["encounters"],
                "cameras": sorted(st["cameras"]),
                "locations": sorted(st["locations"]),
                "last_seen_ts": st["last_seen_ts"],
                "last_seen_iso": st["last_seen_iso"],
            }
            friends_map[a].append(
                {
                    "name": b,
                    "thumb_url": thumbs.get(b, ""),
                    "encounters": st["encounters"],
                    "last_seen_iso": st["last_seen_iso"],
                }
            )
            friends_map[b].append(
                {
                    "name": a,
                    "thumb_url": thumbs.get(a, ""),
                    "encounters": st["encounters"],
                    "last_seen_iso": st["last_seen_iso"],
                }
            )
            if not focus or focus in (a, b):
                pairs_list.append(item)

        pairs_list.sort(key=lambda x: (x["encounters"], x["last_seen_ts"]), reverse=True)
        for p in friends_map:
            friends_map[p].sort(key=lambda x: x["encounters"], reverse=True)

        # Top-X most seen persons alongside their potential friends
        top_seen = []
        for pname, cnt in person_counts.most_common(max(1, min(100, int(top_x)))):
            top_seen.append(
                {
                    "name": pname,
                    "thumb_url": thumbs.get(pname, ""),
                    "sightings": cnt,
                    "unique_locations": len(person_locs[pname]),
                    "last_seen_iso": person_last[pname][1] if pname in person_last else "",
                    "friends": friends_map.get(pname, [])[:5],
                }
            )

        # Network graph nodes & edges
        involved = set()
        for item in pairs_list:
            involved.add(item["person_a"])
            involved.add(item["person_b"])
        if focus and focus in person_counts:
            involved.add(focus)
        if not involved:
            for pname, _ in person_counts.most_common(25):
                involved.add(pname)

        graph_nodes = [
            {
                "id": pname,
                "name": pname,
                "thumb_url": thumbs.get(pname, ""),
                "sightings": person_counts.get(pname, 0),
                "friend_count": len(friends_map.get(pname, [])),
            }
            for pname in sorted(involved)
        ]
        graph_edges = [
            {
                "source": it["person_a"],
                "target": it["person_b"],
                "weight": it["encounters"],
                "cameras": it["cameras"],
                "last_seen_iso": it["last_seen_iso"],
            }
            for it in pairs_list
        ]

        return {
            "timeframe": timeframe,
            "window_sec": win,
            "total_sightings": len(rows),
            "total_pairs": len(pairs_list),
            "top_seen": top_seen,
            "pairs": pairs_list[:200],
            "graph": {"nodes": graph_nodes, "edges": graph_edges},
        }

    def search_co_appearances(
        self,
        persons: List[str],
        timeframe: str = "lifetime",
        window_sec: float = 30.0,
        camera: str = "",
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        limit: int = 200,
    ) -> dict:
        clean_persons = []
        for p in persons or []:
            s = str(p or "").strip()
            if s and s not in clean_persons:
                clean_persons.append(s)
        clean_persons = clean_persons[:4]
        if not clean_persons:
            return {"persons": [], "total_matches": 0, "events": []}

        s_ts, e_ts = self._resolve_time_range(timeframe, start_ts, end_ts)
        win = max(1.0, min(3600.0, float(window_sec)))
        cam_filter = (camera or "").strip()

        placeholders = ",".join("?" for _ in clean_persons)
        params: list = list(clean_persons) + [s_ts, e_ts]
        sql = f"""
            SELECT person_name, camera, location_name, lat, lng, similarity, capture_url, ts, ts_iso
            FROM sightings
            WHERE is_unknown = 0 AND person_name IN ({placeholders}) AND ts >= ? AND ts <= ?
        """
        if cam_filter:
            sql += " AND (camera = ? OR location_name = ?)"
            params.extend([cam_filter, cam_filter])
        sql += " ORDER BY camera ASC, ts ASC"

        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()

        target_set = set(clean_persons)
        if len(clean_persons) == 1:
            events = [
                {
                    "camera": r["camera"],
                    "location_name": r["location_name"] or r["camera"],
                    "lat": r["lat"],
                    "lng": r["lng"],
                    "start_ts": float(r["ts"]),
                    "end_ts": float(r["ts"]),
                    "start_iso": r["ts_iso"],
                    "end_iso": r["ts_iso"],
                    "participants": [
                        {
                            "name": r["person_name"],
                            "capture_url": r["capture_url"],
                            "similarity": r["similarity"],
                            "ts_iso": r["ts_iso"],
                        }
                    ],
                }
                for r in reversed(rows[-limit:])
            ]
            return {"persons": clean_persons, "total_matches": len(events), "events": events}

        # Multi-person (2..4) co-appearance window search on the same CCTV/stream
        by_cam: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            by_cam[r["camera"]].append(dict(r))

        matches = []
        burst_gap = max(win, 20.0)
        for cam, seq in by_cam.items():
            last_emit_ts = -1e18
            n = len(seq)
            for i in range(n):
                t0 = float(seq[i]["ts"])
                if (t0 - last_emit_ts) < burst_gap:
                    continue
                found: Dict[str, dict] = {seq[i]["person_name"]: seq[i]}
                max_t = t0
                j = i + 1
                while j < n and (float(seq[j]["ts"]) - t0) <= win:
                    pn = seq[j]["person_name"]
                    if pn not in found:
                        found[pn] = seq[j]
                        max_t = max(max_t, float(seq[j]["ts"]))
                        if len(found) == len(target_set):
                            break
                    j += 1
                if len(found) == len(target_set):
                    last_emit_ts = max_t
                    first_r = seq[i]
                    matches.append(
                        {
                            "camera": cam,
                            "location_name": first_r["location_name"] or cam,
                            "lat": first_r["lat"],
                            "lng": first_r["lng"],
                            "start_ts": t0,
                            "end_ts": max_t,
                            "start_iso": first_r["ts_iso"],
                            "end_iso": datetime.fromtimestamp(max_t, tz=timezone.utc).isoformat(),
                            "participants": [
                                {
                                    "name": p,
                                    "capture_url": found[p]["capture_url"],
                                    "similarity": found[p]["similarity"],
                                    "ts_iso": found[p]["ts_iso"],
                                }
                                for p in clean_persons
                            ],
                        }
                    )

        matches.sort(key=lambda x: x["start_ts"], reverse=True)
        return {
            "persons": clean_persons,
            "total_matches": len(matches),
            "events": matches[: max(1, min(500, int(limit)))],
        }

    def seed_demo_history(
        self,
        person_names: List[str],
        cctvs: List[dict],
        person_thumbs: Optional[Dict[str, str]] = None,
    ) -> dict:
        """Generate realistic multi-year (1D..5Y) movement & companion demo sightings."""
        people = [p for p in (person_names or []) if p and p != "Unknown"]
        if len(people) < 2:
            raise ValueError("Need at least 2 enrolled people to seed demo history")
        locs = [c for c in (cctvs or []) if c.get("lat") is not None and c.get("lng") is not None]
        if not locs:
            locs = [
                {"camera": "CCTV-1 Main Lobby", "source": "demo1", "slot_id": 0, "location_name": "Main Lobby", "lat": -6.2088, "lng": 106.8456},
                {"camera": "CCTV-2 North Gate", "source": "demo2", "slot_id": 1, "location_name": "North Gate", "lat": -6.2005, "lng": 106.8227},
                {"camera": "CCTV-3 Cafe Plaza", "source": "demo3", "slot_id": 2, "location_name": "Cafe Plaza", "lat": -6.1944, "lng": 106.8229},
                {"camera": "CCTV-4 South Station", "source": "demo4", "slot_id": 3, "location_name": "South Station", "lat": -6.2241, "lng": 106.8098},
            ]
        thumbs = person_thumbs or {}
        rng = random.Random(42)
        now = time.time()

        # Pick up to 14 people and form recurring friend circles
        cast = people[:14]
        cliques = []
        for i in range(0, len(cast), 3):
            grp = cast[i : i + 3]
            if len(grp) >= 2:
                cliques.append(grp)
        if not cliques:
            cliques = [cast[:2]]

        # Time buckets covering 1d, 1w, 1m, 1y, 2y, 3y, 4y, 5y
        bucket_offsets = [
            (0.05, 0.9),      # today
            (1.2, 6.5),       # 1 week
            (8.0, 28.0),      # 1 month
            (35.0, 340.0),    # 1 year
            (380.0, 710.0),   # 2 years
            (740.0, 1080.0),  # 3 years
            (1100.0, 1440.0), # 4 years
            (1470.0, 1800.0), # 5 years
        ]

        rows_to_insert = []
        for d_min, d_max in bucket_offsets:
            for _ in range(18):
                base_ts = now - rng.uniform(d_min, d_max) * 86400.0
                grp = rng.choice(cliques)
                # Walk through 2..4 CCTV locations sequentially
                route_len = min(len(locs), rng.randint(2, min(4, len(locs))))
                route = rng.sample(locs, route_len)
                step_ts = base_ts
                for loc in route:
                    # 2 or all members of the clique appear together within 12s
                    k = rng.randint(2, len(grp))
                    present = rng.sample(grp, k)
                    for idx_p, pname in enumerate(present):
                        t = step_ts + idx_p * rng.uniform(1.0, 6.0)
                        iso = datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
                        rows_to_insert.append(
                            (
                                pname,
                                0,
                                loc.get("camera") or loc.get("location_name") or "CCTV",
                                loc.get("source") or "",
                                int(loc.get("slot_id", 0)),
                                loc.get("location_name") or loc.get("camera") or "CCTV",
                                float(loc["lat"]),
                                float(loc["lng"]),
                                round(rng.uniform(76.0, 96.5), 2),
                                thumbs.get(pname, ""),
                                t,
                                iso,
                                1,
                            )
                        )
                    step_ts += rng.uniform(180.0, 1800.0)

        with self.lock:
            self.conn.executemany(
                """
                INSERT INTO sightings (
                    person_name, is_unknown, camera, stream_source, slot_id,
                    location_name, lat, lng, similarity, capture_url, ts, ts_iso, is_demo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            self.conn.commit()
        return {"inserted": len(rows_to_insert), "people_used": len(cast), "locations_used": len(locs)}

    def clear_demo_history(self) -> dict:
        with self.lock:
            cur = self.conn.execute("DELETE FROM sightings WHERE is_demo = 1")
            self.conn.commit()
            return {"deleted_demo": cur.rowcount}
