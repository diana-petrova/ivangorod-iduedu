# -*- coding: utf-8 -*-
"""Подготовка GTFS-фидов для сценариев Ивангорода.

Основной фид содержит маршруты 7, 51, 51A, 81. Для базовой городской сети
оставляем только 7 и 81; для отдельного сценария — 7, 81, 51, 51A.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INBOX = BASE / "inbox"
OUT = BASE / "data" / "interim" / "gtfs"

GTFS_FEED = INBOX / "Ivangorod_GTFS_2026.zip"
GTFS_842 = INBOX / "Ivangorod_GTFS_842_external.zip"


def read_zip(path: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            frames[name] = pd.read_csv(
                io.BytesIO(zf.read(name)),
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig",
            )
    return frames


def filter_feed(frames: dict[str, pd.DataFrame], route_ids: set[str]) -> dict[str, pd.DataFrame]:
    routes = frames["routes.txt"]
    routes = routes[routes["route_id"].isin(route_ids)].copy()
    if routes.empty:
        raise ValueError(f"В фиде нет маршрутов {sorted(route_ids)}")

    trips = frames["trips.txt"]
    trips = trips[trips["route_id"].isin(route_ids)].copy()
    trip_ids = set(trips["trip_id"])
    service_ids = set(trips["service_id"])

    stop_times = frames["stop_times.txt"]
    stop_times = stop_times[stop_times["trip_id"].isin(trip_ids)].copy()
    stop_ids = set(stop_times["stop_id"])

    stops = frames["stops.txt"]
    stops = stops[stops["stop_id"].isin(stop_ids)].copy()

    calendar = frames["calendar.txt"]
    calendar = calendar[calendar["service_id"].isin(service_ids)].copy()

    out = {
        "agency.txt": frames["agency.txt"].copy(),
        "stops.txt": stops,
        "routes.txt": routes,
        "trips.txt": trips,
        "stop_times.txt": stop_times,
        "calendar.txt": calendar,
    }
    if "calendar_dates.txt" in frames:
        cd = frames["calendar_dates.txt"]
        out["calendar_dates.txt"] = cd[cd["service_id"].isin(service_ids)].copy()

    if "shapes.txt" in frames:
        shapes = frames["shapes.txt"]
        shape_ids = set(trips.get("shape_id", pd.Series(dtype=str))) - {""}
        if shape_ids:
            out["shapes.txt"] = shapes[shapes["shape_id"].isin(shape_ids)].copy()

    if "feed_info.txt" in frames:
        out["feed_info.txt"] = frames["feed_info.txt"].copy()

    # Оставляем только агентства, которые реально используются маршрутами.
    used_agencies = set(routes.get("agency_id", pd.Series(dtype=str))) - {""}
    if used_agencies and "agency_id" in out["agency.txt"].columns:
        out["agency.txt"] = out["agency.txt"][
            out["agency.txt"]["agency_id"].isin(used_agencies)
        ].copy()
    return out


def write_feed(frames: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, frame in frames.items():
            buf = io.StringIO()
            frame.to_csv(buf, index=False, lineterminator="\n")
            zf.writestr(name, buf.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Фильтрация GTFS Ивангорода")
    parser.add_argument("--source", type=Path, default=GTFS_FEED)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    frames = read_zip(args.source)
    local = filter_feed(frames, {"7", "81"})
    local_plus = filter_feed(frames, {"7", "81", "51", "51A"})

    write_feed(local, args.out_dir / "gtfs_local_7_81.zip")
    write_feed(local_plus, args.out_dir / "gtfs_local_plus_51_51A.zip")
    if GTFS_842.exists():
        write_feed(read_zip(GTFS_842), args.out_dir / "gtfs_external_842.zip")

    for path in sorted(args.out_dir.glob("*.zip")):
        print(f"{path.name}: {path.stat().st_size / 1024:.1f} КБ")


if __name__ == "__main__":
    main()
