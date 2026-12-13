# -*- coding: utf-8 -*-
"""Построение базовых графов Ивангорода для сценарного анализа.

Графы:
  * walk       — пешеходная сеть OSM (кэш из build_graph.py);
  * drive      — автомобильная сеть OSM;
  * pt_local   — GTFS, маршруты 7 + 81;
  * pt_local+  — GTFS, маршруты 7 + 81 + 51 + 51A (отдельный слой);
  * intermodal — walk + pt_local.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\build_networks.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import iduedu as ie

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение"
GTFS = BASE / "data" / "interim" / "gtfs"
PROCESSED = BASE / "data" / "processed"
OUT = BASE / "output" / "networks"
BOUNDARY_PATH = RAW / "boundary.geojson"
WALK_GRAPH = PROCESSED / "ivangorod_walk.urbangraph"

PT_CASES = [
    {
        "key": "local_summer",
        "label": "7 + 81, летний будний",
        "feed": GTFS / "gtfs_local_7_81.zip",
        "service_date": "2026-06-15",
    },
    {
        "key": "local_winter",
        "label": "7, зимний будний",
        "feed": GTFS / "gtfs_local_7_81.zip",
        "service_date": "2026-12-14",
    },
    {
        "key": "local_plus_summer",
        "label": "7 + 81 + 51 + 51A, летний будний",
        "feed": GTFS / "gtfs_local_plus_51_51A.zip",
        "service_date": "2026-06-15",
    },
]


def read_boundary() -> gpd.GeoDataFrame:
    boundary = gpd.read_file(BOUNDARY_PATH, engine="pyogrio")
    if boundary.crs is None:
        boundary = boundary.set_crs(4326)
    return boundary.to_crs(4326)


def graph_summary(graph, key: str, label: str, source: str, extra: dict | None = None) -> dict:
    stats = {str(k): (None if isinstance(v, float) and v != v else float(v) if isinstance(v, float) else v) for k, v in graph.graph_stats().items()}
    return {
        "key": key,
        "label": label,
        "source": source,
        "crs": str(graph.crs),
        "nodes": int(len(graph.nodes_gdf)),
        "edges": int(len(graph.edges_gdf)),
        "directed": bool(graph.is_directed),
        "multigraph": bool(graph.is_multigraph),
        "stats": stats,
        "extra": extra or {},
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_drive(boundary: gpd.GeoDataFrame):
    path = PROCESSED / "ivangorod_drive.urbangraph"
    if path.exists():
        print(f"Читаю кэш: {path}")
        return ie.read_urban_graph(path)
    print("Строю автомобильный граф OSM...")
    graph = ie.get_drive_graph(
        territory=boundary,
        clip_by_territory=False,
        simplify=True,
        keep_largest_subgraph=True,
        add_road_category=True,
    )
    graph = graph.clip(boundary)
    graph = ie.keep_largest_connected_component(graph, mode="auto")
    graph.write(path)
    print(f"Сохранено: {path} ({len(graph.nodes_gdf)} узлов, {len(graph.edges_gdf)} рёбер)")
    return graph


def build_pt_and_intermodal(walk, boundary):
    summaries = []
    for case in PT_CASES:
        key = case["key"]
        date = case["service_date"]
        pt_path = PROCESSED / f"ivangorod_pt_{key}_{date}.urbangraph"
        inter_path = PROCESSED / f"ivangorod_intermodal_{key}_{date}.urbangraph"

        if pt_path.exists():
            print(f"Читаю кэш: {pt_path}")
            pt = ie.read_urban_graph(pt_path)
        else:
            print(f"Строю PT: {case['label']}, {date}")
            pt = ie.get_gtfs_public_transport_graph(
                feed=case["feed"],
                service_date=date,
                timetable=True,
            )
            pt.write(pt_path)
            print(f"Сохранено: {pt_path} ({len(pt.nodes_gdf)} узлов, {len(pt.edges_gdf)} рёбер)")

        if inter_path.exists():
            print(f"Читаю кэш: {inter_path}")
            inter = ie.read_urban_graph(inter_path)
        else:
            print(f"Склеиваю walk + PT: {key}")
            inter = ie.join_pt_walk_graph(pt, walk, max_dist=100, keep_largest_subgraph=True)
            inter.write(inter_path)
            print(f"Сохранено: {inter_path} ({len(inter.nodes_gdf)} узлов, {len(inter.edges_gdf)} рёбер)")

        summaries.append(
            graph_summary(
                pt,
                f"pt_{key}",
                case["label"],
                "gtfs",
                {
                    "service_date": date,
                    "feed": case["feed"].name,
                    "routes": sorted(pt.routes["gtfs_route_id"].dropna().unique().tolist()),
                    "route_patterns": int(len(pt.routes)),
                    "timetable_rows": int(len(pt.timetable)),
                },
            )
        )
        summaries.append(
            graph_summary(
                inter,
                f"intermodal_{key}",
                f"walk + {case['label']}",
                "walk+gtfs",
                {
                    "service_date": date,
                    "max_dist_m": 100,
                    "unattached_platform_count": int(inter.graph_stats().get("unattached_platform_count", 0)),
                },
            )
        )
    return summaries


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    boundary = read_boundary()

    if not WALK_GRAPH.exists():
        raise SystemExit(f"Нет пешеходного графа: {WALK_GRAPH}. Сначала запустите src/build_graph.py")
    walk = ie.read_urban_graph(WALK_GRAPH)
    drive = build_drive(boundary)

    summaries = [
        graph_summary(walk, "walk", "Пешеходная сеть OSM", "osm"),
        graph_summary(drive, "drive", "Автомобильная сеть OSM", "osm"),
    ]
    summaries.extend(build_pt_and_intermodal(walk, boundary))

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "boundary": str(BOUNDARY_PATH),
        "graphs": summaries,
    }
    (OUT / "networks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Сетевые графы Ивангорода",
        "",
        f"Сформировано: **{payload['generated_at_utc']}**",
        "",
        "| Граф | Узлы | Рёбра | Компоненты | Длина, км |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summaries:
        stats = item["stats"]
        length = stats.get("street_length_total")
        length_km = f"{length / 1000:.1f}" if isinstance(length, (int, float)) else "—"
        lines.append(
            f"| {item['label']} (`{item['key']}`) | {item['nodes']} | {item['edges']} | "
            f"{stats.get('component_count', '—')} | {length_km} |"
        )
    lines += [
        "",
        "## Ограничения",
        "",
        "- Пешеходный и автомобильный графы построены по OSM, а не по `roads.geojson`; это даёт более полную сеть, но не совпадает с исходным слоем один-в-один.",
        "- GTFS-геометрия схематическая: время в PT-графе корректно по расписанию, расстояние — приблизительное.",
        "- Базовый PT-сценарий — 7 + 81; 51/51A вынесены в отдельный слой; 842 и поезд не входят в городскую сеть.",
        "- Интермодальный граф: `max_dist=100` м; одна платформа осталась не привязанной к пешеходной сети.",
    ]
    (OUT / "networks.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Готово: {OUT / 'networks.md'}")


if __name__ == "__main__":
    main()
