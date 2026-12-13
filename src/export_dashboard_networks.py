# -*- coding: utf-8 -*-
"""Экспорт сетевых слоёв для интерактивного дашборда.

Создаёт облегчённые GeoJSON:
  * walk_network.geojson       — пешеходная сеть OSM;
  * pt_network.geojson         — транспортная сеть 7/81;
  * pt_stops.geojson           — остановки 7/81;
  * intermodal_network.geojson — пешеходная + транспортная сеть.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\export_dashboard_networks.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import iduedu as ie
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
OUT = BASE / "output" / "dashboard" / "networks"

WALK_GRAPH = PROCESSED / "ivangorod_walk.urbangraph"
PT_GRAPH = PROCESSED / "ivangorod_pt_local_summer_2026-06-15.urbangraph"
INTERMODAL_GRAPH = PROCESSED / "ivangorod_intermodal_local_summer_2026-06-15.urbangraph"


def clean_lines(frame: gpd.GeoDataFrame, columns: list[str], tolerance_m: float = 3.0) -> gpd.GeoDataFrame:
    keep = [column for column in columns if column in frame.columns]
    out = frame[keep + ["geometry"]].copy()
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = out.to_crs(32635)
    out["geometry"] = out.geometry.simplify(tolerance_m, preserve_topology=True)
    return out.to_crs(4326)


def write_layer(frame: gpd.GeoDataFrame, filename: str) -> None:
    path = OUT / filename
    frame.to_file(path, driver="GeoJSON", engine="pyogrio")
    print(f"  {path.relative_to(BASE)}: {len(frame)} объектов")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not WALK_GRAPH.exists() or not PT_GRAPH.exists():
        raise SystemExit("Нет графов. Сначала запустите src/build_networks.py")

    print("Читаю графы...")
    walk_graph = ie.read_urban_graph(WALK_GRAPH)
    pt_graph = ie.read_urban_graph(PT_GRAPH)

    walk = clean_lines(
        walk_graph.edges_gdf,
        ["type", "highway", "name", "length_meter"],
        tolerance_m=2.0,
    )
    pt = clean_lines(
        pt_graph.edges_gdf[
            pt_graph.edges_gdf["type"].isin(["bus", "tram", "trolleybus"])
            & (pt_graph.edges_gdf["length_meter"].fillna(0) > 0)
        ],
        ["type", "route_id", "route", "pattern_id", "length_meter", "time_min"],
        tolerance_m=2.0,
    )
    if "route_id" in pt.columns:
        pt["route_id"] = pt["route_id"].astype(str)
    if "route" in pt.columns:
        pt["route"] = pt["route"].astype(str)

    walk["network"] = "walk"
    pt["network"] = "pt"

    stops = pt_graph.nodes_gdf[pt_graph.nodes_gdf["type"] == "platform"].copy()
    stops["name"] = stops["stop_name"].fillna(stops["name"]).fillna(stops["gtfs_stop_id"])
    stops = stops.drop_duplicates("name")
    stops = clean_lines(stops, ["name", "gtfs_stop_id", "stop_code", "route_key"], tolerance_m=1.0)
    stops = stops.rename(columns={"gtfs_stop_id": "stop_id"})

    columns = ["network", "type", "route_id", "route", "highway", "name", "length_meter", "time_min"]
    intermodal = pd.concat(
        [
            walk.assign(**{column: walk.get(column) for column in columns if column not in walk.columns}),
            pt.assign(**{column: pt.get(column) for column in columns if column not in pt.columns}),
        ],
        ignore_index=True,
    )
    intermodal = gpd.GeoDataFrame(intermodal, geometry="geometry", crs=walk.crs)
    intermodal = intermodal.reindex(columns=columns + ["geometry"])

    print("Пишу слои...")
    write_layer(walk, "walk_network.geojson")
    write_layer(pt, "pt_network.geojson")
    write_layer(stops, "pt_stops.geojson")
    write_layer(intermodal, "intermodal_network.geojson")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graphs": {
            "walk": str(WALK_GRAPH.relative_to(BASE)),
            "pt": str(PT_GRAPH.relative_to(BASE)),
            "intermodal": str(INTERMODAL_GRAPH.relative_to(BASE)),
        },
        "layers": {
            "walk_network": len(walk),
            "pt_network": len(pt),
            "pt_stops": len(stops),
            "intermodal_network": len(intermodal),
        },
        "notes": [
            "Все слои в EPSG:4326, геометрия упрощена.",
            "PT-сеть — маршруты 7/81, летний будний день 2026-06-15.",
            "Интермодальный слой — пешеходная сеть + PT 7/81.",
        ],
    }
    (OUT / "networks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
