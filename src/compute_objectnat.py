# -*- coding: utf-8 -*-
"""ObjectNat: зоны покрытия сервисов и изохроны по сценариям.

Для каждого сценария (baseline / mp) и режима (walk / intermodal 7+81):
  * зоны покрытия 15 минут для 6 ключевых групп сервисов;
  * изохроны 15 минут от всех кварталов;
  * изохроны 10/15/20/30 минут от 15 ключевых кварталов;
  * сводка по площадям и доле территории.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\compute_objectnat.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from iduedu import nearest_nodes, read_urban_graph
from objectnat import get_graph_coverage, get_graph_isochrones

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
SCENARIOS = PROCESSED / "scenarios"
ACCESS = BASE / "output" / "accessibility"
OUT = BASE / "output" / "objectnat"
WORK_CRS = 32635

BOUNDARIES = {
    "baseline": BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение" / "boundary.geojson",
    "mp": BASE / "data" / "raw" / "mp_2026-12-13" / "Основа" / "boundary.geojson",
}
SCENARIO_LABELS = {
    "baseline": "Базовый сценарий",
    "mp": "Предложение",
}

MODES = {
    "walk": {
        "label": "Пешком",
        "graph": PROCESSED / "ivangorod_walk.urbangraph",
        "departure_time": None,
        "arrival_time": None,
    },
    "intermodal_local_summer": {
        "label": "Пешком + 7/81, лето",
        "graph": PROCESSED / "ivangorod_intermodal_local_summer_2026-06-15.urbangraph",
        "departure_time": "08:00",
        "arrival_time": "09:00",
    },
}

GROUPS = ["education", "healthcare", "social_sphere", "retail", "recreation", "transport"]
GROUP_LABELS = {
    "education": "Образование",
    "healthcare": "Здравоохранение",
    "social_sphere": "Социальная сфера",
    "retail": "Торговля",
    "recreation": "Рекреация",
    "transport": "Транспорт",
}

KEY_CUTOFFS = [10, 15, 20, 30]
ISO_CUTOFF = 15


def read_layer(path: Path, crs: int = WORK_CRS) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(crs)


def clean_geometry(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    out = out[~out.geometry.isna()].copy()
    return out


def area_km2(geometry) -> float:
    if geometry is None or geometry.is_empty:
        return 0.0
    return float(geometry.area / 1_000_000)


def union_geometry(geometries):
    values = [geom for geom in geometries if geom is not None and not geom.is_empty]
    if not values:
        return None
    return shapely.union_all(values)


def select_key_blocks(scenario: str) -> pd.DataFrame:
    path = ACCESS / scenario / "accessibility_blocks_walk.csv"
    blocks = pd.read_csv(path, encoding="utf-8-sig")
    blocks = blocks[blocks["population"] > 0].copy()
    if blocks.empty:
        return blocks
    top = blocks.sort_values("population", ascending=False).head(10)
    weak = blocks.sort_values("school_share_15min", ascending=True).head(5)
    keys = pd.concat([top, weak]).drop_duplicates("block_id").sort_values("block_id")
    return keys[["block_id", "population", "school_share_15min"]].reset_index(drop=True)


def coverage_for_group(
    graph,
    services: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    group: str,
    scenario: str,
    mode: str,
    cfg: dict,
) -> tuple[gpd.GeoDataFrame | None, dict]:
    label = GROUP_LABELS[group]
    services = services[services["service_group_slug"] == group].copy().reset_index(drop=True)
    if services.empty:
        return None, {"group": group, "objects": 0, "area_km2": 0.0, "share_boundary": 0.0}

    kwargs = {
        "gdf_destinations": services,
        "weight_type": "time_min",
        "geometry_type": "ways",
        "weight_value_cutoff": ISO_CUTOFF,
        "zone": boundary,
        "road_buffer_size": 5.0,
        "off_network_distance": 150.0,
    }
    if cfg.get("arrival_time"):
        kwargs["arrival_time"] = cfg["arrival_time"]

    coverage = get_graph_coverage(graph, **kwargs)
    coverage = clean_geometry(coverage)
    if coverage.empty:
        return None, {"group": group, "objects": int(len(services)), "area_km2": 0.0, "share_boundary": 0.0}

    # ObjectNat сохраняет индекс исходных destination-объектов.
    coverage = coverage.copy()
    coverage["service_id"] = services.loc[coverage.index, "service_id"].values
    coverage["service_type"] = services.loc[coverage.index, "service_type"].values
    coverage["service_label"] = services.loc[coverage.index, "service_label"].values
    coverage["service_group_slug"] = group
    coverage["service_group_label"] = label
    coverage["cutoff_min"] = ISO_CUTOFF
    coverage = coverage.reset_index(drop=True)

    dissolved_geometry = union_geometry(coverage.geometry.tolist())
    boundary_area = float(boundary.area.sum() / 1_000_000)
    area = area_km2(dissolved_geometry)
    summary = {
        "group": group,
        "label": label,
        "objects": int(len(services)),
        "area_km2": round(area, 3),
        "share_boundary": round(area / boundary_area, 4) if boundary_area else None,
    }
    return coverage, summary


def isochrones_for_origins(
    graph,
    origins: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    cutoff: float,
    cfg: dict,
) -> gpd.GeoDataFrame:
    kwargs = {
        "gdf_origins": origins,
        "weight_type": "time_min",
        "geometry_type": "ways",
        "weight_value_cutoff": cutoff,
        "zone": boundary,
        "road_buffer_size": 5.0,
        "off_network_distance": 150.0,
    }
    if cfg.get("departure_time"):
        kwargs["departure_time"] = cfg["departure_time"]
    iso = get_graph_isochrones(graph, **kwargs)
    iso = clean_geometry(iso).reset_index(drop=True)
    if iso.empty:
        return iso
    if len(iso) != len(origins):
        # Резервный путь: сопоставляем по source_node.
        nodes = nearest_nodes(graph, origins).astype(int).values
        mapping = pd.DataFrame({"source_node": nodes, "block_id": origins["block_id"].values})
        mapping = mapping.drop_duplicates("source_node")
        iso = iso.merge(mapping, on="source_node", how="left")
    else:
        iso["block_id"] = origins["block_id"].values
    iso["cutoff_min"] = cutoff
    return iso


def save_iso(iso: gpd.GeoDataFrame, path: Path) -> None:
    if iso is None or iso.empty:
        return
    out = iso.copy()
    out["geometry"] = out.geometry.simplify(2.0, preserve_topology=True)
    out.to_crs(4326).to_file(path, driver="GeoJSON", engine="pyogrio")


def run_scenario_mode(scenario: str, mode: str) -> dict:
    cfg = MODES[mode]
    graph = read_urban_graph(cfg["graph"])
    boundary = read_layer(BOUNDARIES[scenario], graph.crs)
    services = read_layer(SCENARIOS / scenario / "services.geojson", graph.crs)
    centroids = read_layer(SCENARIOS / scenario / "blocks_centroids.geojson", graph.crs)
    centroids = centroids.reset_index(drop=True)

    out_dir = OUT / scenario / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    records = []
    coverage_summary = []
    for group in GROUPS:
        print(f"  coverage: {scenario} / {mode} / {group}")
        coverage, summary = coverage_for_group(graph, services, boundary, group, scenario, mode, cfg)
        coverage_summary.append(summary)
        if coverage is None or coverage.empty:
            continue
        coverage_out = coverage.copy()
        coverage_out["geometry"] = coverage_out.geometry.simplify(2.0, preserve_topology=True)
        coverage_out.to_crs(4326).to_file(
            out_dir / f"coverage_{group}.geojson", driver="GeoJSON", engine="pyogrio"
        )
        dissolved = union_geometry(coverage.geometry.tolist())
        if dissolved is not None and not dissolved.is_empty:
            gpd.GeoDataFrame(
                [{"service_group_slug": group, "service_group_label": GROUP_LABELS[group], "cutoff_min": ISO_CUTOFF, "geometry": dissolved}],
                geometry="geometry",
                crs=graph.crs,
            ).to_crs(4326).to_file(
                out_dir / f"coverage_{group}_dissolved.geojson", driver="GeoJSON", engine="pyogrio"
            )
        records.append(summary)

    print(f"  isochrones 15 min: all {len(centroids)} blocks")
    iso_all = isochrones_for_origins(graph, centroids, boundary, ISO_CUTOFF, cfg)
    save_iso(iso_all, out_dir / "isochrones_15min_all_blocks.geojson")

    key_blocks = select_key_blocks(scenario)
    key_ids = set(key_blocks["block_id"].astype(int).tolist()) if not key_blocks.empty else set()
    key_origins = centroids[centroids["block_id"].astype(int).isin(key_ids)].copy().reset_index(drop=True)
    key_frames = []
    for cutoff in KEY_CUTOFFS:
        print(f"  isochrones {cutoff} min: {len(key_origins)} key blocks")
        iso = isochrones_for_origins(graph, key_origins, boundary, cutoff, cfg)
        if not iso.empty:
            key_frames.append(iso)
    if key_frames:
        key_iso = gpd.GeoDataFrame(pd.concat(key_frames, ignore_index=True), geometry="geometry", crs=graph.crs)
        save_iso(key_iso, out_dir / "isochrones_key_blocks_10_15_20_30.geojson")

    elapsed = time.perf_counter() - started
    coverage_table = pd.DataFrame(coverage_summary)
    coverage_table.to_csv(out_dir / "coverage_summary.csv", index=False, encoding="utf-8-sig")

    payload = {
        "scenario": scenario,
        "mode": mode,
        "mode_label": cfg["label"],
        "graph": str(cfg["graph"]),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coverage_groups": GROUPS,
        "coverage_cutoff_min": ISO_CUTOFF,
        "isochrone_cutoffs_min": KEY_CUTOFFS,
        "all_blocks": int(len(centroids)),
        "key_blocks": int(len(key_origins)),
        "key_block_ids": sorted(key_ids),
        "coverage": coverage_table.to_dict("records"),
        "runtime_sec": round(elapsed, 2),
        "params": {
            "geometry_type": "ways",
            "road_buffer_size_m": 5.0,
            "off_network_distance_m": 150.0,
            "arrival_time": cfg.get("arrival_time"),
            "departure_time": cfg.get("departure_time"),
        },
    }
    (out_dir / "objectnat_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  готово за {elapsed:.1f} с")
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = []
    for scenario in ("baseline", "mp"):
        for mode in ("walk", "intermodal_local_summer"):
            print(f"=== ObjectNat: {scenario} / {mode} ===")
            payloads.append(run_scenario_mode(scenario, mode))

    lines = [
        "# ObjectNat: покрытие и изохроны",
        "",
        f"Сформировано: **{datetime.now(timezone.utc).isoformat(timespec='seconds')}**",
        "",
        "## Покрытие сервисов за 15 минут",
        "",
        "| Сценарий | Режим | Группа | Объектов | Площадь, км² | Доля территории |",
        "|---|---|---|---:|---:|---:|",
    ]
    for payload in payloads:
        for row in payload["coverage"]:
            if not row.get("objects"):
                continue
            lines.append(
                f"| {SCENARIO_LABELS.get(payload['scenario'], payload['scenario'])} | {payload['mode_label']} | {row.get('label', row['group'])} | "
                f"{row['objects']} | {row['area_km2']} | {row['share_boundary']:.1%} |"
                if row.get("share_boundary") is not None
                else f"| {SCENARIO_LABELS.get(payload['scenario'], payload['scenario'])} | {payload['mode_label']} | {row.get('label', row['group'])} | {row['objects']} | {row['area_km2']} | — |"
            )
    lines += [
        "",
        "## Параметры",
        "",
        "- Геометрия: `ways` (по уличной сети), буфер дороги 5 м, подход к сети до 150 м.",
        "- Покрытие: 15 минут, от объектов сервиса к кварталам.",
        "- Изохроны: 15 минут от всех кварталов; 10/15/20/30 минут — от 15 ключевых кварталов.",
        "- Интермодальный режим: отправление 08:00, покрытие — прибытие к 09:00.",
        "- Для интермодального режима расстояние PT приблизительное (схематичные `shapes.txt`).",
    ]
    (OUT / "objectnat_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Готово: {OUT / 'objectnat_summary.md'}")


if __name__ == "__main__":
    main()
