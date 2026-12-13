# -*- coding: utf-8 -*-
"""Доступность сервисов по сценариям и режимам передвижения.

Для каждого сценария (baseline / mp) и режима (walk / intermodal) считает:
  * время от жилых зданий до ближайшего объекта по группам и ключевым типам;
  * число объектов в 15-минутной зоне;
  * долю населения в зонах 5/10/15/20/30 минут;
  * профиль кварталов;
  * матрицы block-to-block для walk / drive / intermodal.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\compute_accessibility.py --all
    .\\.venv\\Scripts\\python.exe .\\src\\compute_accessibility.py --scenario baseline --mode walk
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from iduedu import nearest_nodes, od_matrix, read_urban_graph

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
SCENARIOS = PROCESSED / "scenarios"
OUT = BASE / "output" / "accessibility"
WORK_CRS = 32635
WALK_SPEED_M_MIN = 5000 / 60
DRIVE_SPEED_M_MIN = 30000 / 60
THRESHOLDS = [5, 10, 15, 20, 30]
HEADLINE = 15

MODE_CASES = {
    "walk": {
        "label": "Пешком",
        "graph": PROCESSED / "ivangorod_walk.urbangraph",
        "speed_m_min": WALK_SPEED_M_MIN,
        "departure_time": None,
        "access": True,
    },
    "intermodal_local_summer": {
        "label": "Пешком + автобусы 7/81",
        "graph": PROCESSED / "ivangorod_intermodal_local_summer_2026-06-15.urbangraph",
        "speed_m_min": WALK_SPEED_M_MIN,
        "departure_time": "08:00",
        "access": True,
    },
    "intermodal_local_plus_summer": {
        "label": "Пешком + 7/81 + 51/51A",
        "graph": PROCESSED / "ivangorod_intermodal_local_plus_summer_2026-06-15.urbangraph",
        "speed_m_min": WALK_SPEED_M_MIN,
        "departure_time": "08:00",
        "access": True,
    },
    "intermodal_local_winter": {
        "label": "Пешком + автобус 7, зимний будний",
        "graph": PROCESSED / "ivangorod_intermodal_local_winter_2026-12-14.urbangraph",
        "speed_m_min": WALK_SPEED_M_MIN,
        "departure_time": "08:00",
        "access": True,
    },
    "drive": {
        "label": "Автомобиль",
        "graph": PROCESSED / "ivangorod_drive.urbangraph",
        "speed_m_min": DRIVE_SPEED_M_MIN,
        "departure_time": None,
        "access": False,
    },
}

# Все группы, как в dashboard одногруппницы.
ACCESS_GROUPS = [
    "education",
    "healthcare",
    "social_sphere",
    "culture",
    "recreation",
    "retail",
    "food",
    "tourism",
    "household_services",
    "transport",
    "infrastructure",
    "industry",
    "nature",
    "special",
    "other",
]
# Для ObjectNat-покрытия и изохрон — только ключевые группы, чтобы не плодить слои.
COVERAGE_GROUPS = ["education", "healthcare", "social_sphere", "retail", "recreation", "transport"]
KEY_SERVICE_TYPES = ["school", "kindergarten", "polyclinic", "hospital", "pharmacy", "supermarket", "park", "bus_stop"]


def read_layer(path: Path, crs: int = WORK_CRS) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(crs)


def js_number(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def snap(gdf: gpd.GeoDataFrame, graph, speed_m_min: float, prefix: str) -> gpd.GeoDataFrame:
    out = gdf.copy().reset_index(drop=True)
    out["node"] = nearest_nodes(graph, out).astype(int).values
    node_geoms = gpd.GeoSeries(
        graph.nodes_gdf.loc[out["node"]].geometry.values,
        index=out.index,
        crs=graph.nodes_gdf.crs,
    )
    out[f"{prefix}_off_min"] = out.geometry.distance(node_geoms) / speed_m_min
    return out


def matrix_with_penalty(
    graph,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    speed_m_min: float,
    departure_time: str | None,
    weight: str = "time_min",
) -> pd.DataFrame:
    """Матрица origin-объект × destination-объект с подходом к сети."""
    origin_nodes = origins["node"].tolist()
    dest_nodes = destinations["node"].tolist()
    origin_unique = sorted(set(origin_nodes))
    dest_unique = sorted(set(dest_nodes))

    kwargs = {}
    if departure_time and weight == "time_min":
        kwargs["departure_time"] = departure_time

    matrix = od_matrix(
        graph,
        origins_nodes=origin_unique,
        destination_nodes=dest_unique,
        weight=weight,
        mode="all_to_all",
        dtype="float64",
        **kwargs,
    )
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        return pd.DataFrame(np.nan, index=range(len(origins)), columns=range(len(destinations)))

    # IduEdu может вернуть sparse-DataFrame; для расчётов нужен плотный.
    if any(isinstance(dtype, pd.SparseDtype) for dtype in matrix.dtypes):
        matrix = matrix.sparse.to_dense()

    # Строки — уникальные узлы; разворачиваем обратно на объекты.
    matrix = matrix.reindex(origin_unique)
    matrix = matrix.loc[origin_nodes].reset_index(drop=True)
    matrix.index = origins.index

    # Столбцы — уникальные узлы; разворачиваем на объекты.
    matrix = matrix.reindex(columns=dest_unique)
    matrix = matrix.loc[:, dest_nodes]
    matrix.columns = destinations.index

    if weight == "time_min":
        matrix = matrix.add(origins["origin_off_min"].values, axis=0)
        matrix = matrix.add(destinations["dest_off_min"].values, axis=1)
    else:
        # Для длины учитываем только подход в метрах; для простоты не добавляем.
        pass
    return matrix


def coverage(values: pd.Series, population: pd.Series, threshold: float) -> dict:
    mask = values.notna()
    total_pop = float(population.sum())
    covered = float(population[mask & (values <= threshold)].sum())
    return {
        "population": covered,
        "share": covered / total_pop if total_pop else None,
        "buildings": int((mask & (values <= threshold)).sum()),
    }


def weighted_mean(values: pd.Series, weights: pd.Series) -> float | None:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return None
    return float(np.average(values[mask], weights=weights[mask]))


def summarize(values: pd.Series, population: pd.Series) -> dict:
    record = {
        "buildings": int(len(values)),
        "unreachable_buildings": int(values.isna().sum()),
        "unreachable_population": float(population[values.isna()].sum()),
        "median_min": float(values.median()) if values.notna().any() else None,
        "p90_min": float(values.quantile(0.9)) if values.notna().any() else None,
        "mean_min_population_weighted": weighted_mean(values, population),
    }
    for threshold in THRESHOLDS:
        c = coverage(values, population, threshold)
        record[f"pop_{threshold}_min"] = c["population"]
        record[f"share_{threshold}_min"] = c["share"]
        record[f"buildings_{threshold}_min"] = c["buildings"]
    return record


def load_origins(scenario: str) -> gpd.GeoDataFrame:
    path = SCENARIOS / scenario / "residential_buildings.geojson"
    origins = read_layer(path)
    origins = origins[origins["population"] > 0].reset_index(drop=True)
    if origins.empty:
        raise SystemExit(f"Нет жилых зданий в {path}")
    return origins


def load_services(scenario: str) -> gpd.GeoDataFrame:
    path = SCENARIOS / scenario / "services.geojson"
    services = read_layer(path).reset_index(drop=True)
    if services.empty:
        raise SystemExit(f"Нет сервисов в {path}")
    return services


def compute_access(
    scenario: str,
    mode: str,
    graph,
    origins: gpd.GeoDataFrame,
    services: gpd.GeoDataFrame,
    speed_m_min: float,
    departure_time: str | None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, list[dict]]:
    origins = snap(origins, graph, speed_m_min, "origin")
    services = snap(services, graph, speed_m_min, "dest")

    print(f"  матрица: {len(origins)} зданий × {len(services)} сервисов")
    matrix = matrix_with_penalty(
        graph,
        origins,
        services,
        speed_m_min=speed_m_min,
        departure_time=departure_time,
        weight="time_min",
    )
    finite = matrix.replace([np.inf, -np.inf], np.nan)
    population = origins["population"].astype(float)

    building_columns = [
        "building_id",
        "address",
        "population",
        "number_of_floors",
        "block_id",
        "node",
        "origin_off_min",
        "geometry",
    ]
    building_columns = [col for col in building_columns if col in origins.columns]
    buildings_out = origins[building_columns].copy()
    if "number_of_floors" in buildings_out.columns:
        buildings_out = buildings_out.rename(columns={"number_of_floors": "floors"})
    summary = []

    def add_access(prefix: str, label: str, rows: pd.DataFrame) -> None:
        cols = rows.index.tolist()
        if not cols:
            buildings_out[f"{prefix}_min"] = np.nan
            buildings_out[f"{prefix}_count_15min"] = 0
            summary.append({"key": prefix, "label": label, "objects": 0})
            return
        subset = finite.loc[:, cols]
        values = subset.min(axis=1)
        count = (subset <= HEADLINE).sum(axis=1).astype(int)
        buildings_out[f"{prefix}_min"] = values.values
        buildings_out[f"{prefix}_count_15min"] = count.values
        rec = {"key": prefix, "label": label, "objects": int(len(rows))}
        rec.update(summarize(values, population))
        summary.append(rec)

    for group in ACCESS_GROUPS:
        add_access(f"{group}", group, services[services["service_group_slug"] == group])

    for service_type in KEY_SERVICE_TYPES:
        add_access(service_type, service_type, services[services["service_type"] == service_type])

    # Число сервисов по сферам в 15 минутах — для dashboard-совместимости.
    for sphere in ("social", "consumer"):
        rows = services[services["service_sphere"] == sphere]
        cols = rows.index.tolist()
        if cols:
            buildings_out[f"{sphere}_service_count_15min"] = (
                finite.loc[:, cols] <= HEADLINE
            ).sum(axis=1).astype(int)
        else:
            buildings_out[f"{sphere}_service_count_15min"] = 0
    buildings_out["all_service_count_15min"] = (
        buildings_out["social_service_count_15min"] + buildings_out["consumer_service_count_15min"]
    )

    # Профиль кварталов.
    rows = []
    for block_id, group in buildings_out.groupby("block_id", dropna=True):
        pop = group["population"].astype(float)
        rec = {
            "block_id": int(block_id),
            "population": float(pop.sum()),
            "buildings": int(len(group)),
        }
        for prefix in ACCESS_GROUPS + KEY_SERVICE_TYPES:
            col = f"{prefix}_min"
            if col not in group.columns:
                continue
            rec[f"{prefix}_mean_min"] = weighted_mean(group[col], pop)
            rec[f"{prefix}_share_15min"] = coverage(group[col], pop, HEADLINE)["share"]
            rec[f"{prefix}_count_15min"] = float(group[f"{prefix}_count_15min"].mean())
        rec["social_service_count_15min"] = float(group["social_service_count_15min"].mean())
        rec["consumer_service_count_15min"] = float(group["consumer_service_count_15min"].mean())
        rec["all_service_count_15min"] = float(group["all_service_count_15min"].mean())
        rows.append(rec)
    blocks_out = pd.DataFrame(rows)

    return buildings_out, blocks_out, summary


def block_matrices(scenario: str, mode: str, graph, block_centroids: gpd.GeoDataFrame, speed_m_min: float, departure_time: str | None):
    origins = block_centroids.copy().reset_index(drop=True)
    origins["node"] = nearest_nodes(graph, origins).astype(int).values
    node_geoms = gpd.GeoSeries(
        graph.nodes_gdf.loc[origins["node"]].geometry.values, index=origins.index, crs=graph.nodes_gdf.crs
    )
    origins["origin_off_min"] = origins.geometry.distance(node_geoms) / speed_m_min
    origins["dest_off_min"] = origins["origin_off_min"]

    matrices = {}
    for weight, suffix in (("time_min", "time"), ("length_meter", "distance")):
        print(f"  block-to-block: {weight}")
        matrices[suffix] = matrix_with_penalty(
            graph,
            origins,
            origins,
            speed_m_min=speed_m_min,
            departure_time=departure_time,
            weight=weight,
        )
        matrices[suffix].index = origins["block_id"].astype(int).values
        matrices[suffix].columns = origins["block_id"].astype(int).values

    scenario_dir = OUT / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    for suffix, matrix in matrices.items():
        matrix.to_csv(
            scenario_dir / f"block_matrix_{mode}_{suffix}.csv",
            encoding="utf-8-sig",
        )
    return {suffix: matrix.shape for suffix, matrix in matrices.items()}


def run(scenario: str, mode: str) -> None:
    cfg = MODE_CASES[mode]
    graph_path = cfg["graph"]
    if not graph_path.exists():
        raise SystemExit(f"Нет графа: {graph_path}")
    print(f"\n=== {scenario} / {mode} ({cfg['label']}) ===")
    graph = read_urban_graph(graph_path)
    print(f"граф: {len(graph.nodes_gdf)} узлов, {len(graph.edges_gdf)} рёбер, CRS {graph.crs}")

    scenario_dir = OUT / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    block_centroids = read_layer(SCENARIOS / scenario / "blocks_centroids.geojson")
    block_centroids = block_centroids.reset_index(drop=True)

    buildings = None
    blocks = None
    service_summary = []
    if cfg["access"]:
        origins = load_origins(scenario)
        services = load_services(scenario)
        buildings, blocks, service_summary = compute_access(
            scenario,
            mode,
            graph,
            origins,
            services,
            speed_m_min=cfg["speed_m_min"],
            departure_time=cfg["departure_time"],
        )
        buildings.drop(columns="geometry").to_csv(
            scenario_dir / f"accessibility_buildings_{mode}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        buildings.to_crs(4326).to_file(
            scenario_dir / f"accessibility_buildings_{mode}.geojson",
            driver="GeoJSON",
            engine="pyogrio",
        )

    matrices_shape = block_matrices(
        scenario,
        mode,
        graph,
        block_centroids,
        speed_m_min=cfg["speed_m_min"],
        departure_time=cfg["departure_time"],
    )

    if blocks is not None:
        blocks_out = block_centroids.merge(blocks, on="block_id", how="left")
        blocks_out.to_crs(4326).to_file(
            scenario_dir / f"accessibility_blocks_{mode}.geojson",
            driver="GeoJSON",
            engine="pyogrio",
        )
        blocks.drop(columns="geometry", errors="ignore").to_csv(
            scenario_dir / f"accessibility_blocks_{mode}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    payload = {
        "scenario": scenario,
        "mode": mode,
        "label": cfg["label"],
        "graph": str(graph_path),
        "departure_time": cfg["departure_time"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graph_nodes": int(len(graph.nodes_gdf)),
        "graph_edges": int(len(graph.edges_gdf)),
        "origins": int(len(buildings)) if buildings is not None else 0,
        "services": int(len(load_services(scenario))) if cfg["access"] else 0,
        "thresholds_min": THRESHOLDS,
        "headline_min": HEADLINE,
        "summary": [{k: js_number(v) for k, v in row.items()} for row in service_summary],
        "block_matrices": matrices_shape,
    }
    (scenario_dir / f"accessibility_summary_{mode}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово: {scenario_dir / f'accessibility_summary_{mode}.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Доступность сервисов Ивангорода")
    parser.add_argument("--scenario", choices=("baseline", "mp"), default=None)
    parser.add_argument("--mode", choices=sorted(MODE_CASES), default=None)
    parser.add_argument("--all", action="store_true", help="Все сценарии и режимы")
    args = parser.parse_args()

    if args.all:
        scenarios = ["baseline", "mp"]
        modes = [
            "walk",
            "intermodal_local_summer",
            "intermodal_local_winter",
            "intermodal_local_plus_summer",
            "drive",
        ]
    else:
        scenarios = [args.scenario] if args.scenario else []
        modes = [args.mode] if args.mode else []
        if not scenarios or not modes:
            parser.error("Укажите --all или --scenario и --mode")

    for scenario in scenarios:
        for mode in modes:
            run(scenario, mode)


if __name__ == "__main__":
    main()
