# -*- coding: utf-8 -*-
"""Расчёт пешеходной доступности сервисов Ивангорода.

Что считает:
  * время от каждого жилого здания до ближайшего объекта каждого типа;
  * долю населения в зонах 5/10/15/20/30 минут;
  * комплексный индекс: сколько из 5 ключевых сервисов доступны за 15 минут;
  * профиль по кварталам (население, среднее/максимальное время, охват);
  * карту доступности.

Методика:
  * граф — пешеходный OSM (по умолчанию) или офлайн-граф дорог;
  * скорость 5 км/ч;
  * здание привязывается к ближайшему узлу графа;

    .. code-block:: text

        T = T(граф) + d(здание, узел) / v + d(сервис, узел) / v

    где d — расстояние по прямой в метрах, v — скорость пешехода;
  * это screen-level оценка: без входов в здания и стороны улицы.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\accessibility.py
    .\\.venv\\Scripts\\python.exe .\\src\\accessibility.py --graph roads

Результаты:
    output/04_accessibility.md
    output/04_accessibility.json
    output/04_accessibility_summary.csv
    output/04_accessibility_buildings.csv
    output/04_accessibility_blocks.geojson
    output/04_accessibility_map.png
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from iduedu import nearest_nodes, od_matrix, read_urban_graph

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение"
PROCESSED = BASE / "data" / "processed"
OUT = BASE / "output"
UTM = 32635
WALK_SPEED_KMH = 5.0
WALK_SPEED_M_MIN = WALK_SPEED_KMH * 1000 / 60

WALK_GRAPH = PROCESSED / "ivangorod_walk.urbangraph"
ROADS_GRAPH = PROCESSED / "ivangorod_roads.urbangraph"

SERVICES = [
    {
        "key": "school",
        "file": "сервисы/school.geojson",
        "label": "Школы",
        "capacity": True,
        "key_service": True,
    },
    {
        "key": "kindergarten",
        "file": "сервисы/kindergarten.geojson",
        "label": "Детские сады",
        "capacity": True,
        "key_service": True,
    },
    {
        "key": "polyclinic",
        "file": "сервисы/polyclinic.geojson",
        "label": "Поликлиники",
        "capacity": True,
        "key_service": True,
    },
    {
        "key": "hospital",
        "file": "сервисы/hospital.geojson",
        "label": "Больницы",
        "capacity": True,
        "key_service": False,
    },
    {
        "key": "pharmacy",
        "file": "сервисы/pharmacy.geojson",
        "label": "Аптеки",
        "capacity": False,
        "key_service": False,
    },
    {
        "key": "park",
        "file": "сервисы/park.geojson",
        "label": "Парки",
        "capacity": False,
        "key_service": True,
    },
    {
        "key": "bus_stop",
        "file": "сервисы/bus_stop.geojson",
        "label": "Остановки транспорта",
        "capacity": False,
        "key_service": True,
    },
    {
        "key": "supermarket",
        "file": "сервисы/supermarket.geojson",
        "label": "Супермаркеты",
        "capacity": False,
        "key_service": False,
    },
]
THRESHOLDS = [5, 10, 15, 20, 30]
HEADLINE = 15
KEY_SERVICES = [s["key"] for s in SERVICES if s["key_service"]]


def read_layer(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Нет файла: {path}")
    gdf = gpd.read_file(path, engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(UTM)


def points_from_layer(gdf: gpd.GeoDataFrame, key: str, label: str) -> gpd.GeoDataFrame:
    """Приводит Point/MultiPoint/Polygon/LineString к одной точке на объект."""
    gdf = gdf.copy()
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if "service_id" not in gdf.columns:
        gdf["service_id"] = [f"{key}_{i + 1}" for i in range(len(gdf))]
    if "service_name" not in gdf.columns:
        gdf["service_name"] = label
    else:
        gdf["service_name"] = gdf["service_name"].fillna(label).astype(str)
    if "capacity" in gdf.columns:
        gdf["capacity"] = pd.to_numeric(gdf["capacity"], errors="coerce")
    else:
        gdf["capacity"] = np.nan

    # Multi* разбиваем на части; для площадных парков это отдельные контуры.
    gdf = gdf.explode(index_parts=False, ignore_index=True)
    gdf["geometry"] = gdf.geometry.representative_point()
    return gdf[["service_id", "service_name", "capacity", "geometry"]]


def snap_with_penalty(
    graph,
    gdf: gpd.GeoDataFrame,
    speed_m_min: float,
) -> gpd.GeoDataFrame:
    """Добавляет node и off_network_min — время от объекта до ближайшего узла."""
    out = gdf.copy().reset_index(drop=True)
    out["node"] = nearest_nodes(graph, out).astype(int).values
    node_geoms = gpd.GeoSeries(
        graph.nodes_gdf.loc[out["node"]].geometry.values,
        index=out.index,
        crs=UTM,
    )
    out["off_network_min"] = out.geometry.distance(node_geoms) / speed_m_min
    return out


def load_origins() -> gpd.GeoDataFrame:
    buildings = read_layer(RAW / "building.geojson")
    buildings = buildings.reset_index(drop=True)
    buildings["building_id"] = [f"BLD_{i + 1:04d}" for i in range(len(buildings))]
    buildings["population"] = pd.to_numeric(buildings.get("population"), errors="coerce").fillna(0)
    buildings["floors"] = pd.to_numeric(buildings.get("number_of_floors"), errors="coerce")
    buildings["is_living"] = pd.to_numeric(buildings.get("Is_living"), errors="coerce").fillna(0)
    buildings["geometry"] = buildings.geometry.representative_point()

    residential = buildings[buildings["population"] > 0].copy().reset_index(drop=True)
    if residential.empty:
        raise SystemExit("В building.geojson нет зданий с population > 0")
    return residential


def load_blocks() -> gpd.GeoDataFrame:
    blocks = read_layer(RAW / "blocks.geojson")
    blocks = blocks.reset_index(drop=True)
    blocks["block_id"] = [f"BLK_{i + 1:04d}" for i in range(len(blocks))]
    if "FID" in blocks.columns:
        blocks["source_fid"] = blocks["FID"]
    return blocks


def attach_blocks(origins: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    left = origins[["building_id", "geometry"]].copy()
    joined = gpd.sjoin(left, blocks[["block_id", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    mapping = joined.set_index("building_id")["block_id"]

    out = origins.copy()
    out["block_id"] = out["building_id"].map(mapping)
    missing = out["block_id"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(
            out.loc[missing, ["building_id", "geometry"]],
            blocks[["block_id", "geometry"]],
            how="left",
            max_distance=500,
        )
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        out.loc[missing, "block_id"] = out.loc[missing, "building_id"].map(
            nearest.set_index("building_id")["block_id"]
        )
    return out


def service_capacity(layer: gpd.GeoDataFrame) -> float | None:
    if "capacity" not in layer.columns:
        return None
    values = pd.to_numeric(layer["capacity"], errors="coerce")
    if values.notna().sum() == 0:
        return None
    return float(values.fillna(0).sum())


def compute_nearest(
    graph,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    key: str,
    label: str,
) -> tuple[pd.Series, pd.Series, dict]:
    """Возвращает время до ближайшего объекта, имя объекта и служебную статистику."""
    if destinations.empty:
        empty = pd.Series(np.nan, index=origins.index, dtype=float)
        return empty, pd.Series("—", index=origins.index), {"dest_nodes": 0, "objects": 0}

    dest = snap_with_penalty(graph, destinations, WALK_SPEED_M_MIN)

    # Одна точка на узел: для ближайшего времени дубли не нужны.
    dest_nodes = (
        dest.groupby("node", as_index=False)
        .agg(
            service_name=("service_name", lambda s: " | ".join(sorted({str(x) for x in s if pd.notna(x)}))[:240]),
            objects=("service_name", "size"),
            off_network_min=("off_network_min", "min"),
        )
        .sort_values("node")
    )

    matrix = od_matrix(
        graph,
        origins_nodes=origins["node"].tolist(),
        destination_nodes=dest_nodes["node"].tolist(),
        weight="time_min",
        mode="all_to_all",
        dtype="float32",
    )
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        empty = pd.Series(np.nan, index=origins.index, dtype=float)
        return empty, pd.Series("—", index=origins.index), {
            "dest_nodes": int(len(dest_nodes)),
            "objects": int(len(destinations)),
        }

    # matrix: уникальные узлы-источники × уникальные узлы-назначения.
    matrix = matrix.reindex(origins["node"].tolist())
    matrix.index = origins.index
    matrix = matrix.add(dest_nodes.set_index("node")["off_network_min"], axis=1)
    matrix = matrix.add(origins["off_network_min"].values, axis=0)

    finite = matrix.replace([np.inf, -np.inf], np.nan)
    nearest_time = finite.min(axis=1)
    nearest_node = finite.idxmin(axis=1)
    names = dest_nodes.set_index("node")["service_name"]
    nearest_name = nearest_node.map(names).fillna("—")

    return (
        nearest_time.astype(float),
        nearest_name.astype(str),
        {
            "dest_nodes": int(len(dest_nodes)),
            "objects": int(len(destinations)),
            "unreachable_buildings": int(nearest_time.isna().sum()),
        },
    )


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


def summarize_service(
    key: str,
    label: str,
    values: pd.Series,
    population: pd.Series,
    objects: int,
    capacity: float | None,
    dest_info: dict,
) -> dict:
    record = {
        "key": key,
        "label": label,
        "objects": objects,
        "destination_nodes": dest_info.get("dest_nodes", 0),
        "capacity": capacity,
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


def format_minutes(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.1f}"


def format_share(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value * 100:.1f}%"


def format_number(value, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if digits:
        return f"{value:,.{digits}f}".replace(",", " ")
    return f"{value:,.0f}".replace(",", " ")


def build_blocks_summary(
    blocks: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    summary_by_key: dict[str, dict],
) -> gpd.GeoDataFrame:
    rows = []
    for block_id, group in buildings.groupby("block_id", dropna=True):
        pop = group["population"]
        rec = {
            "block_id": block_id,
            "population": float(pop.sum()),
            "buildings": int(len(group)),
        }
        for key in [s["key"] for s in SERVICES]:
            col = f"{key}_min"
            if col not in group.columns:
                continue
            rec[f"{key}_mean_min"] = weighted_mean(group[col], pop)
            rec[f"{key}_max_min"] = float(group[col].max()) if group[col].notna().any() else None
            rec[f"{key}_share_{HEADLINE}_min"] = coverage(group[col], pop, HEADLINE)["share"]
        if "key_services_15min" in group.columns:
            rec["key_services_mean"] = weighted_mean(group["key_services_15min"], pop)
            rec["share_all_key_services_15min"] = coverage(
                group["key_services_15min"], pop, len(KEY_SERVICES)
            )["share"]
        rows.append(rec)

    stats = pd.DataFrame(rows)
    out = blocks.merge(stats, on="block_id", how="left")
    out["population"] = out["population"].fillna(0)
    out["buildings"] = out["buildings"].fillna(0).astype(int)
    return out


def make_map(
    buildings: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    services_geo: dict[str, gpd.GeoDataFrame],
    summary_by_key: dict[str, dict],
) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.ravel()
    keys = ["school", "kindergarten", "polyclinic", "bus_stop"]
    labels = {s["key"]: s["label"] for s in SERVICES}

    for ax, key in zip(axes, keys):
        blocks.plot(ax=ax, color="#f2f2f2", edgecolor="#cccccc", linewidth=0.3)
        values = buildings[f"{key}_min"].clip(lower=0, upper=30)
        buildings.plot(
            ax=ax,
            column=values,
            cmap="RdYlGn_r",
            markersize=11,
            vmin=0,
            vmax=30,
            legend=False,
            zorder=3,
        )
        if key in services_geo and not services_geo[key].empty:
            services_geo[key].plot(ax=ax, color="#b2182b", markersize=22, marker="^", zorder=5)
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.9, zorder=6)
        share = summary_by_key[key].get(f"share_{HEADLINE}_min")
        ax.set_title(f"{labels[key]}: {HEADLINE} мин — {format_share(share)} населения", fontsize=12)
        ax.set_axis_off()
        ax.set_aspect("equal")

    sm = plt.cm.ScalarMappable(norm=Normalize(vmin=0, vmax=30), cmap="RdYlGn_r")
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02)
    cbar.set_label("Время пешком до ближайшего объекта, минут")
    fig.suptitle("Пешеходная доступность сервисов Ивангорода", fontsize=16, y=0.98)
    path = OUT / "04_accessibility_map.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def render_markdown(
    graph,
    graph_source: str,
    buildings: gpd.GeoDataFrame,
    blocks_out: gpd.GeoDataFrame,
    summary: list[dict],
    composite: dict,
    capacity_rows: list[dict],
    worst_blocks: pd.DataFrame,
    map_path: Path,
) -> str:
    total_pop = float(buildings["population"].sum())
    total_buildings = len(buildings)
    lines: list[str] = []
    lines.append("# Пешеходная доступность сервисов Ивангорода")
    lines.append("")
    lines.append(f"- Дата расчёта: **{datetime.now().strftime('%d.%m.%Y')}**")
    lines.append(f"- Граф: **{graph_source}**, узлов **{len(graph.nodes_gdf)}**, рёбер **{len(graph.edges_gdf)}**")
    lines.append(f"- Скорость: **{WALK_SPEED_KMH} км/ч**; порог headline: **{HEADLINE} минут**")
    lines.append(f"- Жилых зданий: **{format_number(total_buildings)}**; население: **{format_number(total_pop)} чел.**")
    lines.append("")
    lines.append("## 1. Методика")
    lines.append("")
    lines.append(
        "Время считается как кратчайший путь по пешеходному графу плюс время подхода от здания до ближайшего узла "
        "и от узла до сервиса. Привязка — к ближайшему узлу, расстояние подхода — по прямой. Это экранная оценка: "
        "она не учитывает входы в здания, сторону улицы, светофоры, рельеф и фактическую скорость человека."
    )
    lines.append("")
    lines.append("## 2. Сводная таблица")
    lines.append("")
    lines.append(
        "| Сервис | Объектов | Мощность | 10 мин | 15 мин | 20 мин | Медиана, мин | P90, мин | Недоступно, чел. |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        capacity = format_number(row["capacity"]) if row["capacity"] is not None else "—"
        lines.append(
            f"| **{row['label']}** | {format_number(row['objects'])} | {capacity} | "
            f"{format_share(row['share_10_min'])} | {format_share(row['share_15_min'])} | "
            f"{format_share(row['share_20_min'])} | {format_minutes(row['median_min'])} | "
            f"{format_minutes(row['p90_min'])} | {format_number(row['unreachable_population'])} |"
        )
    lines.append("")
    lines.append(
        "Проценты — доля населения, проживающего в жилых зданиях, для которых ближайший объект доступен за указанное время. "
        "Знаменатель — сумма населения по жилым зданиям (9 635 чел.), а не население границы (9 553 чел.)."
    )
    lines.append("")
    lines.append("## 3. Комплексная 15-минутная доступность")
    lines.append("")
    lines.append(
        "Ключевые сервисы: школа, детский сад, поликлиника, парк, остановка транспорта. "
        "Для каждого здания считается, сколько из пяти сервисов доступны за 15 минут."
    )
    lines.append("")
    lines.append("| Число сервисов из 5 | Население, чел. | Доля |")
    lines.append("|---:|---:|---:|")
    for count in range(len(KEY_SERVICES) + 1):
        item = composite["distribution"].get(str(count), {"population": 0, "share": 0})
        lines.append(
            f"| {count} | {format_number(item['population'])} | {format_share(item['share'])} |"
        )
    lines.append("")
    lines.append(
        f"- Население с доступом ко всем 5 сервисам: **{format_share(composite['share_all_5'])}**."
    )
    lines.append(
        f"- Население с доступом хотя бы к 3 из 5: **{format_share(composite['share_at_least_3'])}**."
    )
    lines.append("")
    lines.append("## 4. Обеспеченность местами")
    lines.append("")
    lines.append("| Сервис | Объектов | Мест | Мест на 1000 жителей | Комментарий |")
    lines.append("|---|---:|---:|---:|---|")
    for row in capacity_rows:
        per_1000 = row["per_1000"]
        lines.append(
            f"| **{row['label']}** | {format_number(row['objects'])} | {format_number(row['capacity'])} | "
            f"{format_number(per_1000, 1)} | {row['comment']} |"
        )
    lines.append("")
    lines.append(
        "Это **не норматив**: без численности детей 0–6 и 7–17 лет и числа смен нельзя сделать вывод о дефиците. "
        "Показатель приведён как справочный."
    )
    lines.append("")
    lines.append("## 5. Кварталы с худшей доступностью")
    lines.append("")
    if worst_blocks.empty:
        lines.append("Нет кварталов с населением для расчёта.")
    else:
        lines.append(
            "| Квартал | Население | Школа, 15 мин | Детсад, 15 мин | Поликлиника, 15 мин | Среднее число сервисов |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, row in worst_blocks.iterrows():
            lines.append(
                f"| `{row['block_id']}` | {format_number(row.get('population'))} | "
                f"{format_share(row.get('school_share_15_min'))} | "
                f"{format_share(row.get('kindergarten_share_15_min'))} | "
                f"{format_share(row.get('polyclinic_share_15_min'))} | "
                f"{format_number(row.get('key_services_mean'), 2)} |"
            )
    lines.append("")
    lines.append("## 6. Карта")
    lines.append("")
    lines.append(f"![Карта доступности]({map_path.name})")
    lines.append("")
    lines.append("## 7. Ограничения")
    lines.append("")
    lines.append("- Привязка к ближайшему узлу, а не к входу в здание; для 1 068 зданий вход в OSM не размечен.")
    lines.append("- Адреса заполнены только у 17 из 485 жилых зданий; в CSV/GeoJSON используется `building_id`.")
    lines.append("- Нет атрибутов тротуаров, переходов, освещения и барьеров; маршрут может идти по неудобной стороне улицы.")
    lines.append("- Скорость 5 км/ч нормативная; не учитываются возраст, рельеф, погода и загрузка переходов.")
    lines.append("- Парки представлены одной точкой на контур; для больших парков это смещает время входа.")
    lines.append("- Поликлиники включают взрослую и детскую; обе считаются доступными всему населению — нужны профили и прикрепление.")
    lines.append("- Поликлиники и больницы без мощности: доступность считается, обеспеченность — нет.")
    lines.append("- Остановки без маршрутов и расписаний: доступность остановки не равна качеству транспорта.")
    if graph_source != "osm":
        lines.append("- Использован офлайн-граф дорог: в нём нет тротуаров и пешеходных дорожек, результаты смещены.")
    lines.append("")
    lines.append("## 8. Файлы")
    lines.append("")
    lines.append("- `04_accessibility_summary.csv` — сводка по сервисам.")
    lines.append("- `04_accessibility_buildings.csv` — время по каждому жилому зданию.")
    lines.append("- `04_accessibility_buildings.geojson` — те же здания с геометрией для QGIS.")
    lines.append("- `04_accessibility_blocks.geojson` — профиль кварталов для QGIS.")
    lines.append("- `04_accessibility.json` — машинно-читаемая версия.")
    lines.append("- `04_accessibility_map.png` — карта 2×2.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Доступность сервисов Ивангорода")
    parser.add_argument(
        "--graph",
        choices=("walk", "roads"),
        default="walk",
        help="walk — пешеходный OSM, roads — офлайн-граф дорог",
    )
    args = parser.parse_args()

    graph_path = WALK_GRAPH if args.graph == "walk" else ROADS_GRAPH
    if not graph_path.exists():
        raise SystemExit(
            f"Нет графа {graph_path}. Сначала запустите src/build_graph.py"
            + (" --mode roads" if args.graph == "roads" else "")
        )
    graph = read_urban_graph(graph_path)
    graph_source = "osm" if args.graph == "walk" else "archive_roads"
    print(f"Граф: {graph_source}, узлов {len(graph.nodes_gdf)}, рёбер {len(graph.edges_gdf)}")

    boundary = read_layer(RAW / "boundary.geojson")
    origins = load_origins()
    blocks = load_blocks()
    origins = attach_blocks(origins, blocks)
    origins = snap_with_penalty(graph, origins, WALK_SPEED_M_MIN)
    print(f"Жилых зданий: {len(origins)}, население: {origins['population'].sum():.0f}")

    buildings_out = origins[
        ["building_id", "address", "population", "floors", "block_id", "node", "off_network_min", "geometry"]
    ].copy()

    summary: list[dict] = []
    summary_by_key: dict[str, dict] = {}
    services_geo: dict[str, gpd.GeoDataFrame] = {}
    total_population = origins["population"]

    for spec in SERVICES:
        key = spec["key"]
        label = spec["label"]
        layer = read_layer(RAW / spec["file"])
        points = points_from_layer(layer, key, label)
        capacity = service_capacity(layer) if spec["capacity"] else None

        values, names, dest_info = compute_nearest(graph, origins, points, key, label)
        buildings_out[f"{key}_min"] = values.values
        buildings_out[f"{key}_name"] = names.values
        services_geo[key] = points

        record = summarize_service(
            key, label, values, total_population, len(layer), capacity, dest_info
        )
        summary.append(record)
        summary_by_key[key] = record
        print(
            f"{label}: объектов {len(layer)}, 15 мин — {format_share(record['share_15_min'])}, "
            f"медиана {format_minutes(record['median_min'])} мин"
        )

    # Комплексный индекс по ключевым сервисам.
    key_matrix = buildings_out[[f"{key}_min" for key in KEY_SERVICES]]
    buildings_out["key_services_15min"] = (key_matrix <= HEADLINE).sum(axis=1)
    buildings_out["all_key_services_15min"] = buildings_out["key_services_15min"] == len(KEY_SERVICES)

    composite = {"distribution": {}}
    for count in range(len(KEY_SERVICES) + 1):
        mask = buildings_out["key_services_15min"] == count
        pop = float(buildings_out.loc[mask, "population"].sum())
        composite["distribution"][str(count)] = {
            "population": pop,
            "share": pop / float(buildings_out["population"].sum()) if len(buildings_out) else None,
            "buildings": int(mask.sum()),
        }
    composite["share_all_5"] = composite["distribution"][str(len(KEY_SERVICES))]["share"]
    composite["share_at_least_3"] = float(
        buildings_out.loc[buildings_out["key_services_15min"] >= 3, "population"].sum()
    ) / float(buildings_out["population"].sum())

    # Обеспеченность местами.
    capacity_rows = []
    for spec in SERVICES:
        if not spec["capacity"]:
            continue
        row = next(x for x in summary if x["key"] == spec["key"])
        cap = row["capacity"]
        per_1000 = (cap / float(total_population.sum()) * 1000) if cap else None
        comment = "Справочно, без возрастной структуры" if spec["key"] in {"school", "kindergarten"} else "Мощность не заполнена"
        capacity_rows.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "objects": row["objects"],
                "capacity": cap,
                "per_1000": per_1000,
                "comment": comment,
            }
        )

    # Кварталы.
    blocks_out = build_blocks_summary(blocks, buildings_out, summary_by_key)
    blocks_out_4326 = blocks_out.to_crs(4326)
    blocks_out_4326.to_file(
        OUT / "04_accessibility_blocks.geojson",
        driver="GeoJSON",
        engine="pyogrio",
    )

    # Худшие кварталы: население >= 50, сортировка по охвату школой.
    sort_col = "school_share_15_min"
    if sort_col in blocks_out.columns:
        worst = blocks_out[blocks_out["population"] >= 50].sort_values(
            sort_col, ascending=True, na_position="first"
        ).head(10)
    else:
        worst = blocks_out.head(0)
    worst_blocks = worst[
        [
            c
            for c in (
                "block_id",
                "population",
                "school_share_15_min",
                "kindergarten_share_15_min",
                "polyclinic_share_15_min",
                "key_services_mean",
            )
            if c in worst.columns
        ]
    ].copy()

    # Карта.
    map_path = make_map(buildings_out, blocks, boundary, services_geo, summary_by_key)

    # CSV и JSON.
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "04_accessibility_summary.csv", index=False, encoding="utf-8-sig")

    buildings_csv = buildings_out.drop(columns="geometry").copy()
    buildings_csv.to_csv(OUT / "04_accessibility_buildings.csv", index=False, encoding="utf-8-sig")
    buildings_out.to_crs(4326).to_file(
        OUT / "04_accessibility_buildings.geojson",
        driver="GeoJSON",
        engine="pyogrio",
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graph_source": graph_source,
        "graph_nodes": int(len(graph.nodes_gdf)),
        "graph_edges": int(len(graph.edges_gdf)),
        "walk_speed_kmh": WALK_SPEED_KMH,
        "headline_min": HEADLINE,
        "thresholds_min": THRESHOLDS,
        "key_services": KEY_SERVICES,
        "population": float(total_population.sum()),
        "buildings": int(len(buildings_out)),
        "summary": summary,
        "composite": composite,
        "capacity": capacity_rows,
        "worst_blocks": worst_blocks.to_dict(orient="records"),
    }
    (OUT / "04_accessibility.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (OUT / "04_accessibility.md").write_text(
        render_markdown(
            graph,
            graph_source,
            buildings_out,
            blocks_out,
            summary,
            composite,
            capacity_rows,
            worst_blocks,
            map_path,
        ),
        encoding="utf-8",
    )

    print(f"Готово: {OUT / '04_accessibility.md'}")
    print(f"Карта: {map_path}")
    print(
        f"Комплексно 15 мин: все 5 — {format_share(composite['share_all_5'])}, "
        f"хотя бы 3 — {format_share(composite['share_at_least_3'])}"
    )


if __name__ == "__main__":
    main()
