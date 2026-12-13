# -*- coding: utf-8 -*-
"""Построение пешеходного графа Ивангорода.

Два режима:
  walk  — полноценная пешеходная сеть из OpenStreetMap через Overpass API
          (тротуары, дорожки, переходы, лестницы и т.п.);
  roads — офлайн-запасной вариант из roads.geojson архива (только улицы,
          без тротуаров и пешеходных дорожек).

Граф сохраняется в native-формат iduedu (``.urbangraph``), поэтому повторный
запуск доступности не требует интернета.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\build_graph.py
    .\\.venv\\Scripts\\python.exe .\\src\\build_graph.py --mode roads
    .\\.venv\\Scripts\\python.exe .\\src\\build_graph.py --refresh

Результаты:
    data/processed/ivangorod_walk.urbangraph
    data/processed/ivangorod_roads.urbangraph
    output/03_graph_summary.md / .json
    output/03_graph_edges.geojson
    output/03_graph_nodes.geojson
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

from iduedu import (
    gdf2graph,
    get_walk_graph,
    keep_largest_connected_component,
    nx_graph2urban_graph,
    read_urban_graph,
    use_pbf,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение"
BOUNDARY_PATH = RAW / "boundary.geojson"
ROADS_PATH = RAW / "roads.geojson"
PROCESSED = BASE / "data" / "processed"
OUT = BASE / "output"

WALK_GRAPH = PROCESSED / "ivangorod_walk.urbangraph"
ROADS_GRAPH = PROCESSED / "ivangorod_roads.urbangraph"
WALK_SPEED_KMH = 5.0
WALK_SPEED_M_MIN = WALK_SPEED_KMH * 1000 / 60


def read_boundary() -> gpd.GeoDataFrame:
    boundary = gpd.read_file(BOUNDARY_PATH, engine="pyogrio")
    if boundary.crs is None:
        boundary = boundary.set_crs(4326)
    return boundary.to_crs(4326)


def build_walk(refresh: bool = False, pbf_path: Path | None = None):
    """Строит пешеходный граф OSM. Требует интернет, PBF или кэш Overpass."""
    if WALK_GRAPH.exists() and not refresh:
        print(f"Читаю кэш пешеходного графа: {WALK_GRAPH}")
        return read_urban_graph(WALK_GRAPH), "osm"

    boundary = read_boundary()
    if pbf_path is not None:
        if not pbf_path.exists():
            raise FileNotFoundError(f"Нет PBF: {pbf_path}")
        print(f"Строю пешеходный граф из локального PBF: {pbf_path}")
        with use_pbf(pbf_path):
            graph = get_walk_graph(
                territory=boundary,
                clip_by_territory=True,
                simplify=True,
                keep_largest_subgraph=True,
                walk_speed=WALK_SPEED_M_MIN,
            )
    else:
        print("Строю пешеходный граф OSM через Overpass...")
        graph = get_walk_graph(
            territory=boundary,
            clip_by_territory=True,
            simplify=True,
            keep_largest_subgraph=True,
            walk_speed=WALK_SPEED_M_MIN,
        )
    before = len(graph.nodes_gdf)
    graph = keep_largest_connected_component(graph, mode="auto")
    after = len(graph.nodes_gdf)
    if after < before:
        print(f"Оставлена крупнейшая компонента: {after} из {before} узлов")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    graph.write(WALK_GRAPH)
    print(f"Сохранено: {WALK_GRAPH}")
    return graph, "osm"


def build_roads(refresh: bool = False):
    """Строит офлайн-граф из roads.geojson (только улицы, без тротуаров)."""
    if ROADS_GRAPH.exists() and not refresh:
        print(f"Читаю кэш графа дорог: {ROADS_GRAPH}")
        return read_urban_graph(ROADS_GRAPH), "archive_roads"

    roads = gpd.read_file(ROADS_PATH, engine="pyogrio")
    if roads.crs is None:
        roads = roads.set_crs(4326)
    roads = roads.to_crs(4326)
    roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty].copy()

    print(f"Строю граф из {len(roads)} сегментов roads.geojson...")
    nx_graph = gdf2graph(
        roads,
        speed=WALK_SPEED_KMH,
        check_intersections=True,
        reproject_to_utm_crs=True,
    )
    # nx_graph2urban_graph не принимает DiGraph с неуникальными (u, v).
    nx_graph = nx_graph.to_undirected()
    graph = nx_graph2urban_graph(nx_graph, check_oneway=False)
    before = len(graph.nodes_gdf)
    graph = keep_largest_connected_component(graph, mode="auto")
    after = len(graph.nodes_gdf)
    if after < before:
        print(f"Оставлена крупнейшая компонента: {after} из {before} узлов")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    graph.write(ROADS_GRAPH)
    print(f"Сохранено: {ROADS_GRAPH}")
    return graph, "archive_roads"


def json_safe(value):
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if pd.isna(value) else round(value, 4)
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def graph_summary(graph, source: str) -> dict:
    stats = graph.graph_stats()
    stats_dict = {str(k): json_safe(v) for k, v in stats.items()}
    bounds = [round(float(x), 6) for x in graph.edges_gdf.total_bounds]
    return {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "graph_type": str(getattr(graph, "type", "")),
        "crs": str(graph.crs),
        "nodes": int(len(graph.nodes_gdf)),
        "edges": int(len(graph.edges_gdf)),
        "is_directed": bool(graph.is_directed),
        "is_multigraph": bool(graph.is_multigraph),
        "bounds_epsg32635": bounds,
        "walk_speed_kmh": WALK_SPEED_KMH,
        "stats": stats_dict,
    }


def export_geojson(graph) -> None:
    edges = graph.edges_gdf.copy()
    edge_cols = [
        c
        for c in ("u", "v", "length_meter", "time_min", "highway", "name", "type", "k")
        if c in edges.columns
    ]
    edges = edges[edge_cols + ["geometry"]].to_crs(4326)
    edges.to_file(OUT / "03_graph_edges.geojson", driver="GeoJSON", engine="pyogrio")

    nodes = graph.nodes_gdf.copy().reset_index()
    nodes = nodes.rename(columns={nodes.columns[0]: "node_id"})
    nodes = nodes.to_crs(4326)
    nodes.to_file(OUT / "03_graph_nodes.geojson", driver="GeoJSON", engine="pyogrio")


def render_markdown(summary: dict) -> str:
    stats = summary["stats"]
    lines = [
        "# Граф улично-дорожной сети Ивангорода",
        "",
        f"- Построен: **{summary['built_at_utc']}**",
        f"- Источник: **{summary['source']}**",
        f"- Тип: **{summary['graph_type']}**, ориентированный: **{summary['is_directed']}**, мультиграф: **{summary['is_multigraph']}**",
        f"- CRS: **{summary['crs']}**",
        f"- Узлов: **{summary['nodes']}**, рёбер: **{summary['edges']}**",
        f"- Скорость пешехода: **{summary['walk_speed_kmh']} км/ч**",
        "",
        "## Показатели связности",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
    ]
    labels = {
        "node_count": "Узлов",
        "edge_count": "Рёбер",
        "street_count": "Улиц (физических сегментов)",
        "street_length_total": "Суммарная длина, м",
        "street_length_mean": "Средняя длина сегмента, м",
        "dead_end_count": "Тупиков",
        "dead_end_share": "Доля тупиков",
        "intersection_count": "Перекрёстков",
        "intersection_4way_share": "Доля 4-сторонних перекрёстков",
        "circuity_mean": "Коэффициент извилистости",
        "component_count": "Число компонент",
        "largest_component_share": "Доля крупнейшей компоненты",
        "beta_index": "Бета-индекс",
        "gamma_index": "Гамма-индекс",
        "cyclomatic_number": "Цикломатическое число",
        "meshedness": "Связанность (meshedness)",
        "orientation_entropy": "Энтропия ориентаций",
    }
    integer_keys = {
        "node_count",
        "edge_count",
        "street_count",
        "dead_end_count",
        "intersection_count",
        "component_count",
        "cyclomatic_number",
    }
    for key, label in labels.items():
        if key in stats and stats[key] is not None:
            value = stats[key]
            if isinstance(value, float):
                if key in {"dead_end_share", "intersection_4way_share", "largest_component_share", "meshedness"}:
                    value = f"{value * 100:.1f}%"
                elif key in integer_keys:
                    value = f"{value:,.0f}".replace(",", " ")
                else:
                    value = f"{value:,.2f}".replace(",", " ")
            lines.append(f"| {label} | {value} |")

    lines += [
        "",
        "## Файлы",
        "",
        "- `03_graph_edges.geojson` — рёбра для QGIS.",
        "- `03_graph_nodes.geojson` — узлы для QGIS.",
        "- `data/processed/ivangorod_walk.urbangraph` — native-граф для расчётов.",
        "",
        "## Ограничения",
        "",
        "- Пешеходный граф OSM не содержит фактических пешеходных потоков, освещения, качества покрытия и барьеров.",
        "- Скорость 5 км/ч — нормативная, без учёта рельефа, возраста и погоды.",
        "- Если использован режим `roads`, в графе нет тротуаров, дворовых проездов и пешеходных дорожек; "
        "результаты доступности будут смещены.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение графа Ивангорода")
    parser.add_argument(
        "--mode",
        choices=("auto", "walk", "roads"),
        default="auto",
        help="auto: OSM, при ошибке — дороги; walk: только OSM; roads: только архив",
    )
    parser.add_argument("--refresh", action="store_true", help="Перестроить граф заново")
    parser.add_argument(
        "--pbf",
        type=Path,
        default=None,
        help="Локальный .osm.pbf вместо Overpass (например, вырезанный по Ивангороду)",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    graph = None
    source = None
    try:
        if args.mode in ("auto", "walk"):
            graph, source = build_walk(refresh=args.refresh, pbf_path=args.pbf)
        elif args.mode == "roads":
            graph, source = build_roads(refresh=args.refresh)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось построить пешеходный граф OSM: {type(exc).__name__}: {exc}")
        if args.mode == "walk":
            traceback.print_exc()
            raise SystemExit(1) from exc
        print("Перехожу к офлайн-графу из roads.geojson...")
        graph, source = build_roads(refresh=args.refresh)

    summary = graph_summary(graph, source)
    (OUT / "03_graph_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "03_graph_summary.md").write_text(render_markdown(summary), encoding="utf-8")
    export_geojson(graph)

    print(
        f"Готово: узлов {summary['nodes']}, рёбер {summary['edges']}, "
        f"источник {summary['source']}"
    )
    print(f"Отчёт: {OUT / '03_graph_summary.md'}")


if __name__ == "__main__":
    main()
