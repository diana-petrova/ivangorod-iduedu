# -*- coding: utf-8 -*-
"""Доступность сервисов от центроидов всех кварталов.

Нужна для dashboard-совместимых полей `service_access_*_min` и
`*_service_count_15min` по всем кварталам, а не только по жилым.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\compute_block_access.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

import compute_accessibility as ca  # noqa: E402

OUT = BASE / "output" / "accessibility"
SCENARIOS = BASE / "data" / "processed" / "scenarios"
HEADLINE = 15


def run(scenario: str, mode: str) -> None:
    cfg = ca.MODE_CASES[mode]
    graph = ca.read_urban_graph(cfg["graph"])
    centroids = ca.read_layer(SCENARIOS / scenario / "blocks_centroids.geojson", graph.crs).reset_index(drop=True)
    services = ca.read_layer(SCENARIOS / scenario / "services.geojson", graph.crs).reset_index(drop=True)
    print(f"=== block access: {scenario} / {mode}: {len(centroids)} blocks × {len(services)} services ===")

    origins = ca.snap(centroids, graph, cfg["speed_m_min"], "origin")
    services = ca.snap(services, graph, cfg["speed_m_min"], "dest")
    matrix = ca.matrix_with_penalty(
        graph,
        origins,
        services,
        speed_m_min=cfg["speed_m_min"],
        departure_time=cfg["departure_time"],
        weight="time_min",
    )
    matrix = matrix.replace([np.inf, -np.inf], np.nan)

    out = origins[["block_id", "source_fid", "node", "origin_off_min"]].copy()
    extra: dict[str, pd.Series] = {}

    for group in ca.ACCESS_GROUPS:
        rows = services[services["service_group_slug"] == group]
        cols = rows.index.tolist()
        if not cols:
            extra[f"service_access_{group}_min"] = pd.Series(np.nan, index=out.index)
            extra[f"{group}_service_count_15min"] = pd.Series(0, index=out.index)
            continue
        subset = matrix.loc[:, cols]
        extra[f"service_access_{group}_min"] = subset.min(axis=1)
        extra[f"{group}_service_count_15min"] = (subset <= HEADLINE).sum(axis=1).astype(int)

    for service_type in sorted(services["service_type"].unique()):
        rows = services[services["service_type"] == service_type]
        cols = rows.index.tolist()
        if not cols:
            extra[f"service_access_{service_type}_min"] = pd.Series(np.nan, index=out.index)
            extra[f"{service_type}_service_count_15min"] = pd.Series(0, index=out.index)
            continue
        subset = matrix.loc[:, cols]
        extra[f"service_access_{service_type}_min"] = subset.min(axis=1)
        extra[f"{service_type}_service_count_15min"] = (subset <= HEADLINE).sum(axis=1).astype(int)

    # Ёмкость школ/детсадов, реально доступная с квартала (для упрощённой обеспеченности).
    for service_type, cutoff in (("school", 15), ("kindergarten", 15)):
        rows = services[services["service_type"] == service_type]
        cols = rows.index.tolist()
        if not cols:
            extra[f"{service_type}_capacity_{cutoff}min"] = pd.Series(0.0, index=out.index)
            continue
        subset = matrix.loc[:, cols]
        capacities = pd.to_numeric(rows["capacity"], errors="coerce").fillna(0).values
        extra[f"{service_type}_capacity_{cutoff}min"] = pd.Series(
            ((subset <= cutoff).values * capacities).sum(axis=1), index=out.index
        )

    out = pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)

    social_groups = ["education", "healthcare", "social_sphere", "culture", "recreation"]
    consumer_groups = ["retail", "food", "tourism", "household_services", "transport"]
    social_cols = [f"service_access_{g}_min" for g in social_groups if f"service_access_{g}_min" in out.columns]
    consumer_cols = [f"service_access_{g}_min" for g in consumer_groups if f"service_access_{g}_min" in out.columns]
    out["service_access_social_min"] = out[social_cols].min(axis=1)
    out["service_access_consumer_min"] = out[consumer_cols].min(axis=1)
    all_cols = [f"service_access_{g}_min" for g in ca.ACCESS_GROUPS if f"service_access_{g}_min" in out.columns]
    out["service_access_any_min"] = out[all_cols].min(axis=1)
    for sphere, groups in (("social", social_groups), ("consumer", consumer_groups)):
        count_cols = [f"{g}_service_count_15min" for g in groups if f"{g}_service_count_15min" in out.columns]
        out[f"{sphere}_service_count_15min"] = out[count_cols].sum(axis=1)
    all_count_cols = [f"{g}_service_count_15min" for g in ca.ACCESS_GROUPS if f"{g}_service_count_15min" in out.columns]
    out["service_count_15min"] = out[all_count_cols].sum(axis=1)

    out["mode"] = mode
    out["scenario"] = scenario
    out = out.drop(columns=["node", "origin_off_min"], errors="ignore")
    path = OUT / scenario / f"block_service_access_{mode}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  → {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("baseline", "mp"), default=None)
    parser.add_argument("--mode", choices=sorted(ca.MODE_CASES), default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all:
        tasks = [
            (scenario, mode)
            for scenario in ("baseline", "mp")
            for mode in ("walk", "intermodal_local_summer", "intermodal_local_plus_summer", "intermodal_local_winter")
        ]
    else:
        if not args.scenario or not args.mode:
            parser.error("Укажите --all или --scenario и --mode")
        tasks = [(args.scenario, args.mode)]
    for scenario, mode in tasks:
        run(scenario, mode)


if __name__ == "__main__":
    main()
