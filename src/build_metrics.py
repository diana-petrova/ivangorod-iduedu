# -*- coding: utf-8 -*-
"""Сборка dashboard-совместимых метрик кварталов.

Объединяет:
  * геометрию и source_fid кварталов;
  * доступность от центроидов всех кварталов;
  * население и характеристики жилых зданий;
  * land use;
  * количество и разнообразие сервисов;
  * упрощённую обеспеченность школами и детсадами.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\build_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
SCENARIOS = BASE / "data" / "processed" / "scenarios"
ACCESS = BASE / "output" / "accessibility"
OUT = BASE / "output" / "dashboard"
WORK_CRS = 32635

LANDUSE_PATHS = {
    "baseline": BASE
    / "data"
    / "raw"
    / "ivangorod_export_2026-10-20"
    / "Ивангородское городское поселение"
    / "landuse.geojson",
    "mp": BASE / "data" / "raw" / "mp_2026-12-13" / "Основа" / "landuse.geojson",
}

SOCIAL_GROUPS = ["education", "healthcare", "social_sphere", "culture", "recreation"]
CONSUMER_GROUPS = ["retail", "food", "tourism", "household_services", "transport"]
ALL_GROUPS = [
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

LAND_USE_RULES = {
    "Индивидуальные жилые дома": "residential",
    "Малоэтажные многоквартирные дома": "residential",
    "Сренеэтажные жилые дома": "residential",
    "Среднеэтажные жилые дома": "residential",
    "Многоэтажные жилые дома": "residential",
    "Зона исторической застройки": "residential",
    "Многофункциональная общественно-деловая зона": "business",
    "Специализированная общественная застройка": "special",
    "Производственные зоны": "industrial",
    "Коммунально-складская зона": "industrial",
    "Транспортная инфраструктура": "transport",
    "Инженерная инфраструктура": "special",
    "Зона природных ландшафтов": "recreation",
    "Леса": "recreation",
    "Озеленённые территории общего пользования": "recreation",
    "Зоны отдыха": "recreation",
    "Акватории": "recreation",
    "Зоны с/х использования": "agriculture",
    "СНТ": "agriculture",
    "Зона ритуального назначения (кладбище)": "special",
    "Режимные территории": "special",
}


def read_layer(path: Path, crs: int = WORK_CRS) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(crs)


def safe_div(a, b):
    if b is None or (isinstance(b, float) and (np.isnan(b) or b == 0)):
        return None
    if isinstance(b, pd.Series):
        return a / b.replace({0: np.nan})
    return a / b if b != 0 else None


def shannon(values: pd.Series) -> float:
    counts = values.value_counts()
    if counts.empty or len(counts) <= 1:
        return 0.0
    probs = counts / counts.sum()
    return float(-(probs * np.log(probs)).sum())


def land_use_metrics(blocks: gpd.GeoDataFrame, landuse_path: Path) -> pd.DataFrame:
    zones = read_layer(landuse_path, blocks.crs)
    if "function" in zones.columns:
        zones = zones.rename(columns={"function": "functional_zone"})
    zones = zones[zones["functional_zone"].notna()].copy()
    zones["land_use_category"] = zones["functional_zone"].map(LAND_USE_RULES).fillna("other")
    zones = zones[["land_use_category", "geometry"]]
    base = blocks.reset_index(drop=True)[["block_id", "geometry"]]
    overlay = gpd.overlay(base, zones, how="intersection", keep_geom_type=True)
    if overlay.empty:
        return pd.DataFrame({"block_id": blocks["block_id"].astype(int).values})
    overlay["intersect_area"] = overlay.area
    area = overlay.groupby(["block_id", "land_use_category"])["intersect_area"].sum().reset_index()
    area["share_area"] = area["intersect_area"] / area["block_id"].map(
        blocks.set_index("block_id").area
    )
    wide = area.pivot_table(
        index="block_id", columns="land_use_category", values="share_area", aggfunc="sum", fill_value=0.0
    )
    wide = wide.clip(lower=0, upper=1)
    category_columns = wide.columns.tolist()
    wide["land_use"] = wide[category_columns].idxmax(axis=1)
    wide["share"] = wide[category_columns].max(axis=1)
    wide = wide.reset_index()
    for category in ("residential", "business", "recreation", "industrial", "transport", "special", "agriculture"):
        if category not in wide.columns:
            wide[category] = 0.0
    return wide


def building_metrics(blocks: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame) -> pd.DataFrame:
    buildings = buildings.copy()
    for col in ("population", "number_of_floors", "footprint_area", "build_floor_area", "living_area", "non_living_area"):
        if col in buildings.columns:
            buildings[col] = pd.to_numeric(buildings[col], errors="coerce").fillna(0)
        else:
            buildings[col] = 0.0
    buildings["is_living_num"] = buildings["is_living"].astype(bool).astype(int) if "is_living" in buildings.columns else 0
    grouped = buildings.groupby("block_id").agg(
        buildings_count=("building_id", "count"),
        is_living=("is_living_num", "sum"),
        number_of_floors=("number_of_floors", "sum"),
        footprint_area=("footprint_area", "sum"),
        build_floor_area=("build_floor_area", "sum"),
        living_area=("living_area", "sum"),
        non_living_area=("non_living_area", "sum"),
        population=("population", "sum"),
    ).reset_index()
    grouped = grouped.merge(
        blocks.reset_index(drop=True)[["block_id", "area_m2"]], on="block_id", how="right"
    )
    grouped = grouped.fillna(0)
    grouped["site_area"] = grouped["area_m2"]
    grouped["fsi"] = grouped["build_floor_area"] / grouped["site_area"].replace(0, np.nan)
    grouped["gsi"] = grouped["footprint_area"] / grouped["site_area"].replace(0, np.nan)
    grouped["mxi"] = grouped["non_living_area"] / (
        grouped["living_area"] + grouped["non_living_area"]
    ).replace(0, np.nan)
    grouped["share_living"] = grouped["living_area"] / grouped["build_floor_area"].replace(0, np.nan)
    grouped["share_non_living"] = grouped["non_living_area"] / grouped["build_floor_area"].replace(0, np.nan)
    grouped["l"] = grouped["living_area"] / grouped["population"].replace(0, np.nan)
    grouped["osr"] = grouped["site_area"] / grouped["population"].replace(0, np.nan)
    return grouped.drop(columns=["area_m2"], errors="ignore")


def service_metrics(blocks: gpd.GeoDataFrame, services: gpd.GeoDataFrame) -> pd.DataFrame:
    services = services.copy().reset_index(drop=True)
    joined = gpd.sjoin(
        services[["service_type", "service_group_slug", "service_sphere", "geometry"]],
        blocks.reset_index(drop=True)[["block_id", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[joined["block_id"].notna()].copy()
    rows = []
    for block_id, group in joined.groupby("block_id"):
        rows.append(
            {
                "block_id": int(block_id),
                "services_count": int(len(group)),
                "services_social_count": int((group["service_sphere"] == "social").sum()),
                "services_consumer_count": int((group["service_sphere"] == "consumer").sum()),
                "services_other_count": int((group["service_sphere"] == "other").sum()),
                "shannon_diversity": shannon(group["service_type"]),
                "services_social_diversity": shannon(group.loc[group["service_sphere"] == "social", "service_type"]),
                "services_consumer_diversity": shannon(group.loc[group["service_sphere"] == "consumer", "service_type"]),
            }
        )
    out = pd.DataFrame(rows)
    out = blocks.reset_index(drop=True)[["block_id", "area_m2"]].merge(out, on="block_id", how="left").fillna(0)
    out["services_density"] = out["services_count"] / (out["area_m2"] / 1_000_000).replace(0, np.nan)
    out["services_social_density"] = out["services_social_count"] / (out["area_m2"] / 1_000_000).replace(0, np.nan)
    out["services_consumer_density"] = out["services_consumer_count"] / (out["area_m2"] / 1_000_000).replace(0, np.nan)
    return out.drop(columns=["area_m2"])


def capacity_metrics(blocks: gpd.GeoDataFrame, services: gpd.GeoDataFrame) -> pd.DataFrame:
    services = services.copy().reset_index(drop=True)
    joined = gpd.sjoin(
        services[["service_type", "capacity", "geometry"]],
        blocks.reset_index(drop=True)[["block_id", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[joined["block_id"].notna()].copy()
    rows = []
    specs = [
        ("school", "capacity", "schools_count", "capacity_is_estimate"),
        ("kindergarten", "kindergarten_capacity", "kindergartens_count", "kindergarten_capacity_is_estimate"),
    ]
    for service_type, capacity_col, count_col, missing_col in specs:
        group = joined[joined["service_type"] == service_type]
        agg = group.groupby("block_id").agg(
            **{
                capacity_col: ("capacity", "sum"),
                count_col: ("service_type", "count"),
                missing_col: ("capacity", lambda x: bool(pd.isna(x).any())),
            }
        ).reset_index()
        agg = blocks.reset_index(drop=True)[["block_id"]].merge(agg, on="block_id", how="left")
        agg[capacity_col] = agg[capacity_col].fillna(0)
        agg[count_col] = agg[count_col].fillna(0).astype(int)
        agg[missing_col] = agg[missing_col].fillna(False).astype(bool)
        rows.append(agg)
    out = rows[0]
    for frame in rows[1:]:
        out = out.merge(frame, on="block_id", how="outer")
    return out


def provision_metrics(blocks: gpd.GeoDataFrame, metrics: pd.DataFrame, matrix_path: Path) -> pd.DataFrame:
    matrix = pd.read_csv(matrix_path, index_col=0, encoding="utf-8-sig")
    matrix.index = matrix.index.astype(int)
    matrix.columns = matrix.columns.astype(int)
    out = metrics.copy()

    for prefix, cutoff, demand_rate in (
        ("school", 15, 0.120),
        ("kindergarten", 15, 0.060),
    ):
        capacity_col = "capacity" if prefix == "school" else "kindergarten_capacity"
        access_col = f"service_access_{prefix}_min"
        demand_col = "demand" if prefix == "school" else "kindergarten_demand"
        out[demand_col] = (out["population"].fillna(0) * demand_rate).round().astype(int)
        within_column = f"{prefix}_capacity_{cutoff}min"
        if within_column in out.columns:
            within_capacity = out[within_column].fillna(0).astype(float).tolist()
        else:
            within_capacity = []
            for block_id in out["block_id"].astype(int):
                if block_id not in matrix.index:
                    within_capacity.append(0.0)
                    continue
                reachable = matrix.columns[matrix.loc[block_id] <= cutoff]
                within_capacity.append(float(out.set_index("block_id").loc[reachable, capacity_col].fillna(0).sum()))
        out[f"{prefix}_capacity_within"] = within_capacity
        out[f"{prefix}_capacity_without"] = np.maximum(out[capacity_col].fillna(0) - out[f"{prefix}_capacity_within"], 0)
        out[f"{prefix}_capacity_left"] = out[f"{prefix}_capacity_within"] - out[demand_col]
        out[f"{prefix}_demand_within"] = np.where(out[access_col] <= cutoff, out[demand_col], 0)
        out[f"{prefix}_demand_without"] = out[demand_col] - out[f"{prefix}_demand_within"]
        out[f"{prefix}_demand_left"] = out[demand_col] - out[f"{prefix}_demand_within"]
        out[f"{prefix}_provision_strong"] = np.where(
            out[demand_col] > 0,
            np.minimum(out[f"{prefix}_capacity_within"] / out[demand_col].replace(0, np.nan), 1.0),
            np.nan,
        )
        out[f"{prefix}_provision_weak"] = np.where(
            out[demand_col] > 0,
            np.minimum(out[capacity_col] / out[demand_col].replace(0, np.nan), 1.0),
            np.nan,
        )

    # Алиасы под имена полей dashboard одногруппницы (школы — без префикса).
    for target, source in (
        ("capacity_within", "school_capacity_within"),
        ("capacity_left", "school_capacity_left"),
        ("capacity_without", "school_capacity_without"),
        ("provision_strong", "school_provision_strong"),
        ("provision_weak", "school_provision_weak"),
    ):
        if source in out.columns:
            out[target] = out[source]

    # Верхнеуровневые социальные/потребительские показатели.
    social_access = [f"service_access_{g}_min" for g in SOCIAL_GROUPS if f"service_access_{g}_min" in out.columns]
    consumer_access = [f"service_access_{g}_min" for g in CONSUMER_GROUPS if f"service_access_{g}_min" in out.columns]
    all_access = [f"service_access_{g}_min" for g in ALL_GROUPS if f"service_access_{g}_min" in out.columns]
    out["service_access_social_min"] = out[social_access].min(axis=1)
    out["service_access_consumer_min"] = out[consumer_access].min(axis=1)
    out["service_access_any_min"] = out[all_access].min(axis=1)
    for sphere, groups in (("social", SOCIAL_GROUPS), ("consumer", CONSUMER_GROUPS)):
        cols = [f"{g}_service_count_15min" for g in groups if f"{g}_service_count_15min" in out.columns]
        out[f"{sphere}_service_count_15min"] = out[cols].sum(axis=1)
    all_count = [f"{g}_service_count_15min" for g in ALL_GROUPS if f"{g}_service_count_15min" in out.columns]
    out["service_count_15min"] = out[all_count].sum(axis=1)
    return out


def build_scenario(scenario: str) -> dict:
    scenario_dir = SCENARIOS / scenario
    blocks = read_layer(scenario_dir / "blocks.geojson")
    blocks = blocks.reset_index(drop=True)
    buildings = read_layer(scenario_dir / "buildings.geojson")
    services = read_layer(scenario_dir / "services.geojson")

    access = pd.read_csv(ACCESS / scenario / "block_service_access_walk.csv", encoding="utf-8-sig")
    block_walk = pd.read_csv(ACCESS / scenario / "accessibility_blocks_walk.csv", encoding="utf-8-sig")
    block_walk = block_walk.drop(
        columns=[
            "population",
            "buildings",
            "social_service_count_15min",
            "consumer_service_count_15min",
            "service_count_15min",
        ],
        errors="ignore",
    )

    metrics = blocks.drop(columns=["geometry"], errors="ignore").copy()
    metrics = metrics.merge(access.drop(columns=["source_fid"], errors="ignore"), on="block_id", how="left")
    metrics = metrics.merge(block_walk, on="block_id", how="left")
    metrics = metrics.merge(building_metrics(blocks, buildings), on="block_id", how="left")
    metrics = metrics.merge(service_metrics(blocks, services), on="block_id", how="left")
    metrics = metrics.merge(capacity_metrics(blocks, services), on="block_id", how="left")
    land = land_use_metrics(blocks, LANDUSE_PATHS[scenario])
    metrics = metrics.merge(land, on="block_id", how="left")

    metrics = provision_metrics(blocks, metrics, ACCESS / scenario / "block_matrix_walk_time.csv")
    metrics["scenario"] = scenario
    metrics["area_accessibility"] = np.nan

    # Упорядочиваем ключевые колонки.
    first = [
        "block_id",
        "source_fid",
        "scenario",
        "land_use",
        "share",
        "population",
        "buildings_count",
        "is_living",
        "number_of_floors",
        "footprint_area",
        "build_floor_area",
        "living_area",
        "non_living_area",
        "site_area",
        "fsi",
        "gsi",
        "mxi",
        "l",
        "osr",
        "share_living",
        "share_non_living",
        "demand",
        "demand_within",
        "demand_left",
        "demand_without",
        "capacity",
        "capacity_within",
        "capacity_left",
        "capacity_without",
        "provision_strong",
        "provision_weak",
        "capacity_is_estimate",
        "kindergarten_demand",
        "kindergarten_demand_within",
        "kindergarten_demand_left",
        "kindergarten_demand_without",
        "kindergarten_capacity",
        "kindergarten_capacity_within",
        "kindergarten_capacity_left",
        "kindergarten_capacity_without",
        "kindergarten_provision_strong",
        "kindergarten_provision_weak",
        "kindergarten_capacity_is_estimate",
        "area_accessibility",
        "services_count",
        "services_density",
        "shannon_diversity",
        "services_social_count",
        "services_social_density",
        "services_social_diversity",
        "services_consumer_count",
        "services_consumer_density",
        "services_consumer_diversity",
        "service_access_any_min",
        "service_count_15min",
        "service_access_social_min",
        "social_service_count_15min",
        "service_access_consumer_min",
        "consumer_service_count_15min",
    ]
    first = [c for c in first if c in metrics.columns]
    rest = [c for c in metrics.columns if c not in first]
    metrics = metrics[first + rest]
    for col in metrics.select_dtypes(include=[np.number]).columns:
        metrics[col] = metrics[col].replace([np.inf, -np.inf], np.nan)

    out_dir = OUT / scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "blocks_metrics.csv", index=False, encoding="utf-8-sig")

    geo = metrics.merge(blocks[["block_id", "geometry"]], on="block_id", how="left")
    geo = gpd.GeoDataFrame(geo, geometry="geometry", crs=blocks.crs)
    geo.to_crs(4326).to_file(out_dir / "blocks_metrics.geojson", driver="GeoJSON", engine="pyogrio")

    # Сводки по группам и типам.
    by_group = []
    for group in ALL_GROUPS:
        col_min = f"service_access_{group}_min"
        col_count = f"{group}_service_count_15min"
        if col_min not in metrics.columns:
            continue
        by_group.append(
            {
                "service_group_slug": group,
                "objects_total": int((services["service_group_slug"] == group).sum()),
                "median_nearest_min": metrics[col_min].median(),
                "share_blocks_within_15": float((metrics[col_count] > 0).mean()),
                "median_count_15": metrics[col_count].median(),
            }
        )
    pd.DataFrame(by_group).to_csv(out_dir / "service_group_summary.csv", index=False, encoding="utf-8-sig")

    by_type = []
    for service_type in sorted(services["service_type"].unique()):
        col_min = f"service_access_{service_type}_min"
        col_count = f"{service_type}_service_count_15min"
        if col_min not in metrics.columns:
            continue
        by_type.append(
            {
                "service_type": service_type,
                "objects_total": int((services["service_type"] == service_type).sum()),
                "median_nearest_min": metrics[col_min].median(),
                "share_blocks_within_15": float((metrics[col_count] > 0).mean()),
                "median_count_15": metrics[col_count].median(),
            }
        )
    pd.DataFrame(by_type).to_csv(out_dir / "service_type_summary.csv", index=False, encoding="utf-8-sig")

    total_population = float(metrics["population"].sum())

    def population_share(column: str) -> float | None:
        if column not in metrics.columns or total_population == 0:
            return None
        return float((metrics[column].fillna(0) * metrics["population"]).sum() / total_population)

    summary = {
        "scenario": scenario,
        "blocks": int(len(metrics)),
        "population": total_population,
        "services": int(len(services)),
        "school_capacity": float(metrics["capacity"].sum()),
        "kindergarten_capacity": float(metrics["kindergarten_capacity"].sum()),
        "median_service_access_any_min": float(metrics["service_access_any_min"].median()),
        "share_population_15min_education": population_share("education_share_15min"),
        "share_population_15min_healthcare": population_share("healthcare_share_15min"),
        "share_population_15min_school": population_share("school_share_15min"),
        "share_population_15min_kindergarten": population_share("kindergarten_share_15min"),
        "share_population_15min_polyclinic": population_share("polyclinic_share_15min"),
        "share_population_15min_hospital": population_share("hospital_share_15min"),
        "share_population_15min_pharmacy": population_share("pharmacy_share_15min"),
        "share_population_15min_supermarket": population_share("supermarket_share_15min"),
        "share_population_15min_park": population_share("park_share_15min"),
        "share_population_15min_bus_stop": population_share("bus_stop_share_15min"),
        "share_population_15min_social_sphere": population_share("social_sphere_share_15min"),
        "median_school_access_min": float(metrics["service_access_school_min"].median()),
        "median_polyclinic_access_min": float(metrics["service_access_polyclinic_min"].median()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = [build_scenario("baseline"), build_scenario("mp")]
    (OUT / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
