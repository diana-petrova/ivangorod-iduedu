# -*- coding: utf-8 -*-
"""Подготовка сценарных слоёв: baseline и МП 13.12.26.

Для каждого сценария:
  * block_id — последовательный 0..N-1 (как в dashboard одногруппницы);
  * source_fid — исходный FID (может повторяться);
  * здания привязаны к кварталам;
  * сервисы собраны в один слой, сгруппированы и приведены к точкам.

Результаты:
    data/processed/scenarios/baseline/
    data/processed/scenarios/mp/
    data/processed/scenarios/block_crosswalk.csv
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
RAW_BASE = BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение"
RAW_MP = BASE / "data" / "raw" / "mp_2026-12-13"
OUT = BASE / "data" / "processed" / "scenarios"
WORK_CRS = 32635

SCENARIOS = {
    "baseline": {
        "label": "Исходный датасет",
        "root": RAW_BASE,
        "services": RAW_BASE / "сервисы",
    },
    "mp": {
        "label": "МП 13.12.26",
        "root": RAW_MP / "Основа",
        "services": RAW_MP / "Сервисы",
    },
}

SERVICE_GROUPS = {
    "school": "образование",
    "kindergarten": "образование",
    "college": "образование",
    "university": "образование",
    "extra_education": "образование",
    "hospital": "здравоохранение",
    "polyclinic": "здравоохранение",
    "women_clinic": "здравоохранение",
    "dentist": "здравоохранение",
    "pharmacy": "здравоохранение",
    "rehabilitation": "здравоохранение",
    "emergency": "здравоохранение",
    "orphanage": "социальная сфера",
    "social_facility": "социальная сфера",
    "convenience": "торговля",
    "supermarket": "торговля",
    "mall": "торговля",
    "marketplace": "торговля",
    "market": "торговля",
    "clothes": "торговля",
    "electronic": "торговля",
    "household": "торговля",
    "houseware": "торговля",
    "bakery": "торговля",
    "cafe": "общепит",
    "restaurant": "общепит",
    "bar": "общепит",
    "bank": "услуги",
    "lawyer": "услуги",
    "notary": "услуги",
    "beauty": "услуги",
    "hairdresser": "услуги",
    "post_office": "услуги",
    "community_centre": "услуги",
    "mfz": "услуги",
    "library": "культура",
    "museum": "культура",
    "theatre": "культура",
    "cinema": "культура",
    "religion": "культура",
    "historic": "культура",
    "hotel": "туризм",
    "hostel": "туризм",
    "guest_house": "туризм",
    "bus_stop": "транспорт",
    "bus_station": "транспорт",
    "train_station": "транспорт",
    "train_building": "транспорт",
    "parking": "транспорт",
    "fuel": "транспорт",
    "pier": "транспорт",
    "park": "рекреация",
    "beach": "рекреация",
    "embankment": "рекреация",
    "pitch": "рекреация",
    "playground": "рекреация",
    "stadium": "рекреация",
    "swimming_pool": "рекреация",
    "sport_centre": "рекреация",
    "forest": "природа",
    "farmland": "природа",
    "substation": "инфраструктура",
    "water_works": "инфраструктура",
    "wastewater_plant": "инфраструктура",
    "boilerhouse": "инфраструктура",
    "pumping_station": "инфраструктура",
    "cell_tower": "инфраструктура",
    "engineering": "инфраструктура",
    "hydroelectric_pp": "инфраструктура",
    "cemetery": "специальное",
    "police": "специальное",
    "fire_station": "специальное",
    "outpost": "специальное",
    "recruitment": "специальное",
    "construction": "прочее",
    "chemical": "промышленность",
    "food_industry": "промышленность",
    "light_industry": "промышленность",
}

SOCIAL_GROUPS = {"образование", "здравоохранение", "социальная сфера", "культура", "рекреация"}
CONSUMER_GROUPS = {"торговля", "общепит", "туризм", "услуги", "транспорт"}

GROUP_SLUGS = {
    "образование": "education",
    "здравоохранение": "healthcare",
    "социальная сфера": "social_sphere",
    "культура": "culture",
    "рекреация": "recreation",
    "торговля": "retail",
    "общепит": "food",
    "туризм": "tourism",
    "услуги": "household_services",
    "транспорт": "transport",
    "инфраструктура": "infrastructure",
    "промышленность": "industry",
    "природа": "nature",
    "специальное": "special",
    "прочее": "other",
}

COVERAGE_GROUPS = ["education", "healthcare", "social_sphere", "retail", "recreation", "transport"]
KEY_SERVICE_TYPES = [
    "school",
    "kindergarten",
    "polyclinic",
    "hospital",
    "pharmacy",
    "supermarket",
    "park",
    "bus_stop",
]


def clean_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    for col in out.columns:
        if col == out.geometry.name:
            continue
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda value: value if value is None or isinstance(value, (str, int, float, bool)) else str(value)
            )
    return out


def _largest_polygon(geometry):
    """Как в pipeline одногруппницы: один квартал — один крупнейший полигон."""
    if geometry is None or geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    if geometry.geom_type == "Polygon":
        return geometry
    if geometry.geom_type == "MultiPolygon":
        return max(geometry.geoms, key=lambda part: part.area)
    if geometry.geom_type == "GeometryCollection":
        polygons = [part for part in geometry.geoms if part.geom_type == "Polygon"]
        if polygons:
            return max(polygons, key=lambda part: part.area)
    return None


def load_blocks(path: Path) -> gpd.GeoDataFrame:
    blocks = gpd.read_file(path, engine="pyogrio")
    if blocks.crs is None:
        blocks = blocks.set_crs(WORK_CRS)
    blocks = blocks.to_crs(WORK_CRS)
    blocks = blocks[blocks.geometry.notna() & ~blocks.geometry.is_empty].copy()
    blocks["geometry"] = blocks.geometry.apply(_largest_polygon)
    blocks = blocks[blocks.geometry.notna() & ~blocks.geometry.is_empty].copy()
    # Как в pipeline одногруппницы: block_id — плотный диапазон.
    blocks = blocks.reset_index(drop=True)
    blocks["block_id"] = np.arange(len(blocks), dtype=int)
    blocks["source_fid"] = pd.to_numeric(blocks.get("FID"), errors="coerce")
    blocks["source_row"] = np.arange(len(blocks), dtype=int)
    blocks["area_m2"] = blocks.area.round(1)
    blocks = blocks.set_index("block_id", drop=False)
    blocks.index.name = "block_id"
    return blocks


def load_buildings(path: Path) -> gpd.GeoDataFrame:
    buildings = gpd.read_file(path, engine="pyogrio")
    if buildings.crs is None:
        buildings = buildings.set_crs(4326)
    buildings = buildings.to_crs(WORK_CRS)
    buildings = buildings[buildings.geometry.notna() & ~buildings.geometry.is_empty].copy()
    buildings = buildings.reset_index(drop=True)
    buildings["building_id"] = [f"BLD_{i + 1:04d}" for i in range(len(buildings))]
    for col in ("population", "population_rosstat", "number_of_floors", "footprint_area", "living_area"):
        if col in buildings.columns:
            buildings[col] = pd.to_numeric(buildings[col], errors="coerce")
        else:
            buildings[col] = np.nan
    buildings["is_living"] = (
        pd.to_numeric(buildings.get("Is_living"), errors="coerce").fillna(0).astype(int).astype(bool)
    )
    buildings["population"] = buildings["population"].fillna(0).clip(lower=0)
    buildings["geometry"] = buildings.geometry.representative_point()
    return buildings


def attach_blocks(buildings: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    block_points = blocks.reset_index(drop=True)[["block_id", "geometry"]]
    joined = gpd.sjoin(
        buildings[["building_id", "geometry"]],
        block_points,
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]
    mapping = joined.set_index("building_id")["block_id"]
    out = buildings.copy()
    out["block_id"] = out["building_id"].map(mapping)
    missing = out["block_id"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(
            out.loc[missing, ["building_id", "geometry"]],
            block_points,
            how="left",
            max_distance=500,
        )
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        out.loc[missing, "block_id"] = out.loc[missing, "building_id"].map(
            nearest.set_index("building_id")["block_id"]
        )
    return out


def _service_name(row: pd.Series) -> str:
    for col in ("service_name", "srevice_name", "name"):
        value = row.get(col)
        if value is not None and not pd.isna(value) and str(value).strip():
            return str(value).strip()
    return ""


def load_services(services_dir: Path, scenario_key: str) -> gpd.GeoDataFrame:
    frames = []
    for path in sorted(services_dir.glob("*.geojson")):
        layer = gpd.read_file(path, engine="pyogrio")
        if layer.empty:
            continue
        if layer.crs is None:
            layer = layer.set_crs(4326)
        layer = layer.to_crs(WORK_CRS)
        layer = layer[layer.geometry.notna() & ~layer.geometry.is_empty].copy()
        if layer.empty:
            continue
        service_type = path.stem
        layer = layer.explode(index_parts=False, ignore_index=True)
        layer["geometry"] = layer.geometry.representative_point()
        layer["service_type"] = service_type
        layer["service_group"] = SERVICE_GROUPS.get(service_type, "прочее")
        layer["service_group_slug"] = layer["service_group"].map(GROUP_SLUGS).fillna("other")
        layer["service_sphere"] = layer["service_group"].map(
            lambda g: "social" if g in SOCIAL_GROUPS else "consumer" if g in CONSUMER_GROUPS else "other"
        )
        layer["service_label"] = layer.apply(_service_name, axis=1)
        layer["service_label"] = layer["service_label"].replace("", service_type)
        layer["capacity"] = pd.to_numeric(layer.get("capacity"), errors="coerce")
        if "service_id" not in layer.columns:
            layer["service_id"] = [f"{service_type}_{i + 1}" for i in range(len(layer))]
        layer["service_id"] = (
            scenario_key + ":" + service_type + ":" + layer["service_id"].astype(str)
        )
        frames.append(
            layer[
                [
                    "service_id",
                    "service_type",
                    "service_group",
                    "service_group_slug",
                    "service_sphere",
                    "service_label",
                    "capacity",
                    "geometry",
                ]
            ].copy()
        )
    if not frames:
        raise FileNotFoundError(f"Нет сервисных слоёв: {services_dir}")
    services = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=WORK_CRS)
    services = services.sort_values(["service_group_slug", "service_type", "service_id"]).reset_index(drop=True)
    return services


def block_crosswalk(base: gpd.GeoDataFrame, mp: gpd.GeoDataFrame) -> pd.DataFrame:
    left = base[["block_id", "source_fid", "area_m2", "geometry"]].rename(
        columns={"block_id": "baseline_block_id", "source_fid": "baseline_source_fid", "area_m2": "baseline_area_m2"}
    )
    right = mp[["block_id", "source_fid", "area_m2", "geometry"]].rename(
        columns={"block_id": "mp_block_id", "source_fid": "mp_source_fid", "area_m2": "mp_area_m2"}
    )
    inter = gpd.overlay(left, right, how="intersection", keep_geom_type=True)
    if inter.empty:
        return pd.DataFrame(
            columns=[
                "baseline_block_id",
                "mp_block_id",
                "baseline_source_fid",
                "mp_source_fid",
                "overlap_m2",
                "baseline_area_m2",
                "mp_area_m2",
                "overlap_share_baseline",
                "overlap_share_mp",
            ]
        )
    inter["overlap_m2"] = inter.area
    inter = inter.sort_values(["baseline_block_id", "overlap_m2"], ascending=[True, False])
    inter = inter.drop_duplicates("baseline_block_id", keep="first").copy()
    inter["overlap_share_baseline"] = inter["overlap_m2"] / inter["baseline_area_m2"]
    inter["overlap_share_mp"] = inter["overlap_m2"] / inter["mp_area_m2"]
    return inter[
        [
            "baseline_block_id",
            "mp_block_id",
            "baseline_source_fid",
            "mp_source_fid",
            "overlap_m2",
            "baseline_area_m2",
            "mp_area_m2",
            "overlap_share_baseline",
            "overlap_share_mp",
        ]
    ].reset_index(drop=True)


def scenario_summary(
    key: str,
    label: str,
    blocks: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    services: gpd.GeoDataFrame,
) -> dict:
    residential = buildings[(buildings["is_living"]) & (buildings["population"] > 0)]
    return {
        "key": key,
        "label": label,
        "blocks": int(len(blocks)),
        "blocks_area_km2": round(float(blocks["area_m2"].sum() / 1_000_000), 2),
        "buildings": int(len(buildings)),
        "residential_buildings": int(len(residential)),
        "population": round(float(residential["population"].sum()), 0),
        "services": int(len(services)),
        "service_types": int(services["service_type"].nunique()),
        "service_groups": services.groupby("service_group_slug").size().sort_values(ascending=False).to_dict(),
        "coverage_groups": COVERAGE_GROUPS,
        "key_service_types": KEY_SERVICE_TYPES,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    loaded = {}
    for key, cfg in SCENARIOS.items():
        print(f"\n=== {key}: {cfg['label']} ===")
        root = cfg["root"]
        blocks = load_blocks(root / "blocks.geojson")
        buildings = load_buildings(root / "building.geojson")
        buildings = attach_blocks(buildings, blocks)
        services = load_services(cfg["services"], key)

        scenario_dir = OUT / key
        scenario_dir.mkdir(parents=True, exist_ok=True)

        blocks_out = clean_columns(blocks.reset_index(drop=True))
        blocks_out.to_crs(4326).to_file(scenario_dir / "blocks.geojson", driver="GeoJSON", engine="pyogrio")
        centroids = blocks_out[["block_id", "source_fid", "geometry"]].copy()
        centroids["geometry"] = centroids.geometry.representative_point()
        centroids.to_crs(4326).to_file(
            scenario_dir / "blocks_centroids.geojson", driver="GeoJSON", engine="pyogrio"
        )

        buildings_out = clean_columns(buildings.reset_index(drop=True))
        buildings_out.to_crs(4326).to_file(
            scenario_dir / "buildings.geojson", driver="GeoJSON", engine="pyogrio"
        )
        residential = buildings_out[buildings_out["is_living"] & (buildings_out["population"] > 0)].copy()
        residential.to_crs(4326).to_file(
            scenario_dir / "residential_buildings.geojson", driver="GeoJSON", engine="pyogrio"
        )
        residential.drop(columns="geometry").to_csv(
            scenario_dir / "residential_buildings.csv", index=False, encoding="utf-8-sig"
        )

        services_out = clean_columns(services)
        services_out.to_crs(4326).to_file(
            scenario_dir / "services.geojson", driver="GeoJSON", engine="pyogrio"
        )
        for slug in COVERAGE_GROUPS:
            group = services_out[services_out["service_group_slug"] == slug].copy()
            if group.empty:
                continue
            group.to_crs(4326).to_file(
                scenario_dir / f"services_{slug}.geojson", driver="GeoJSON", engine="pyogrio"
            )

        summary = scenario_summary(key, cfg["label"], blocks, buildings, services)
        summaries.append(summary)
        loaded[key] = (blocks, services)
        (scenario_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    crosswalk = block_crosswalk(loaded["baseline"][0], loaded["mp"][0])
    crosswalk.to_csv(OUT / "block_crosswalk.csv", index=False, encoding="utf-8-sig")
    print(f"\nCrosswalk: {len(crosswalk)} кварталов базового сценария сопоставлено")

    (OUT / "summary.json").write_text(
        json.dumps({"scenarios": summaries, "crosswalk_rows": int(len(crosswalk))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
