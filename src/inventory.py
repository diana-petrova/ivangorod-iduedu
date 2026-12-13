# -*- coding: utf-8 -*-
"""Инвентаризация архива с геоданными по Ивангороду.

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\inventory.py

Скрипт:
1. Безопасно распаковывает zip в data/raw/<имя архива> (если ещё не распакован).
2. Читает все GeoJSON/GPKG-слои.
3. Считает количество объектов, CRS, типы геометрии, атрибуты, площадь/длину.
4. Пишет output/01_inventory.json и output/01_inventory.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = BASE / "inbox" / "ivangorod_export_2026-10-20.zip"
DEFAULT_RAW = BASE / "data" / "raw"
DEFAULT_OUT = BASE / "output"
UTM = 32635  # UTM 35N, метры; подходит для Ивангорода


def safe_extract(zip_path: Path, dest: Path) -> Path:
    """Распаковывает zip без выхода за пределы dest."""
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Небезопасный путь в архиве: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                out.write(src.read())
    return dest


def detect_role(rel: Path) -> str:
    """Определяет роль слоя по имени файла/папки."""
    stem = rel.stem.casefold()
    parent = rel.parent.name.casefold()
    if "предложение" in parent or "proposal" in parent:
        return "proposal"
    if "сервис" in parent or "service" in parent:
        return "service"
    if stem in {"boundary", "boundaries", "граница", "границы"} or stem.startswith("граница"):
        return "boundary"
    if stem in {"building", "buildings", "здание", "здания"} or stem.startswith("здани"):
        return "building"
    if stem in {"blocks", "block", "квартал", "кварталы"}:
        return "blocks"
    if stem in {"roads", "road", "дороги", "дорога"} or stem.startswith("дорог"):
        return "roads"
    if stem in {"water", "waterbody", "водоем", "водоёмы"} or "water" in stem or "вод" in stem:
        return "water"
    if stem in {"river", "rivers", "река", "реки"}:
        return "river"
    if "railway" in stem or "железн" in stem:
        return "railways"
    if "landuse" in stem or "землепользован" in stem:
        return "landuse"
    return "other"


def geom_types(gdf: gpd.GeoDataFrame) -> list[str]:
    if "geometry" not in gdf.columns or len(gdf) == 0:
        return []
    return sorted(str(x) for x in gdf.geom_type.dropna().unique())


def bounds_list(gdf: gpd.GeoDataFrame) -> list[float] | None:
    if len(gdf) == 0 or gdf.geometry.isna().all():
        return None
    try:
        return [round(float(x), 6) for x in gdf.total_bounds]
    except Exception:
        return None


def numeric_sum(gdf: gpd.GeoDataFrame, column: str) -> float:
    if column not in gdf.columns:
        return 0.0
    return float(pd.to_numeric(gdf[column], errors="coerce").fillna(0).sum())


def metric(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        return gdf
    return gdf.to_crs(UTM)


def area_km2(gdf: gpd.GeoDataFrame) -> float:
    if len(gdf) == 0:
        return 0.0
    return float(metric(gdf).area.sum() / 1_000_000)


def length_km(gdf: gpd.GeoDataFrame) -> float:
    if len(gdf) == 0:
        return 0.0
    return float(metric(gdf).length.sum() / 1000)


def layer_record(path: Path, root: Path, layer_name: str | None = None) -> dict:
    rel = path.relative_to(root)
    rec = {
        "file": str(rel),
        "stem": path.stem,
        "suffix": path.suffix.lower(),
        "layer": layer_name,
        "role": detect_role(rel),
    }
    try:
        gdf = gpd.read_file(path, layer=layer_name, engine="pyogrio")
    except Exception as exc:  # noqa: BLE001 - нужен отчёт, а не падение
        rec.update({"error": f"{type(exc).__name__}: {exc}"})
        return rec

    rec.update(
        {
            "features": int(len(gdf)),
            "crs": str(gdf.crs) if gdf.crs else None,
            "geometry_types": geom_types(gdf),
            "bounds": bounds_list(gdf),
            "columns": [str(c) for c in gdf.columns],
            "dtypes": {str(c): str(gdf[c].dtype) for c in gdf.columns},
            "null_counts": {str(c): int(gdf[c].isna().sum()) for c in gdf.columns},
            "invalid_geometries": int((~gdf.geometry.is_valid).sum()) if "geometry" in gdf else 0,
            "empty_geometries": int(gdf.geometry.is_empty.sum()) if "geometry" in gdf else 0,
        }
    )
    if len(gdf):
        rec["sample"] = {
            str(c): str(gdf.iloc[0][c])[:120]
            for c in gdf.columns
            if c != "geometry"
        }
    return rec


def collect_layers(root: Path) -> list[dict]:
    layers: list[dict] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".geojson":
            layers.append(layer_record(path, root))
        elif suffix == ".gpkg":
            try:
                import pyogrio

                for name, _geom in pyogrio.list_layers(path):
                    layers.append(layer_record(path, root, str(name)))
            except Exception as exc:  # noqa: BLE001
                layers.append(
                    {
                        "file": str(path.relative_to(root)),
                        "stem": path.stem,
                        "suffix": suffix,
                        "layer": None,
                        "role": detect_role(path.relative_to(root)),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return layers


def pick(layers: list[dict], role: str, *, root_only: bool = False) -> dict | None:
    candidates = [
        x
        for x in layers
        if x.get("role") == role
        and "error" not in x
        and (not root_only or len(Path(x["file"]).parts) == 1)
    ]
    return candidates[0] if candidates else None


def read_layer(rec: dict, root: Path) -> gpd.GeoDataFrame | None:
    if "error" in rec:
        return None
    try:
        gdf = gpd.read_file(root / rec["file"], layer=rec.get("layer"), engine="pyogrio")
        return gdf
    except Exception:
        return None


def build_inventory(root: Path, source: Path) -> dict:
    layers = collect_layers(root)
    ok = [x for x in layers if "error" not in x]
    errors = [x for x in layers if "error" in x]

    roles = Counter(x["role"] for x in ok)
    crs_counts = Counter(x.get("crs") for x in ok)

    # Граница
    boundary_rec = pick(layers, "boundary")
    boundary = read_layer(boundary_rec, root) if boundary_rec else None
    boundary_area = area_km2(boundary) if boundary is not None else None
    boundary_population = None
    if boundary is not None:
        for col in ("population", "население", "pop"):
            if col in boundary.columns:
                boundary_population = numeric_sum(boundary, col)
                break
    boundary_union = unary_union(metric(boundary).geometry) if boundary is not None and len(boundary) else None

    # Здания
    building_rec = pick(layers, "building")
    buildings = read_layer(building_rec, root) if building_rec else None
    building_stats = {}
    if buildings is not None:
        building_stats = {
            "features": int(len(buildings)),
            "population_sum": round(numeric_sum(buildings, "population"), 1),
            "living_area_sum": round(numeric_sum(buildings, "living_area"), 1),
            "footprint_area_sum": round(numeric_sum(buildings, "footprint_area"), 1),
            "build_floor_area_sum": round(numeric_sum(buildings, "build_floor_area"), 1),
            "is_living_sum": round(numeric_sum(buildings, "Is_living"), 1),
            "floors_non_null": int(buildings["number_of_floors"].notna().sum())
            if "number_of_floors" in buildings.columns
            else 0,
            "floors_min": float(pd.to_numeric(buildings.get("number_of_floors"), errors="coerce").min())
            if "number_of_floors" in buildings.columns
            else None,
            "floors_median": float(pd.to_numeric(buildings.get("number_of_floors"), errors="coerce").median())
            if "number_of_floors" in buildings.columns
            else None,
            "floors_max": float(pd.to_numeric(buildings.get("number_of_floors"), errors="coerce").max())
            if "number_of_floors" in buildings.columns
            else None,
        }

    # Кварталы
    blocks_rec = pick(layers, "blocks")
    blocks = read_layer(blocks_rec, root) if blocks_rec else None
    block_stats = {}
    if blocks is not None:
        block_stats = {
            "features": int(len(blocks)),
            "area_km2": round(area_km2(blocks), 4),
            "fid_present": "FID" in blocks.columns,
            "fid_unique": int(blocks["FID"].nunique(dropna=True)) if "FID" in blocks.columns else None,
        }
        if boundary_union is not None and len(blocks):
            try:
                blocks_union = unary_union(metric(blocks).geometry)
                inter = blocks_union.intersection(boundary_union).area
                block_stats["coverage_of_boundary_pct"] = round(inter / boundary_union.area * 100, 1)
            except Exception:
                block_stats["coverage_of_boundary_pct"] = None

    # Дороги
    roads_rec = pick(layers, "roads")
    roads = read_layer(roads_rec, root) if roads_rec else None
    road_stats = {}
    if roads is not None:
        road_stats = {
            "features": int(len(roads)),
            "length_km": round(length_km(roads), 2),
            "classes": {},
            "columns": [str(c) for c in roads.columns],
        }
        class_col = "highway_type" if "highway_type" in roads.columns else "highway" if "highway" in roads.columns else None
        if class_col:
            road_stats["classes"] = {
                str(k): int(v) for k, v in roads[class_col].value_counts(dropna=False).items()
            }
        if boundary_union is not None and len(roads):
            try:
                roads_m = metric(roads)
                inter = roads_m.geometry.intersection(boundary_union)
                road_stats["length_km_within_boundary"] = round(float(inter.length.sum() / 1000), 2)
            except Exception:
                road_stats["length_km_within_boundary"] = None

    # Сервисы и предложения
    def group_stats(group_role: str) -> dict:
        recs = [x for x in ok if x["role"] == group_role]
        items = []
        total = 0
        for rec in recs:
            gdf = read_layer(rec, root)
            if gdf is None:
                continue
            cap = None
            if "capacity" in gdf.columns:
                cap_values = pd.to_numeric(gdf["capacity"], errors="coerce")
                cap = float(cap_values.sum()) if cap_values.notna().any() else None
            items.append(
                {
                    "layer": rec["file"],
                    "features": int(len(gdf)),
                    "capacity_sum": round(cap, 1) if cap is not None else None,
                    "service_names": sorted(
                        str(x) for x in gdf["service_name"].dropna().unique()[:8]
                    )
                    if "service_name" in gdf.columns
                    else [],
                }
            )
            total += len(gdf)
        items.sort(key=lambda x: (-x["features"], x["layer"]))
        return {"layers": len(items), "features": total, "items": items}

    services = group_stats("service")
    proposals = group_stats("proposal")

    # Землепользование
    landuse_rec = pick(layers, "landuse")
    landuse = read_layer(landuse_rec, root) if landuse_rec else None
    landuse_stats = {}
    if landuse is not None:
        landuse_stats = {"features": int(len(landuse)), "area_km2": round(area_km2(landuse), 4)}
        function_col = next(
            (c for c in ("function", "landuse", "functional_zone", "CLASSID") if c in landuse.columns),
            None,
        )
        if function_col:
            tmp = metric(landuse).copy()
            tmp["_area_km2"] = tmp.area / 1_000_000
            grp = tmp.groupby(function_col, dropna=False)["_area_km2"].sum().sort_values(ascending=False)
            landuse_stats["by_function_km2"] = {
                str(k): round(float(v), 4) for k, v in grp.head(15).items()
            }

    # Вода, реки, железные дороги
    water_rec = pick(layers, "water")
    river_rec = pick(layers, "river")
    rail_rec = pick(layers, "railways")
    water = read_layer(water_rec, root) if water_rec else None
    river = read_layer(river_rec, root) if river_rec else None
    rail = read_layer(rail_rec, root) if rail_rec else None
    water_stats = {
        "water_features": int(len(water)) if water is not None else 0,
        "water_area_km2": round(area_km2(water), 4) if water is not None else 0.0,
        "river_features": int(len(river)) if river is not None else 0,
        "river_area_km2": round(area_km2(river), 4) if river is not None else 0.0,
        "railway_features": int(len(rail)) if rail is not None else 0,
        "railway_length_km": round(length_km(rail), 2) if rail is not None else 0.0,
    }

    return {
        "source": str(source),
        "extracted_to": str(root),
        "layer_count": len(ok),
        "error_count": len(errors),
        "roles": dict(roles),
        "crs_counts": {str(k): int(v) for k, v in crs_counts.items()},
        "boundary": {
            "layer": boundary_rec["file"] if boundary_rec else None,
            "features": int(len(boundary)) if boundary is not None else 0,
            "area_km2": round(boundary_area, 2) if boundary_area is not None else None,
            "population": boundary_population,
            "columns": [str(c) for c in boundary.columns] if boundary is not None else [],
        },
        "buildings": building_stats,
        "blocks": block_stats,
        "roads": road_stats,
        "services": services,
        "proposals": proposals,
        "landuse": landuse_stats,
        "water_rail": water_stats,
        "layers": ok,
        "errors": errors,
    }


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        text = f"{value:.{digits}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        if "." not in text:
            return f"{int(value):,}".replace(",", " ")
        return text
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return str(value)


def render_markdown(inv: dict) -> str:
    lines: list[str] = []
    lines.append("# Инвентаризация данных по Ивангороду")
    lines.append("")
    lines.append(f"- Архив: `{inv['source']}`")
    lines.append(f"- Распаковано в: `{inv['extracted_to']}`")
    lines.append(f"- Слоёв прочитано: **{inv['layer_count']}**, ошибок: **{inv['error_count']}**")
    lines.append(f"- Роли слоёв: {inv['roles']}")
    lines.append("")

    b = inv["boundary"]
    lines.append("## 1. Граница")
    lines.append("")
    lines.append(f"- Слой: `{b['layer']}`")
    lines.append(f"- Площадь: **{fmt(b['area_km2'])} км²**")
    lines.append(f"- Население в атрибутах: **{fmt(b['population'], 0)} чел.**")
    lines.append("")

    bld = inv["buildings"]
    lines.append("## 2. Здания и население")
    lines.append("")
    if bld:
        lines.append(f"- Зданий: **{bld['features']}**")
        lines.append(f"- Суммарное население: **{fmt(bld['population_sum'], 0)} чел.**")
        lines.append(f"- Жилая площадь: **{fmt(bld['living_area_sum'], 0)} м²**")
        lines.append(f"- Площадь застройки: **{fmt(bld['footprint_area_sum'], 0)} м²**")
        lines.append(
            f"- Этажность: min {fmt(bld['floors_min'])}, медиана {fmt(bld['floors_median'])}, "
            f"max {fmt(bld['floors_max'])}; заполнено у {bld['floors_non_null']} из {bld['features']}"
        )
    else:
        lines.append("- Слой зданий не найден.")
    lines.append("")

    bl = inv["blocks"]
    lines.append("## 3. Кварталы")
    lines.append("")
    if bl:
        lines.append(f"- Кварталов: **{bl['features']}**")
        lines.append(f"- Площадь: **{fmt(bl['area_km2'], 3)} км²**")
        if bl.get("coverage_of_boundary_pct") is not None:
            lines.append(f"- Покрытие границы: **{fmt(bl['coverage_of_boundary_pct'], 1)}%**")
        if bl.get("fid_unique") is not None:
            lines.append(f"- Уникальных FID: **{bl['fid_unique']}** (из {bl['features']})")
    else:
        lines.append("- Слой кварталов не найден.")
    lines.append("")

    r = inv["roads"]
    lines.append("## 4. Дороги")
    lines.append("")
    if r:
        lines.append(f"- Сегментов: **{r['features']}**")
        lines.append(f"- Общая длина: **{fmt(r['length_km'])} км**")
        if r.get("length_km_within_boundary") is not None:
            lines.append(f"- В границе: **{fmt(r['length_km_within_boundary'])} км**")
        if r.get("classes"):
            lines.append(f"- Классы: {r['classes']}")
        lines.append(f"- Атрибуты: {', '.join(f'`{c}`' for c in r['columns'])}")
    else:
        lines.append("- Слой дорог не найден.")
    lines.append("")

    s = inv["services"]
    lines.append("## 5. Сервисы")
    lines.append("")
    lines.append(f"- Слоёв: **{s['layers']}**, объектов: **{s['features']}**")
    lines.append("")
    lines.append("| Слой | Объектов | Сумма capacity | Названия |")
    lines.append("|---|---:|---:|---|")
    for item in s["items"][:40]:
        lines.append(
            f"| `{item['layer']}` | {item['features']} | {fmt(item['capacity_sum'], 0)} | "
            f"{', '.join(item['service_names'])} |"
        )
    lines.append("")

    p = inv["proposals"]
    lines.append("## 6. Слои «предложение»")
    lines.append("")
    lines.append(f"- Слоёв: **{p['layers']}**, объектов: **{p['features']}**")
    lines.append("")
    lines.append("| Слой | Объектов | Сумма capacity | Названия |")
    lines.append("|---|---:|---:|---|")
    for item in p["items"][:40]:
        lines.append(
            f"| `{item['layer']}` | {item['features']} | {fmt(item['capacity_sum'], 0)} | "
            f"{', '.join(item['service_names'])} |"
        )
    lines.append("")

    lu = inv["landuse"]
    lines.append("## 7. Землепользование")
    lines.append("")
    if lu:
        lines.append(f"- Полигонов: **{lu['features']}**, площадь **{fmt(lu['area_km2'], 3)} км²**")
        for name, value in lu.get("by_function_km2", {}).items():
            lines.append(f"  - {name}: {fmt(value, 3)} км²")
    else:
        lines.append("- Слой землепользования не найден.")
    lines.append("")

    wr = inv["water_rail"]
    lines.append("## 8. Вода и железные дороги")
    lines.append("")
    lines.append(
        f"- Вода: {wr['water_features']} объектов, {fmt(wr['water_area_km2'], 3)} км²; "
        f"реки: {wr['river_features']} объектов, {fmt(wr['river_area_km2'], 3)} км²"
    )
    lines.append(f"- Железные дороги: {wr['railway_features']} объектов, {fmt(wr['railway_length_km'])} км")
    lines.append("")

    lines.append("## 9. Все слои")
    lines.append("")
    lines.append("| Файл | Роль | Объектов | CRS | Геометрия | Колонок |")
    lines.append("|---|---|---:|---|---|---:|")
    for rec in sorted(inv["layers"], key=lambda x: (x["role"], x["file"])):
        lines.append(
            f"| `{rec['file']}` | {rec['role']} | {rec.get('features', '—')} | "
            f"{rec.get('crs') or '—'} | {', '.join(rec.get('geometry_types', []))} | "
            f"{len(rec.get('columns', []))} |"
        )
    lines.append("")

    if inv["errors"]:
        lines.append("## 10. Ошибки чтения")
        lines.append("")
        for rec in inv["errors"]:
            lines.append(f"- `{rec['file']}`: {rec['error']}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Инвентаризация геоданных по Ивангороду")
    parser.add_argument("--source", type=Path, default=DEFAULT_ZIP, help="zip-архив или папка с данными")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="папка для отчётов")
    parser.add_argument("--force", action="store_true", help="распаковать архив заново")
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.exists():
        raise SystemExit(f"Источник не найден: {source}")

    if source.is_dir():
        root = source
    else:
        root = DEFAULT_RAW / source.stem
        if args.force and root.exists():
            import shutil

            shutil.rmtree(root)
        if not root.exists():
            print(f"Распаковка: {source} -> {root}")
            safe_extract(source, root)

    print(f"Чтение слоёв из: {root}")
    inv = build_inventory(root, source)
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "01_inventory.json"
    md_path = args.out / "01_inventory.md"
    json_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(inv), encoding="utf-8")

    print(f"Готово: {json_path}")
    print(f"Готово: {md_path}")
    print(
        f"Слоёв: {inv['layer_count']}, ошибок: {inv['error_count']}; "
        f"зданий: {inv['buildings'].get('features', 0)}, "
        f"кварталов: {inv['blocks'].get('features', 0)}, "
        f"дорог: {inv['roads'].get('features', 0)}"
    )


if __name__ == "__main__":
    main()
