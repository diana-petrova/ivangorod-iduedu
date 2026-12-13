# -*- coding: utf-8 -*-
"""Сравнение базового сценария и предложения (проект межевания 13.12.26).

Создаёт:
  * таблицы индикаторов по режимам и группам сервисов;
  * пространственный crosswalk кварталов базового сценария ↔ предложения;
  * слой изменений доступности по кварталам предложения;
  * статические карты доступности;
  * сводку ObjectNat-покрытия и изохрон;
  * итоговый отчёт comparison.md.

Запуск:
    .\\\\.venv\\\\Scripts\\\\python.exe .\\\\src\\\\compare_scenarios.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
ACCESS = BASE / "output" / "accessibility"
DASH = BASE / "output" / "dashboard"
OBJECTNAT = BASE / "output" / "objectnat"
OUT = BASE / "output" / "comparison"
MAPS = OUT / "maps"
SCENARIOS = BASE / "data" / "processed" / "scenarios"
WORK_CRS = 32635

KEY_TYPES = [
    "school",
    "kindergarten",
    "polyclinic",
    "hospital",
    "pharmacy",
    "supermarket",
    "park",
    "bus_stop",
]
KEY_LABELS = {
    "school": "Школа",
    "kindergarten": "Детский сад",
    "polyclinic": "Поликлиника",
    "hospital": "Больница",
    "pharmacy": "Аптека",
    "supermarket": "Супермаркет",
    "park": "Парк",
    "bus_stop": "Остановка",
}
GROUPS = [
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
GROUP_LABELS = {
    "education": "Образование",
    "healthcare": "Здравоохранение",
    "social_sphere": "Социальная сфера",
    "culture": "Культура",
    "recreation": "Рекреация",
    "retail": "Торговля",
    "food": "Питание",
    "tourism": "Туризм",
    "household_services": "Бытовые услуги",
    "transport": "Транспорт",
    "infrastructure": "Инфраструктура",
    "industry": "Промышленность",
    "nature": "Природа",
    "special": "Специальные",
    "other": "Прочее",
}
MODES = {
    "walk": "Пешком",
    "intermodal_local_summer": "Пешком + 7/81, лето",
    "intermodal_local_plus_summer": "Пешком + 7/81 + 51/51А, лето",
    "intermodal_local_winter": "Пешком + 7, зима",
}
SCENARIO_LABELS = {
    "baseline": "Базовый сценарий",
    "mp": "Предложение",
}
KEY_SERVICE_FIELDS = [
    "school_share_15min",
    "kindergarten_share_15min",
    "polyclinic_share_15min",
    "hospital_share_15min",
    "pharmacy_share_15min",
    "supermarket_share_15min",
    "park_share_15min",
    "bus_stop_share_15min",
]
CHANGE_FIELDS = KEY_SERVICE_FIELDS + [
    "service_access_school_min",
    "service_access_polyclinic_min",
    "service_access_hospital_min",
    "service_access_supermarket_min",
    "service_access_park_min",
    "service_access_any_min",
]


def read_layer(path: Path, crs: int = WORK_CRS) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, engine="pyogrio")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(crs)


def weighted_share(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns:
        return None
    population = frame["population"].fillna(0)
    total = float(population.sum())
    if total == 0:
        return None
    return float((frame[column].fillna(0) * population).sum() / total)


def indicator_table(scenario: str, mode: str) -> pd.DataFrame:
    buildings = pd.read_csv(ACCESS / scenario / f"accessibility_blocks_{mode}.csv", encoding="utf-8-sig")
    blocks = pd.read_csv(ACCESS / scenario / f"block_service_access_{mode}.csv", encoding="utf-8-sig")
    services = gpd.read_file(SCENARIOS / scenario / "services.geojson", engine="pyogrio")
    rows = []
    for kind, items, label_map in (("service", KEY_TYPES, KEY_LABELS), ("group", GROUPS, GROUP_LABELS)):
        for item in items:
            share_col = f"{item}_share_15min"
            min_col = f"service_access_{item}_min"
            count_col = f"{item}_service_count_15min"
            rows.append(
                {
                    "kind": kind,
                    "indicator": item,
                    "label": label_map[item],
                    "share_15min": weighted_share(buildings, share_col),
                    "population_covered": float(
                        (buildings[share_col].fillna(0) * buildings["population"].fillna(0)).sum()
                    )
                    if share_col in buildings.columns
                    else None,
                    "median_nearest_min": float(blocks[min_col].median())
                    if min_col in blocks.columns
                    else None,
                    "share_blocks_15min": float((blocks[count_col] > 0).mean())
                    if count_col in blocks.columns
                    else None,
                    "objects": int((services["service_type"] == item).sum())
                    if kind == "service"
                    else int((services["service_group_slug"] == item).sum()),
                }
            )
    return pd.DataFrame(rows)


def compare_mode(mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = indicator_table("baseline", mode).rename(
        columns={
            "share_15min": "baseline_share_15min",
            "population_covered": "baseline_population_covered",
            "median_nearest_min": "baseline_median_nearest_min",
            "share_blocks_15min": "baseline_share_blocks_15min",
            "objects": "baseline_objects",
        }
    )
    mp = indicator_table("mp", mode).rename(
        columns={
            "share_15min": "mp_share_15min",
            "population_covered": "mp_population_covered",
            "median_nearest_min": "mp_median_nearest_min",
            "share_blocks_15min": "mp_share_blocks_15min",
            "objects": "mp_objects",
        }
    )
    out = base.merge(mp, on=["kind", "indicator", "label"], how="outer")
    out["delta_pp"] = (out["mp_share_15min"] - out["baseline_share_15min"]) * 100
    out["delta_median_min"] = out["mp_median_nearest_min"] - out["baseline_median_nearest_min"]
    out["mode"] = mode
    out["mode_label"] = MODES[mode]
    return out, out


def service_counts() -> pd.DataFrame:
    frames = []
    for scenario in ("baseline", "mp"):
        services = gpd.read_file(SCENARIOS / scenario / "services.geojson", engine="pyogrio")
        by_group = services.groupby(["service_group_slug", "service_group"]).size().rename("objects").reset_index()
        by_group["scenario"] = scenario
        frames.append(by_group)
    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(
        index=["service_group_slug", "service_group"],
        columns="scenario",
        values="objects",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    wide["delta"] = wide.get("mp", 0) - wide.get("baseline", 0)
    wide = wide.rename(columns={"service_group_slug": "group", "service_group": "label"})
    wide = wide.sort_values("mp", ascending=False)
    return wide


def crosswalk() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    base = read_layer(SCENARIOS / "baseline" / "blocks.geojson")
    mp = read_layer(SCENARIOS / "mp" / "blocks.geojson")
    base = base.reset_index(drop=True)
    mp = mp.reset_index(drop=True)
    base["baseline_block_id"] = base["block_id"].astype(int)
    mp["mp_block_id"] = mp["block_id"].astype(int)

    overlay = gpd.overlay(
        base[["baseline_block_id", "geometry"]],
        mp[["mp_block_id", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    overlay["overlap_area_m2"] = overlay.area
    overlay = overlay[overlay["overlap_area_m2"] > 1.0].copy()
    base_area = base.set_index("baseline_block_id").area
    mp_area = mp.set_index("mp_block_id").area
    overlay["share_baseline"] = overlay["overlap_area_m2"] / overlay["baseline_block_id"].map(base_area)
    overlay["share_mp"] = overlay["overlap_area_m2"] / overlay["mp_block_id"].map(mp_area)

    base_metrics = pd.read_csv(DASH / "baseline" / "blocks_metrics.csv", encoding="utf-8-sig")
    mp_metrics = pd.read_csv(DASH / "mp" / "blocks_metrics.csv", encoding="utf-8-sig")
    base_cols = ["block_id", "source_fid", "population"] + [c for c in CHANGE_FIELDS if c in base_metrics.columns]
    mp_cols = ["block_id", "source_fid", "population"] + [c for c in CHANGE_FIELDS if c in mp_metrics.columns]
    base_metrics = base_metrics[base_cols].rename(
        columns={c: f"baseline_{c}" for c in base_cols if c != "block_id"} | {"block_id": "baseline_block_id"}
    )
    mp_metrics = mp_metrics[mp_cols].rename(
        columns={c: f"mp_{c}" for c in mp_cols if c != "block_id"} | {"block_id": "mp_block_id"}
    )

    best_base = overlay.sort_values("overlap_area_m2").drop_duplicates("baseline_block_id", keep="last")
    best_mp = overlay.sort_values("overlap_area_m2").drop_duplicates("mp_block_id", keep="last")

    base_to_mp = best_base.merge(base_metrics, on="baseline_block_id", how="left")
    base_to_mp = base_to_mp.merge(
        mp_metrics.rename(columns={"block_id": "mp_block_id"}), on="mp_block_id", how="left"
    )
    mp_to_base = best_mp.merge(mp_metrics.rename(columns={"block_id": "mp_block_id"}), on="mp_block_id", how="left")
    mp_to_base = mp_to_base.merge(
        base_metrics.rename(columns={"block_id": "baseline_block_id"}), on="baseline_block_id", how="left"
    )

    for frame in (base_to_mp, mp_to_base):
        for field in KEY_SERVICE_FIELDS:
            target = f"delta_{field.replace('_share_15min', '')}_pp"
            if f"mp_{field}" in frame.columns and f"baseline_{field}" in frame.columns:
                frame[target] = (frame[f"mp_{field}"] - frame[f"baseline_{field}"]) * 100
        for field in ("service_access_school_min", "service_access_polyclinic_min", "service_access_hospital_min"):
            target = f"delta_{field.replace('service_access_', '').replace('_min', '')}_min"
            if f"mp_{field}" in frame.columns and f"baseline_{field}" in frame.columns:
                frame[target] = frame[f"mp_{field}"] - frame[f"baseline_{field}"]

    changes = mp.merge(mp_metrics.rename(columns={"block_id": "mp_block_id"}), on="mp_block_id", how="left")
    changes = changes.merge(
        best_base.merge(
            base_metrics.rename(columns={"block_id": "baseline_block_id"}),
            on="baseline_block_id",
            how="left",
        )[
            [
                "mp_block_id",
                "overlap_area_m2",
                "share_mp",
                *[c for c in base_metrics.columns if c.startswith("baseline_")],
            ]
        ],
        on="mp_block_id",
        how="left",
    )
    for field in KEY_SERVICE_FIELDS:
        target = f"delta_{field.replace('_share_15min', '')}_pp"
        if f"mp_{field}" in changes.columns and f"baseline_{field}" in changes.columns:
            changes[target] = (changes[f"mp_{field}"] - changes[f"baseline_{field}"]) * 100
    for field in ("service_access_school_min", "service_access_polyclinic_min", "service_access_hospital_min"):
        target = f"delta_{field.replace('service_access_', '').replace('_min', '')}_min"
        if f"mp_{field}" in changes.columns and f"baseline_{field}" in changes.columns:
            changes[target] = changes[f"mp_{field}"] - changes[f"baseline_{field}"]

    return base_to_mp, mp_to_base, overlay, changes


def objectnat_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    coverage_rows = []
    for scenario in ("baseline", "mp"):
        for mode in ("walk", "intermodal_local_summer"):
            path = OBJECTNAT / scenario / mode / "coverage_summary.csv"
            if not path.exists():
                continue
            table = pd.read_csv(path, encoding="utf-8-sig")
            table["scenario"] = scenario
            table["mode"] = mode
            coverage_rows.append(table)
    coverage = pd.concat(coverage_rows, ignore_index=True) if coverage_rows else pd.DataFrame()
    if not coverage.empty:
        wide = coverage.pivot_table(
            index=["group", "label", "mode"],
            columns="scenario",
            values="area_km2",
            aggfunc="sum",
        ).reset_index()
        for scenario in ("baseline", "mp"):
            if scenario not in wide.columns:
                wide[scenario] = np.nan
        wide["delta_km2"] = wide["mp"] - wide["baseline"]
        wide = wide.rename(columns={"baseline": "baseline_area_km2", "mp": "mp_area_km2"})
        wide = wide.sort_values(["mode", "group"])
    else:
        wide = pd.DataFrame()

    iso_rows = []
    for scenario in ("baseline", "mp"):
        boundary_path = (
            BASE
            / "data"
            / "raw"
            / ("ivangorod_export_2026-10-20" if scenario == "baseline" else "mp_2026-12-13")
            / ("Ивангородское городское поселение" if scenario == "baseline" else "Основа")
            / "boundary.geojson"
        )
        boundary = read_layer(boundary_path)
        boundary_area = float(boundary.area.sum() / 1_000_000)
        for mode in ("walk", "intermodal_local_summer"):
            path = OBJECTNAT / scenario / mode / "isochrones_15min_all_blocks.geojson"
            if path.exists():
                iso = read_layer(path)
                areas = iso.area / 1_000_000
                union = iso.geometry.union_all()
                iso_rows.append(
                    {
                        "scenario": scenario,
                        "mode": mode,
                        "cutoff_min": 15,
                        "origins": len(iso),
                        "mean_area_km2": float(areas.mean()),
                        "median_area_km2": float(areas.median()),
                        "union_area_km2": float(union.area / 1_000_000),
                        "share_boundary": float(union.area / 1_000_000 / boundary_area),
                        "set": "all_blocks",
                    }
                )
            key_path = OBJECTNAT / scenario / mode / "isochrones_key_blocks_10_15_20_30.geojson"
            if key_path.exists():
                key = read_layer(key_path)
                for cutoff, group in key.groupby("cutoff_min"):
                    areas = group.area / 1_000_000
                    union = group.geometry.union_all()
                    iso_rows.append(
                        {
                            "scenario": scenario,
                            "mode": mode,
                            "cutoff_min": int(cutoff),
                            "origins": len(group),
                            "mean_area_km2": float(areas.mean()),
                            "median_area_km2": float(areas.median()),
                            "union_area_km2": float(union.area / 1_000_000),
                            "share_boundary": float(union.area / 1_000_000 / boundary_area),
                            "set": "key_blocks",
                        }
                    )
    isochrones = pd.DataFrame(iso_rows)
    return wide, isochrones


def plot_metric(metric: str, label: str, filename: str, cmap: str = "RdYlGn", vmin: float = 0, vmax: float = 1):
    base = read_layer(DASH / "baseline" / "blocks_metrics.geojson", WORK_CRS)
    mp = read_layer(DASH / "mp" / "blocks_metrics.geojson", WORK_CRS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), constrained_layout=True)
    for ax, frame, title in (
        (axes[0], base, SCENARIO_LABELS["baseline"]),
        (axes[1], mp, SCENARIO_LABELS["mp"]),
    ):
        frame.plot(
            column=metric,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            linewidth=0.25,
            edgecolor="white",
            ax=ax,
            missing_kwds={"color": "#e5e5e5", "edgecolor": "white"},
        )
        ax.set_title(title, fontsize=13)
        ax.set_axis_off()
    sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label(label)
    fig.suptitle(f"{label}: 15 минут", fontsize=15)
    fig.savefig(MAPS / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_delta(metric: str, label: str, filename: str):
    changes = read_layer(OUT / "mp_block_changes_walk.geojson", WORK_CRS)
    if metric not in changes.columns:
        return
    values = changes[metric].dropna()
    if values.empty:
        return
    limit = max(abs(float(values.min())), abs(float(values.max())), 1.0)
    fig, ax = plt.subplots(figsize=(7.2, 7.2), constrained_layout=True)
    changes.plot(
        column=metric,
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        linewidth=0.25,
        edgecolor="white",
        ax=ax,
        missing_kwds={"color": "#e5e5e5", "edgecolor": "white"},
    )
    ax.set_title(f"Предложение минус базовый сценарий: {label}", fontsize=13)
    ax.set_axis_off()
    sm = ScalarMappable(norm=Normalize(vmin=-limit, vmax=limit), cmap="RdYlGn")
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(label)
    fig.savefig(MAPS / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def fmt_pct(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value * 100:.1f}%"


def fmt_pp(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.1f} п.п."


def fmt_min(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.1f}"


def write_report(
    walk: pd.DataFrame,
    groups: pd.DataFrame,
    all_modes: pd.DataFrame,
    counts: pd.DataFrame,
    cross: pd.DataFrame,
    changes: gpd.GeoDataFrame,
    coverage: pd.DataFrame,
    isochrones: pd.DataFrame,
    summaries: dict,
):
    lines = [
        "# Сравнение сценариев: базовый сценарий и предложение",
        "",
        f"Дата расчёта: **{date.today().isoformat()}**",
        "",
        "## Что сравнивается",
        "",
        "- **Базовый сценарий** — исходный набор Ивангорода (экспорт 2026-10-20).",
        "- **Предложение** — материалы проекта межевания 13.12.26 (данные от 2026-12-13).",
        "- Основной режим — пешком; дополнительно — пешком + местные автобусы 7/81 летом.",
        "- Порог основной таблицы — 15 минут; доли населения взвешены по населению жилых зданий.",
        "- Кварталы базового сценария и предложения сопоставлены пространственно: `block_id` не является общим ключом.",
        "- В файлах и коде сохранены технические имена `baseline` и `mp`; в отчёте используются человекочитаемые названия.",
        "",
        "## Как читать показатели",
        "",
        "- `*_share_15min` — доля населения квартала, для которой сервис доступен за 15 минут.",
        "- `service_access_*_min` — время до ближайшего сервиса, минут; меньше — лучше.",
        "- `Δ п.п.` — изменение доли в процентных пунктах: предложение минус базовый сценарий.",
        "- **Зона покрытия ObjectNat** — территория, с которой сервис доступен за 15 минут; строится от сервисов к кварталам.",
        "- **Изохрона 15 минут** — территория, достижимая из квартала за 15 минут; строится от кварталов к территории.",
        "- `provision_strong` / `provision_weak` — упрощённая обеспеченность школами: доступная ёмкость / оценка спроса (12% населения); не конкурентное распределение BlocksNet.",
        "",
        "## Ключевые сервисы, пешком",
        "",
        "| Сервис | Базовый сценарий | Предложение | Δ | Базовый, чел. | Предложение, чел. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    key_rows = walk[walk["kind"] == "service"].set_index("indicator")
    for key in KEY_TYPES:
        if key not in key_rows.index:
            continue
        row = key_rows.loc[key]
        lines.append(
            f"| {row['label']} | {fmt_pct(row['baseline_share_15min'])} | {fmt_pct(row['mp_share_15min'])} | "
            f"{fmt_pp(row['delta_pp'])} | {row['baseline_population_covered']:.0f} | {row['mp_population_covered']:.0f} |"
        )

    lines += [
        "",
        "## Группы сервисов, пешком",
        "",
        "| Группа | Базовый сценарий | Предложение | Δ |",
        "|---|---:|---:|---:|",
    ]
    group_rows = groups[groups["kind"] == "group"].set_index("indicator")
    for group in GROUPS:
        if group not in group_rows.index:
            continue
        row = group_rows.loc[group]
        lines.append(
            f"| {row['label']} | {fmt_pct(row['baseline_share_15min'])} | {fmt_pct(row['mp_share_15min'])} | "
            f"{fmt_pp(row['delta_pp'])} |"
        )

    lines += [
        "",
        "## Влияние общественного транспорта",
        "",
        "Доли населения в 15-минутной доступности; local — маршруты 7/81, local_plus — 7/81 + 51/51А.",
        "",
        "| Сервис | Пешком, базовый | Local, базовый | Local+, базовый | Пешком, предложение | Local, предложение | Local+, предложение |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    pivot = all_modes[all_modes["kind"] == "service"].pivot_table(
        index="indicator", columns="mode", values="baseline_share_15min", aggfunc="first"
    )
    pivot_mp = all_modes[all_modes["kind"] == "service"].pivot_table(
        index="indicator", columns="mode", values="mp_share_15min", aggfunc="first"
    )
    for key in KEY_TYPES:
        if key not in pivot.index:
            continue
        row = [KEY_LABELS[key]]
        for mode in ("walk", "intermodal_local_summer", "intermodal_local_plus_summer"):
            row.append(fmt_pct(pivot.loc[key].get(mode)))
        for mode in ("walk", "intermodal_local_summer", "intermodal_local_plus_summer"):
            row.append(fmt_pct(pivot_mp.loc[key].get(mode)))
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## ObjectNat: покрытие сервисов за 15 минут",
        "",
        "Площадь объединённой зоны покрытия, км².",
        "",
        "| Режим | Группа | Базовый сценарий | Предложение | Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    if not coverage.empty:
        for _, row in coverage.sort_values(["mode", "group"]).iterrows():
            lines.append(
                f"| {MODES.get(row['mode'], row['mode'])} | {row['label']} | {row['baseline_area_km2']:.2f} | "
                f"{row['mp_area_km2']:.2f} | {row['delta_km2']:+.2f} |"
            )
    lines += [
        "",
        "## Изохроны ObjectNat",
        "",
        "| Сценарий | Режим | Набор | Порог | Origins | Средняя площадь, км² | Объединение, км² |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    if not isochrones.empty:
        for _, row in isochrones.sort_values(["scenario", "mode", "set", "cutoff_min"]).iterrows():
            lines.append(
                f"| {SCENARIO_LABELS.get(row['scenario'], row['scenario'])} | {MODES.get(row['mode'], row['mode'])} | {row['set']} | "
                f"{int(row['cutoff_min'])} мин | {int(row['origins'])} | {row['mean_area_km2']:.2f} | "
                f"{row['union_area_km2']:.2f} |"
            )

    lines += [
        "",
        "## Изменения по кварталам",
        "",
        "Пространственный crosswalk: для каждого квартала предложения взят квартал базового сценария с максимальным пересечением. "
        "Положительные Δ — улучшение доступности в предложении, отрицательные — ухудшение. "
        f"Сопоставлено {cross['baseline_block_id'].nunique()} кварталов базового сценария; "
        "кварталы без пересечения исключены из попарных Δ. Новые кварталы предложения без аналога "
        "в базовом сценарии не попадают в попарные Δ, но входят в общие доли населения.",
        "",
    ]
    for field, label in (
        ("delta_school_pp", "Школа"),
        ("delta_polyclinic_pp", "Поликлиника"),
        ("delta_hospital_pp", "Больница"),
        ("delta_supermarket_pp", "Супермаркет"),
        ("delta_park_pp", "Парк"),
    ):
        if field not in changes.columns:
            continue
        valid = changes.dropna(subset=[field])
        valid = valid[valid[field].abs() > 0.05]
        lines.append(f"**{label}**")
        lines.append("")
        if valid.empty:
            lines.append("Значимых изменений по кварталам не выявлено.")
            lines.append("")
            continue
        top_up = valid[valid[field] > 0].nlargest(3, field)[["mp_block_id", "baseline_block_id", field]]
        top_down = valid[valid[field] < 0].nsmallest(3, field)[["mp_block_id", "baseline_block_id", field]]
        lines.append("| Направление | Квартал предложения | Квартал базового сценария | Δ |")
        lines.append("|---|---:|---:|---:|")
        for direction, subset in (("рост", top_up), ("снижение", top_down)):
            if subset.empty:
                lines.append(f"| {direction} | — | — | — |")
                continue
            for _, row in subset.iterrows():
                lines.append(
                    f"| {direction} | {int(row['mp_block_id'])} | {int(row['baseline_block_id'])} | "
                    f"{row[field]:+.1f} п.п. |"
                )
        lines.append("")

    lines += [
        "## Число сервисов по группам",
        "",
        "| Группа | Базовый сценарий | Предложение | Δ |",
        "|---|---:|---:|---:|",
    ]
    for _, row in counts.iterrows():
        lines.append(f"| {row['label']} | {int(row['baseline'])} | {int(row['mp'])} | {int(row['delta']):+d} |")

    lines += [
        "",
        "## Важное ограничение: население предложения",
        "",
        f"Население базового сценария — **{summaries['baseline']['population']:.0f}** чел., предложения — "
        f"**{summaries['mp']['population']:.0f}** чел. При этом население в границах — около 9,5 тыс. чел. "
        "Сумма `population_rosstat` в исходных данных предложения аномально велика. Мы **не нормализовали** население "
        "молча: доли доступности считаются по населению сценария, а абсолютные значения покрытого населения "
        "для предложения несопоставимы с базовым сценарием. Для сравнения используйте проценты и Δ в п.п.",
        "",
        "## Ограничения расчёта",
        "",
        "- Маршруты 7/81 — основная сеть; 51/51А — отдельный слой; 842 и электричка — только внешние.",
        "- Время ОТ — по расписанию GTFS; расстояние ОТ приблизительное из-за схематичных `shapes.txt`.",
        "- Автомобильный граф используется для матриц кварталов, но не для изохрон сервисов.",
        "- Обеспеченность школами/детсадами — упрощённая оценка по ёмкости в 15-минутной доступности, "
        "не конкурентное распределение BlocksNet.",
        "- ObjectNat-покрытие — 15 минут, геометрия `ways`, буфер 5 м, подход к сети до 150 м.",
        "",
        "## Файлы",
        "",
        "- `comparison_walk.csv`, `comparison_intermodal_local_summer.csv` — полные таблицы индикаторов.",
        "- `comparison_all_modes.csv` — сравнение по режимам.",
        "- `summary.json` — машиночитаемая сводка ключевых результатов.",
        "- `service_counts.csv` — число сервисов по группам.",
        "- `block_crosswalk_long.csv`, `baseline_to_mp.csv`, `mp_to_baseline.csv` — crosswalk кварталов.",
        "- `mp_block_changes_walk.geojson` — кварталы предложения с Δ доступности.",
        "- `objectnat_coverage_comparison.csv`, `objectnat_isochrones_summary.csv` — ObjectNat.",
        "- `maps/` — статические карты.",
        "",
    ]
    (OUT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    summaries = {
        scenario: json.loads((DASH / scenario / "summary.json").read_text(encoding="utf-8"))
        for scenario in ("baseline", "mp")
    }

    all_mode_frames = []
    for mode in MODES:
        comparison, _ = compare_mode(mode)
        comparison.to_csv(OUT / f"comparison_{mode}.csv", index=False, encoding="utf-8-sig")
        all_mode_frames.append(comparison)
    all_modes = pd.concat(all_mode_frames, ignore_index=True)
    all_modes.to_csv(OUT / "comparison_all_modes.csv", index=False, encoding="utf-8-sig")

    walk = all_modes[all_modes["mode"] == "walk"].copy()
    groups = walk[walk["kind"] == "group"].copy()
    counts = service_counts()
    counts.to_csv(OUT / "service_counts.csv", index=False, encoding="utf-8-sig")

    base_to_mp, mp_to_base, overlay, changes = crosswalk()
    base_to_mp.drop(columns=["geometry"], errors="ignore").to_csv(
        OUT / "baseline_to_mp.csv", index=False, encoding="utf-8-sig"
    )
    mp_to_base.drop(columns=["geometry"], errors="ignore").to_csv(
        OUT / "mp_to_baseline.csv", index=False, encoding="utf-8-sig"
    )
    overlay.drop(columns=["geometry"]).to_csv(OUT / "block_crosswalk_long.csv", index=False, encoding="utf-8-sig")
    changes.to_crs(4326).to_file(OUT / "mp_block_changes_walk.geojson", driver="GeoJSON", engine="pyogrio")

    coverage, isochrones = objectnat_tables()
    coverage.to_csv(OUT / "objectnat_coverage_comparison.csv", index=False, encoding="utf-8-sig")
    isochrones.to_csv(OUT / "objectnat_isochrones_summary.csv", index=False, encoding="utf-8-sig")

    for key in KEY_TYPES:
        plot_metric(f"{key}_share_15min", KEY_LABELS[key], f"{key}_share_15min.png")
    plot_metric("service_access_any_min", "Ближайший любой сервис, мин", "any_service_access_min.png", cmap="RdYlGn_r", vmin=0, vmax=30)
    for key in ("school", "polyclinic", "hospital", "supermarket", "park"):
        plot_delta(f"delta_{key}_pp", f"{KEY_LABELS[key]}, Δ п.п.", f"delta_{key}.png")

    write_report(walk, groups, all_modes, counts, base_to_mp, changes, coverage, isochrones, summaries)
    payload = {
        "generated": date.today().isoformat(),
        "baseline": summaries["baseline"],
        "mp": summaries["mp"],
        "key_services_walk": walk[walk["kind"] == "service"][
            [
                "indicator",
                "label",
                "baseline_share_15min",
                "mp_share_15min",
                "delta_pp",
                "baseline_population_covered",
                "mp_population_covered",
            ]
        ].to_dict(orient="records"),
        "matched_baseline_blocks": int(base_to_mp["baseline_block_id"].nunique()),
        "matched_mp_blocks": int(mp_to_base["mp_block_id"].nunique()),
    }
    (OUT / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"Готово: {OUT / 'comparison.md'}")
    print(f"Карты: {MAPS}")


if __name__ == "__main__":
    main()
