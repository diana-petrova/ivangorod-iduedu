# -*- coding: utf-8 -*-
"""Отчёт о достаточности данных для оценки доступности Ивангорода.

Скрипт читает output/01_inventory.json, при наличии — output/03_graph_summary.json
и output/03_graph_edges.geojson, а также кэш микроданных OSM
(output/02_osm_micro_gaps.json).

Запуск:
    .\\.venv\\Scripts\\python.exe .\\src\\gap_report.py
    .\\.venv\\Scripts\\python.exe .\\src\\gap_report.py --with-osm

Результаты:
    output/02_gap_report.md
    output/02_gap_report.json
    output/02_osm_micro_gaps.json  (только с --with-osm)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "ivangorod_export_2026-10-20" / "Ивангородское городское поселение"
OUT = BASE / "output"
INVENTORY = OUT / "01_inventory.json"
GRAPH_SUMMARY = OUT / "03_graph_summary.json"
GRAPH_EDGES = OUT / "03_graph_edges.geojson"
OSM_MICRO = OUT / "02_osm_micro_gaps.json"
BOUNDARY_PATH = RAW / "boundary.geojson"


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits: int = 0) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}".replace(",", " ")
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return str(value)


def service_by_stem(inv: dict) -> dict[str, dict]:
    result = {}
    for item in inv.get("services", {}).get("items", []):
        stem = Path(item["layer"]).stem
        result[stem] = item
    return result


def graph_composition() -> dict | None:
    if not GRAPH_EDGES.exists():
        return None
    edges = gpd.read_file(GRAPH_EDGES, engine="pyogrio")
    if edges.crs is None:
        return None
    metric = edges.to_crs(32635)
    metric["length_km"] = metric.length / 1000
    col = "highway" if "highway" in metric.columns else None
    if col is None:
        return {
            "total_km": round(float(metric["length_km"].sum()), 2),
            "by_type": {},
        }
    grouped = (
        metric.groupby(col, dropna=False)["length_km"]
        .agg(["count", "sum"])
        .sort_values("sum", ascending=False)
    )
    return {
        "total_km": round(float(metric["length_km"].sum()), 2),
        "by_type": {
            str(k): {"segments": int(v["count"]), "km": round(float(v["sum"]), 2)}
            for k, v in grouped.iterrows()
        },
    }


def collect_osm_micro() -> dict:
    """Разовая проверка микроданных OSM: переходы, входы, барьеры, тротуары."""
    from iduedu import get_osm_features

    boundary = gpd.read_file(BOUNDARY_PATH, engine="pyogrio").to_crs(4326)
    queries = {
        "crossings": ({"highway": "crossing"}, "Переходы (highway=crossing)"),
        "entrances": ({"entrance": True}, "Входы в здания (entrance=*)"),
        "barriers": ({"barrier": True}, "Барьеры (barrier=*)"),
        "sidewalks": ({"sidewalk": True}, "Линейные объекты с тегом sidewalk"),
    }
    result: dict = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "queries": {},
    }
    for key, (tags, label) in queries.items():
        gdf = get_osm_features(territory=boundary, tags=tags)
        item: dict = {"label": label, "features": int(len(gdf))}
        if len(gdf):
            item["geometry_types"] = {str(k): int(v) for k, v in gdf.geom_type.value_counts().items()}
            if "sidewalk" in gdf.columns:
                item["sidewalk_values"] = {
                    str(k): int(v) for k, v in gdf["sidewalk"].value_counts(dropna=False).head(10).items()
                }
            if gdf.geom_type.isin(["LineString", "MultiLineString"]).any():
                lines = gdf[gdf.geom_type.isin(["LineString", "MultiLineString"])].to_crs(32635)
                item["length_km"] = round(float(lines.length.sum() / 1000), 2)
        result["queries"][key] = item
        print(f"OSM: {label}: {len(gdf)} объектов")
    return result


def build_gaps(inv: dict, graph: dict | None, comp: dict | None, osm_micro: dict | None) -> list[dict]:
    b = inv.get("boundary", {})
    bld = inv.get("buildings", {})
    bl = inv.get("blocks", {})
    roads = inv.get("roads", {})
    services = service_by_stem(inv)
    proposals = inv.get("proposals", {})
    landuse = inv.get("landuse", {})
    by_function = landuse.get("by_function_km2", {})

    school = services.get("school", {})
    kindergarten = services.get("kindergarten", {})
    polyclinic = services.get("polyclinic", {})
    hospital = services.get("hospital", {})
    bus_stop = services.get("bus_stop", {})
    park = services.get("park", {})
    pharmacy = services.get("pharmacy", {})
    supermarket = services.get("supermarket", {})

    school_cap = school.get("capacity_sum")
    kinder_cap = kindergarten.get("capacity_sum")
    population = bld.get("population_sum") or b.get("population") or 0
    school_per_1000 = round(school_cap / population * 1000, 1) if school_cap and population else None
    kinder_per_1000 = round(kinder_cap / population * 1000, 1) if kinder_cap and population else None

    walk_km = None
    if comp:
        walk_km = comp.get("total_km")
    graph_text = (
        f"OSM: узлов {fmt(graph['nodes'])}, рёбер {fmt(graph['edges'])}, {fmt(walk_km, 1)} км, "
        f"компонент: {fmt(graph.get('stats', {}).get('component_count'), 0)}"
        if graph
        else "не построен"
    )

    rows: list[dict] = []

    def add(block, need, have, status, missing, source, priority="", note=""):
        rows.append(
            {
                "block": block,
                "need": need,
                "have": have,
                "status": status,
                "missing": missing,
                "source": source,
                "priority": priority,
                "note": note,
            }
        )

    add(
        "Граница поселения",
        "Полигон границы для отсечения данных и расчёта площади",
        f"объектов: 1, {fmt(b.get('area_km2'), 1)} км²",
        "есть",
        "—",
        "boundary.geojson",
        "—",
    )
    add(
        "Численность населения",
        "Общая численность для знаменателя показателей",
        f"{fmt(population)} чел. по зданиям; {fmt(b.get('population'))} чел. в границе",
        "есть, требуется сверка",
        "Расхождение 82 чел. (0,9%); нет разбивки по возрасту и полу",
        "building.population, boundary.population",
        "P1",
    )
    add(
        "Возрастная структура",
        "Численность детей 0–6 и 7–17 лет, населения 18–59 и 60+",
        "0 слоёв; только общая численность",
        "нет",
        "4–6 возрастных групп; без них нельзя считать обеспеченность местами в школах и детсадах",
        "Росстат / ВПН-2020 / администрация",
        "P0",
    )
    add(
        "Жилой фонд",
        "Здания, население, этажность, жилая площадь",
        f"зданий: {fmt(bld.get('features'))}; {fmt(bld.get('population_sum'))} чел.; "
        f"жилая площадь {fmt(bld.get('living_area_sum'))} м²; этажность заполнена у "
        f"{fmt(bld.get('floors_non_null'))} объектов",
        "есть",
        "Нет количества квартир, подъездов, входов, года постройки, состояния и фактической заселённости; "
        "адреса заполнены только у 17 из 485 жилых зданий",
        "building.geojson + адресный реестр",
        "P1",
    )
    add(
        "Кварталы",
        "Стабильные ID и население квартала для агрегации",
        f"кварталов: {fmt(bl.get('features'))}; уникальных FID — {fmt(bl.get('fid_unique'))}; "
        f"покрытие границы {fmt(bl.get('coverage_of_boundary_pct'), 1)}%",
        "частично",
        "Нет уникального ID у 80 объектов; 22,1% площади вне кварталов (население там 0); "
        "население кварталов не рассчитано",
        "blocks.geojson + пространственный join зданий",
        "P1",
    )
    add(
        "Улично-дорожная сеть",
        "Геометрия улиц для автомобильной и пешеходной доступности",
        f"сегментов: {fmt(roads.get('features'))}, {fmt(roads.get('length_km'), 1)} км; "
        f"классы: {roads.get('classes', {})}",
        "частично",
        "Только 2 класса (федеральная/местная); нет названий, maxspeed, oneway, surface, тротуаров",
        "roads.geojson",
        "P1",
    )
    add(
        "Пешеходная сеть",
        "Тротуары, дорожки, лестницы, проходы для маршрутизации пешеходов",
        graph_text if graph else "0 слоёв в архиве",
        "закрыто OSM" if graph else "нет",
        "—" if graph else "Нужен OSM-граф или полевой обход",
        "OpenStreetMap / iduedu get_walk_graph",
        "P0" if not graph else "—",
        note=(
            "Архивные roads.geojson содержат только автомобильные улицы; OSM-граф включает "
            "service, track, footway, path, steps и pedestrian."
            if graph
            else ""
        ),
    )
    add(
        "Микроданные пешеходной среды",
        "Входы в здания, переходы, светофоры, барьеры, покрытие, освещение",
        (
            f"OSM: переходов {fmt(osm_micro['queries'].get('crossings', {}).get('features'))}, "
            f"входов {fmt(osm_micro['queries'].get('entrances', {}).get('features'))}, "
            f"барьеров {fmt(osm_micro['queries'].get('barriers', {}).get('features'))}; "
            f"тег sidewalk есть у {fmt(osm_micro['queries'].get('sidewalks', {}).get('features'))} линейных объектов (оба — no)"
            if osm_micro
            else "0 слоёв в архиве; в OSM фрагментарно"
        ),
        "частично",
        (
            f"Входы есть у {fmt(osm_micro['queries'].get('entrances', {}).get('features'))} из "
            f"{fmt(bld.get('features'))} зданий; для door-to-door нужно ~"
            f"{fmt((bld.get('features') or 0) - (osm_micro['queries'].get('entrances', {}).get('features') or 0))} входов"
            if osm_micro
            else "Нет входов, переходов, светофоров и атрибутов тротуаров"
        ),
        "OSM + полевой обход",
        "P1",
        note="Для квартальной доступности микроданные не критичны; для точного маршрута до двери — критичны.",
    )
    add(
        "Школы",
        "Адреса, мощность, число смен, зона обслуживания",
        f"объектов: {fmt(school.get('features'))}; суммарная capacity {fmt(school_cap)} мест; "
        f"{fmt(school_per_1000, 1)} мест на 1000 жителей",
        "частично",
        "Нет числа смен, фактической загрузки, возрастной структуры и зон обслуживания; "
        "показатель на 1000 жителей не является нормативом",
        "school.geojson + возрастная статистика",
        "P0",
    )
    add(
        "Детские сады",
        "Адреса, мощность, число смен, очередь",
        f"объектов: {fmt(kindergarten.get('features'))}; суммарная capacity {fmt(kinder_cap)} мест; "
        f"{fmt(kinder_per_1000, 1)} мест на 1000 жителей",
        "частично",
        "Нет возрастной структуры, очереди, числа смен и зон обслуживания",
        "kindergarten.geojson + возрастная статистика",
        "P0",
    )
    add(
        "Поликлиники",
        "Адреса, мощность (посещений/смену), профиль, часы работы",
        f"объектов: {fmt(polyclinic.get('features'))}; capacity не заполнена",
        "частично",
        "Нет мощности, профиля, часов работы; доступность посчитать можно, обеспеченность — нет",
        "polyclinic.geojson + данные учреждений",
        "P0",
    )
    add(
        "Больницы",
        "Адреса, коечный фонд, профиль, круглосуточность",
        f"объектов: {fmt(hospital.get('features'))}; capacity не заполнена",
        "частично",
        "Нет коечного фонда и профиля; для оценки экстренной доступности нужны ещё травмпункты и время прибытия скорой",
        "hospital.geojson + данные учреждений",
        "P0",
    )
    add(
        "Общественный транспорт",
        "Остановки, маршруты, расписания/частота, GTFS",
        f"остановок: {fmt(bus_stop.get('features'))}; 1 ж/д станция; маршрутов и GTFS нет",
        "частично",
        "Нет списка маршрутов, расписаний, частоты и времени поездки; доступность остановки считается, качество транспорта — нет",
        "перевозчик / GTFS / OSM routes",
        "P0",
    )
    add(
        "Озеленение",
        "Парки, скверы, площадь, качество, доступность",
        f"парков: {fmt(park.get('features'))}; озеленённые территории общего пользования — "
        f"{fmt(by_function.get('Озеленённые территории общего пользования'), 2)} км²",
        "частично",
        "Нет качества, фактической доступности, площади на жителя и границ зон отдыха",
        "park.geojson, landuse.geojson + полевой обход",
        "P2",
    )
    add(
        "Торговля и бытовые услуги",
        "Точки повседневного спроса для 15-минутной модели",
        f"объектов: {fmt(inv.get('services', {}).get('features'))} в 71 слое; "
        f"аптеки — {fmt(pharmacy.get('features'))}, супермаркеты — {fmt(supermarket.get('features'))}",
        "есть для близости",
        "Нет мощности, часов работы и фактического ассортимента; для близости данных достаточно",
        "сервисы/*.geojson",
        "—",
    )
    add(
        "Слои «предложение»",
        "Понятный сценарий: проект, статус, срок, мощность, источник",
        f"слоёв: {fmt(proposals.get('layers'))}, объектов: {fmt(proposals.get('features'))}",
        "неясно",
        "Нет scenario_id, статуса, срока реализации и мощности у большинства объектов; "
        "непонятно, это альтернативные площадки или один сценарий",
        "уточнить у заказчика",
        "P0",
    )
    add(
        "Занятость и рабочие места",
        "Число рабочих мест по зонам для маятниковых поездок",
        "0 слоёв",
        "нет",
        "Нет данных о рабочих местах; для 15-минутной модели «жильё–работа» недостаточно",
        "предприятия / администрация / Росстат",
        "P2",
    )
    add(
        "Безопасность и ДТП",
        "Концентрация ДТП, опасные переходы, освещение",
        "0 слоёв",
        "нет",
        "Нет данных ГИБДД и освещения; оценка безопасности невозможна",
        "ГИБДД / администрация",
        "P2",
    )
    add(
        "Доступность для МГН",
        "Пандусы, лифты, препятствия, качество покрытия",
        "0 слоёв",
        "нет",
        "Нет атрибутов безбарьерной среды; маршруты для МГН построить нельзя",
        "полевой обход / OSM wheelchair",
        "P2",
    )
    return rows


def render_markdown(inv: dict, graph: dict | None, comp: dict | None, osm_micro: dict | None, rows: list[dict]) -> str:
    b = inv.get("boundary", {})
    bld = inv.get("buildings", {})
    bl = inv.get("blocks", {})
    roads = inv.get("roads", {})
    services = inv.get("services", {})
    proposals = inv.get("proposals", {})

    lines: list[str] = []
    lines.append("# Достаточность данных для оценки доступности Ивангорода")
    lines.append("")
    lines.append(f"- Дата отчёта: **{datetime.now().strftime('%d.%m.%Y')}**")
    lines.append(f"- Источник: `{inv.get('source')}`")
    lines.append(f"- Слоёв в архиве: **{inv.get('layer_count')}**, ошибок чтения: **{inv.get('error_count')}**")
    lines.append("")

    lines.append("## 1. Краткий вывод")
    lines.append("")
    lines.append(
        "Для **оценки пешеходной доступности** данных достаточно: есть граница, 1082 здания с населением, "
        "129 кварталов, сервисы и построенный пешеходный граф OSM. Можно считать время до школ, детсадов, "
        "поликлиник, больниц, аптек, парков, остановок и супермаркетов, строить изохроны и 15-минутные зоны."
    )
    lines.append("")
    lines.append(
        "Для **оценки обеспеченности** (хватает ли мест в школах, детсадах, поликлиниках) данных недостаточно: "
        "нет возрастной структуры населения, мощности поликлиник и больниц, числа смен и фактической загрузки. "
        "Для **качества общественного транспорта** нет маршрутов, расписаний и GTFS."
    )
    lines.append("")
    lines.append("**Критичные пробелы (P0):** возрастная структура; мощность поликлиник и больниц; "
                 "маршруты/расписания общественного транспорта; смысл слоёв «предложение».")
    lines.append("")

    if graph:
        stats = graph.get("stats", {})
        lines.append("## 2. Что уже готово к расчёту")
        lines.append("")
        lines.append(
            f"- Пешеходный граф: узлов **{fmt(graph.get('nodes'))}**, рёбер **{fmt(graph.get('edges'))}**, "
            f"**{fmt(comp.get('total_km') if comp else None, 1)} км**, "
            f"компонент: **{fmt(stats.get('component_count'), 0)}**."
        )
        if comp:
            top = list(comp.get("by_type", {}).items())[:6]
            lines.append(
                "- Состав сети: "
                + "; ".join(f"{k} — {fmt(v['km'], 1)} км" for k, v in top)
                + "."
            )
        lines.append(
            "- Здания с населением: **485 жилых** из 1082; суммарное население **9 635 чел.** "
            "(в границе — 9 553 чел.)."
        )
        lines.append(
            "- Сервисы: **281 объект** в 71 слое; школы, детсады, поликлиники, больницы, аптеки, "
            "парки, остановки, супермаркеты и др."
        )
        lines.append("")
    else:
        lines.append("## 2. Что уже готово к расчёту")
        lines.append("")
        lines.append("- Граф ещё не построен. Запустите `src/build_graph.py`.")
        lines.append("")

    lines.append("## 3. Матрица достаточности")
    lines.append("")
    lines.append("| Блок данных | Что нужно | Что есть | Статус | Чего не хватает | Приоритет |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| **{row['block']}** | {row['need']} | {row['have']} | {row['status']} | "
            f"{row['missing']} | {row['priority']} |"
        )
    lines.append("")

    lines.append("## 4. Количественная оценка пробелов")
    lines.append("")
    lines.append("### 4.1. Пешеходная сеть и микроданные")
    lines.append("")
    lines.append(
        f"- В архиве **0 пешеходных слоёв**; `roads.geojson` — сегментов {fmt(roads.get('features'))}, "
        f"{fmt(roads.get('length_km'), 1)} км, только классы {roads.get('classes', {})}."
    )
    if comp:
        lines.append(
            f"- OSM-граф: **{fmt(comp.get('total_km'), 1)} км**. В нём есть footway, path, steps, pedestrian, "
            "service и track, которых нет в архиве."
        )
    if osm_micro:
        q = osm_micro["queries"]
        entrances = q.get("entrances", {}).get("features", 0)
        lines.append(
            f"- Входы в здания в OSM: **{fmt(entrances)}**; зданий — **{fmt(bld.get('features'))}** "
            f"(~{entrances / max(bld.get('features') or 1, 1) * 100:.1f}% покрытия). "
            f"Для door-to-door не хватает примерно **{fmt((bld.get('features') or 0) - entrances)} входов**."
        )
        lines.append(
            f"- Переходы: **{fmt(q.get('crossings', {}).get('features'))}**; барьеры: "
            f"**{fmt(q.get('barriers', {}).get('features'))}**; линейные объекты с тегом sidewalk: "
            f"**{fmt(q.get('sidewalks', {}).get('features'))}** "
            f"({fmt(q.get('sidewalks', {}).get('length_km'), 2)} км). "
            "Атрибут `sidewalk` практически не размечен, поэтому маршрутизация «по стороне улицы» ограничена."
        )
    lines.append("")

    lines.append("### 4.2. Образование")
    lines.append("")
    school = next((x for x in services.get("items", []) if Path(x["layer"]).stem == "school"), {})
    kinder = next((x for x in services.get("items", []) if Path(x["layer"]).stem == "kindergarten"), {})
    pop = bld.get("population_sum") or 1
    lines.append(
        f"- Школы: объектов **{fmt(school.get('features'))}**, мест **{fmt(school.get('capacity_sum'))}** "
        f"(~{fmt((school.get('capacity_sum') or 0) / pop * 1000, 1)} на 1000 жителей)."
    )
    lines.append(
        f"- Детсады: объектов **{fmt(kinder.get('features'))}**, мест **{fmt(kinder.get('capacity_sum'))}** "
        f"(~{fmt((kinder.get('capacity_sum') or 0) / pop * 1000, 1)} на 1000 жителей)."
    )
    lines.append(
        "- Это **не норматив**: без численности детей 0–6 и 7–17 лет нельзя сказать, дефицит это или профицит. "
        "Нужны 4–6 возрастных групп и число смен."
    )
    lines.append("")

    lines.append("### 4.3. Здравоохранение")
    lines.append("")
    lines.append(
        "- Поликлиники: 2 объекта, мощность не заполнена; в слое есть взрослая и детская, поэтому для корректного "
        "расчёта нужны профили и прикрепление. Больницы: 2 объекта, коечный фонд не заполнен. "
        "Для оценки доступности этого достаточно, для оценки обеспеченности — нет."
    )
    lines.append(
        "- Нужно добавить по каждой поликлинике: мощность (посещений/смену), профиль, часы работы; "
        "по больнице: число коек, профиль, круглосуточность. Это ~8–12 полей."
    )
    lines.append("")

    lines.append("### 4.4. Общественный транспорт")
    lines.append("")
    lines.append(
        "- 15 остановок и 1 ж/д станция; маршрутов, расписаний, частоты и GTFS нет. "
        "Можно посчитать пешую доступность остановки, но не качество транспортного обслуживания."
    )
    lines.append(
        "- Нужен GTFS или таблица маршрутов: номер, трасса, остановки, число рейсов в час, время работы. "
        "Минимально — 15 остановок × 5–10 маршрутов."
    )
    lines.append("")

    lines.append("### 4.5. Кварталы и население")
    lines.append("")
    lines.append(
        f"- Кварталов: 129, уникальных FID — 49; у 80 объектов ID не уникален или пуст. "
        f"Покрытие границы — {fmt(bl.get('coverage_of_boundary_pct'), 1)}%, но вне кварталов проживает 0 чел."
    )
    lines.append(
        f"- Население по зданиям — {fmt(bld.get('population_sum'))} чел., по границе — {fmt(b.get('population'))} чел.; "
        "расхождение 82 чел. (0,9%). Для отчётов нужно зафиксировать, какое значение является знаменателем."
    )
    lines.append("")

    lines.append("### 4.6. Слои «предложение»")
    lines.append("")
    lines.append(
        f"- Слоёв: 27, объектов: 233. У объектов нет `scenario_id`, статуса, срока и мощности. "
        "Невозможно понять, это один сценарий, альтернативные площадки или просто буферные зоны."
    )
    lines.append(
        "- По расстоянию до существующих объектов это похоже на сценарий **новых площадок**: школа — 0,54 км, "
        "детсады — около 1,0 км, поликлиники — около 2,8 км, парки — около 1,0 км от ближайших действующих. "
        "Но без `scenario_id` это только предположение."
    )
    lines.append(
        "- В `предложение/bus_stop.geojson` 7 из 15 объектов без геометрии; для сценарного расчёта их нужно "
        "восстановить или исключить."
    )
    lines.append(
        "- Нужно уточнить: это сценарий развития, альтернативы или существующие объекты; "
        "какие показатели считать по каждому объекту."
    )
    lines.append("")

    lines.append("### 4.7. Сводка объёма недостающих данных")
    lines.append("")
    lines.append("| Данные | Оценка объёма | Приоритет |")
    lines.append("|---|---|---|")
    lines.append("| Возрастная структура | 4–6 возрастных групп; 1 таблица Росстата/ВПН | P0 |")
    lines.append("| Мощность поликлиник и больниц | 8–12 полей на 4 объекта | P0 |")
    lines.append("| Маршруты и расписания | 15 остановок × 5–10 маршрутов; 1 GTFS-фид | P0 |")
    lines.append("| Смысл слоёв «предложение» | 27 слоёв / 233 объекта; 4 атрибута на объект | P0 |")
    lines.append("| Адреса жилых зданий | 468 из 485 жилых зданий без адреса; нужен адресный реестр или полевой обход | P1 |")
    lines.append("| Входы в здания | ~1 068 входов (14 уже есть в OSM) | P1 |")
    lines.append("| Атрибуты тротуаров | ~169 км сети; тег `sidewalk` есть только у 0,51 км, оба значения — `no` | P1 |")
    lines.append("| Стабильные ID кварталов | 80 из 129 объектов без уникального ID | P1 |")
    lines.append("| Число смен и загрузка школ/детсадов | 5 объектов; 2–4 поля на объект | P1 |")
    lines.append("| Рабочие места, ДТП, МГН, освещение | 4 отдельных слоя/набора | P2 |")
    lines.append("")

    crs_counts = inv.get("crs_counts", {})
    crs_text = ", ".join(f"{fmt(v)} — {k}" for k, v in crs_counts.items())
    lines.append("## 5. Качество данных")
    lines.append("")
    lines.append(f"- **CRS:** {crs_text}. Перед расчётами всё приводится к EPSG:32635.")
    lines.append(f"- **Пустые геометрии:** `construction.geojson` — 4 объекта без геометрии; `предложение/bus_stop.geojson` — 7 из 15.")
    lines.append(f"- **Мощности:** заполнены только у школ и детсадов; у поликлиник, больниц и большинства сервисов — пусто.")
    lines.append("- **Дороги:** только 2 класса, нет названий, `maxspeed`, `oneway`, `surface`; для автомобильной модели этого мало.")
    lines.append("- **Кварталы:** `FID` не уникален; нужен новый стабильный `block_id` (создаётся в `accessibility.py`).")
    lines.append("- **Адреса:** заполнены у 19 из 1 082 зданий (17 из 485 жилых); для отчётов и полевого обхода нужен адресный реестр.")
    lines.append("- **Население:** 597 нежилых зданий с населением 0; 5 зданий вне границы, 7 — вне кварталов, но население у них 0.")
    lines.append("")

    lines.append("## 6. Что можно посчитать уже сейчас")
    lines.append("")
    lines.append("- Пешеходную доступность 5/10/15/20 минут до школ, детсадов, поликлиник, больниц, аптек, парков, остановок и супермаркетов.")
    lines.append("- Долю населения в 15-минутной доступности по каждому типу сервиса.")
    lines.append("- Комплексный индекс: сколько из 5 ключевых сервисов (школа, детсад, поликлиника, парк, остановка) доступны за 15 минут.")
    lines.append("- Профиль по кварталам: население, среднее/максимальное время, доля охвата.")
    lines.append("- Карты доступности и изохроны для отчёта.")
    lines.append("- Сравнение сценариев «предложение», если определить их смысл.")
    lines.append("")

    lines.append("## 7. Что нельзя посчитать без добора данных")
    lines.append("")
    lines.append("- Обеспеченность местами в школах и детсадах по возрастным группам.")
    lines.append("- Обеспеченность поликлиническими посещениями и койками.")
    lines.append("- Частоту и скорость общественного транспорта, доступность рабочих мест.")
    lines.append("- Безопасность (ДТП, освещение) и доступность для МГН.")
    lines.append("- Фактическую загрузку учреждений и качество услуг.")
    lines.append("")

    lines.append("## 8. Приоритетный план добора")
    lines.append("")
    lines.append("**P0 — без этого нельзя сделать корректный вывод (1–2 дня):**")
    lines.append("1. Подтвердить целевой показатель и смысл слоёв «предложение».")
    lines.append("2. Получить возрастную структуру населения (4–6 групп).")
    lines.append("3. Получить мощность 2 поликлиник и 2 больниц.")
    lines.append("4. Получить маршруты и расписания 15 остановок или GTFS.")
    lines.append("")
    lines.append("**P1 — уточняет результат (3–5 дней):**")
    lines.append("5. Сверить население 9 553 и 9 635 чел., зафиксировать знаменатель.")
    lines.append("6. Добавить входы в жилые здания и атрибуты тротуаров/переходов.")
    lines.append("7. Присвоить кварталам стабильные ID и рассчитать население кварталов.")
    lines.append("8. Добавить число смен и фактическую загрузку школ/детсадов.")
    lines.append("")
    lines.append("**P2 — расширение анализа:**")
    lines.append("9. Рабочие места, ДТП, освещение, доступность для МГН, качество озеленения.")
    lines.append("")

    lines.append("## 9. Вопросы к заказчику")
    lines.append("")
    lines.append("1. Какой показатель является целевым: доступность, обеспеченность, качество или комплексный индекс?")
    lines.append("2. Что означают слои `предложение`: сценарий, альтернативы или существующие объекты?")
    lines.append("3. Есть ли возрастная структура населения и данные о мощности учреждений?")
    lines.append("4. Есть ли GTFS/расписания общественного транспорта?")
    lines.append("5. Нужен ли анализ на уровне зданий, кварталов или всего поселения?")
    lines.append("")

    lines.append("## 10. Файлы")
    lines.append("")
    lines.append("- `01_inventory.md` — полная инвентаризация 106 слоёв.")
    lines.append("- `03_graph_summary.md` — параметры пешеходного графа.")
    lines.append("- `04_accessibility.md` — результаты расчёта доступности (после запуска `accessibility.py`).")
    lines.append("- `02_gap_report.json` — машинно-читаемая версия этой матрицы.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Отчёт о пробелах в данных Ивангорода")
    parser.add_argument("--with-osm", action="store_true", help="Проверить микроданные OSM через Overpass")
    args = parser.parse_args()

    if not INVENTORY.exists():
        raise SystemExit(f"Нет {INVENTORY}. Сначала запустите src/inventory.py")

    inv = load_json(INVENTORY)
    graph = load_json(GRAPH_SUMMARY)
    comp = graph_composition()

    osm_micro = load_json(OSM_MICRO)
    if args.with_osm or osm_micro is None:
        try:
            osm_micro = collect_osm_micro()
            OSM_MICRO.write_text(json.dumps(osm_micro, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            print(f"Не удалось проверить OSM: {type(exc).__name__}: {exc}")
            osm_micro = None

    rows = build_gaps(inv, graph, comp, osm_micro)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inventory_source": inv.get("source"),
        "graph": graph,
        "graph_composition": comp,
        "osm_micro": osm_micro,
        "gaps": rows,
    }
    (OUT / "02_gap_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (OUT / "02_gap_report.md").write_text(
        render_markdown(inv, graph, comp, osm_micro, rows), encoding="utf-8"
    )

    status_counts = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
    print(f"Готово: {OUT / '02_gap_report.md'}")
    print(f"Блоков: {len(rows)}; статусы: {status_counts}")


if __name__ == "__main__":
    main()
