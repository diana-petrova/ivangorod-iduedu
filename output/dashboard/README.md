# Dashboard: данные и запуск

`dashboard.html` в корне репозитория — интерактивная карта доступности
для сценариев baseline и МП 13.12.26.

## Запуск

Из корня репозитория:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000
```

Открыть: <http://localhost:8000/dashboard.html>.

Просто открыть `dashboard.html` двойным щелчком нельзя: браузер заблокирует
`fetch` локальных GeoJSON. На GitHub Pages дашборд работает по относительным
путям.

## Данные

| Файл | Содержимое |
|---|---|
| `baseline/blocks_metrics.geojson` | кварталы baseline: доступность, население, сервисы, provision |
| `mp/blocks_metrics.geojson` | кварталы МП: те же поля |
| `baseline/blocks_metrics.csv` | табличная версия без геометрии |
| `mp/blocks_metrics.csv` | табличная версия без геометрии |
| `baseline/service_group_summary.csv` | сводка по группам сервисов |
| `mp/service_group_summary.csv` | сводка по группам сервисов |
| `baseline/service_type_summary.csv` | сводка по типам сервисов |
| `mp/service_type_summary.csv` | сводка по типам сервисов |
| `summary.json` | краткая сводка по сценариям |

Слои ObjectNat лежат в `output/objectnat/{scenario}/{mode}/`:

- `coverage_{group}_dissolved.geojson` — объединённая зона покрытия 15 минут;
- `coverage_{group}.geojson` — покрытие по каждому объекту;
- `isochrones_15min_all_blocks.geojson` — изохроны от всех кварталов;
- `isochrones_key_blocks_10_15_20_30.geojson` — изохроны от ключевых кварталов;
- `objectnat_summary.json` / `coverage_summary.csv`.

## Поля blocks_metrics

Основные:

- `block_id`, `source_fid`, `scenario`, `land_use`, `share`;
- `population`, `buildings_count`, `is_living`, `number_of_floors`;
- `demand`, `capacity`, `capacity_within`, `provision_strong`, `provision_weak`;
- `kindergarten_demand`, `kindergarten_capacity`, `kindergarten_provision_strong`;
- `services_count`, `services_social_count`, `services_consumer_count`;
- `services_social_diversity`, `services_consumer_diversity`, `shannon_diversity`;
- `service_access_{group}_min`, `{group}_service_count_15min` — 15 групп;
- `service_access_{type}_min`, `{type}_service_count_15min` — 71 тип;
- `*_share_15min` — доля населения квартала, для которой сервис доступен за 15 минут.

Важно: для МП население аномально завышено. Сравнивайте доли и Δ в п.п.,
а не абсолютные значения покрытого населения.
