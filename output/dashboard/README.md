# Dashboard: данные и запуск

`dashboard.html` в корне репозитория — интерактивная карта доступности
для базового сценария и предложения (проект межевания 13.12.26).

> В путях и коде сохранены технические имена `baseline` и `mp`.
> В интерфейсе используются «Базовый сценарий» и «Предложение».

## Запуск

Из корня репозитория:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000
```

Открыть: <http://localhost:8000/dashboard.html>.

Просто открыть `dashboard.html` двойным щелчком нельзя: браузер заблокирует
`fetch` локальных GeoJSON. На GitHub Pages дашборд работает по относительным
путям.

## Как читать карту

1. Выберите **сценарий**: «Базовый сценарий» или «Предложение».
2. Выберите **показатель** — карта раскрасит кварталы по этому полю.
3. Наведите на квартал: в popup будут основные доли, время до сервиса и обеспеченность.
4. Включите слои **«Сервисы»**, **«Покрытие ObjectNat»** и **«Изохроны 15 мин»**.
   Для ObjectNat выберите группу сервисов и режим (пешком или пешком + 7/81).

Цвет:

- для долей и населения — красный = низкое значение, зелёный = высокое;
- для времени — зелёный = быстро, красный = медленно (шкала 0–30 минут, больше 30 — красный).

KPI сверху:

- для долей — средневзвешенное по населению кварталов;
- для времени — медиана по кварталам;
- для населения — сумма по кварталам.

## Данные

| Файл | Содержимое |
|---|---|
| `baseline/blocks_metrics.geojson` | кварталы базового сценария: доступность, население, сервисы, обеспеченность |
| `mp/blocks_metrics.geojson` | кварталы предложения: те же поля |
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

## ObjectNat: покрытие и изохроны

- **Зона покрытия** — территория, с которой сервис группы доступен за 15 минут.
  Строится от объектов сервиса к кварталам. Отвечает на вопрос: «какие территории
  покрыты услугой за 15 минут?».
- **Изохрона 15 минут** — территория, достижимая из конкретного квартала за 15 минут.
  Строится от кварталов к территории. Отвечает на вопрос: «что доступно из квартала
  за 15 минут?».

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

Пояснения:

- `service_access_*_min` — время до ближайшего сервиса, минут;
- `*_service_count_15min` — число доступных объектов за 15 минут;
- `demand` — 12% населения (оценка спроса на школы);
- `kindergarten_demand` — 6% населения (оценка спроса на детсады);
- `capacity_within` — суммарная ёмкость школ, доступных за 15 минут;
- `provision_strong = min(capacity_within / demand, 1)`;
- `provision_weak = min(capacity_в_квартале / demand, 1)`;
- `Δ п.п.` — изменение доли в процентных пунктах.

Важно: для предложения население аномально завышено. Сравнивайте доли и Δ в п.п.,
а не абсолютные значения покрытого населения.
