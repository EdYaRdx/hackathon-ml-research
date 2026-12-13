# Подготовка данных и разведочный анализ

**Дата:** 2026-11-10T16:59:51+00:00<br>
**Источник:** [twangodev/devpost-hacks](https://huggingface.co/datasets/twangodev/devpost-hacks), ревизия `3cb29f15841c7b61fd78a20ff12127e0846dc227`.<br>
**Объект наблюдения.** Один проект Devpost. Исходные строки сохранены. Проекты HackTech 2026 исключены из размеченной выборки, поскольку на момент сбора их исходы были неизвестны.

## Ключевые числа

- 2 222 исходные строки, из них 2 161 с известным исходом. В аналитической таблице 363 победителя и 1 798 остальных проектов. Исключена 61 строка HackTech 2026.
- Среди проектов с известным исходом ссылка GitHub есть у 1 719 (79,5%), непустой README — у 1 309 (60,6%), видео — у 1 684 (77,9%). Все три материала есть у 1 060 проектов (49,1%).
- Ссылка GitHub и непустой README есть у 1 309 проектов, из них 257 победителей (19,6%) и 1 052 остальных. Эти поля описывают сохранённый снимок.

## Правило подсчёта README

В 1 358 исходных строках список `readmes` непуст. У 1 354 из них есть хотя бы одна запись с идентификатором репозитория и непустым текстом. В четырёх остальных строках текст отсутствует. Число 1 358 в карточке набора согласуется с подсчётом непустых списков, но точное правило карточки не указано.

## Результаты по событиям

Доли рассчитаны только среди known outcomes. Различия между мероприятиями — описательные, не причинные.

| Hackathon | N | Winners | Non-winners | Winner share | GitHub URL | README content | Video URL | All three |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cal-hacks-12-0 | 694 | 100 | 594 | 14.4% | 466 | 351 | 622 | 322 |
| hackgt-12 | 272 | 25 | 247 | 9.2% | 217 | 170 | 234 | 154 |
| madhacks | 55 | 10 | 45 | 18.2% | 50 | 32 | 16 | 11 |
| madhacks-fall-2025 | 111 | 13 | 98 | 11.7% | 94 | 77 | 49 | 34 |
| pennapps-xxv | 98 | 25 | 73 | 25.5% | 78 | 63 | 79 | 57 |
| treehacks-2024 | 319 | 58 | 261 | 18.2% | 267 | 192 | 164 | 106 |
| treehacks-2025 | 248 | 70 | 178 | 28.2% | 233 | 184 | 213 | 162 |
| treehacks-2026 | 364 | 62 | 302 | 17.0% | 314 | 240 | 307 | 214 |

Самая низкая/высокая доля winner среди учтённых events: `hackgt-12` (9.2%) и `treehacks-2025` (28.2%). Технические теги и ссылки также различаются между events; это может отражать разные задачи, правила, submission patterns и состав участников.

![Доли winners по событиям](../results/eda/eda_event_winner_share.svg)

## Технологии и длина текстов

Технологии нормализованы через `strip().casefold()` и считаются не более одного раза на проект. Распространённость — доля проектов в каждом классе, не доля среди всех тегов.

| Technology | Projects | Winners using | Non-winners using | Winner prevalence | Non-winner prevalence |
|---|---:|---:|---:|---:|---:|
| python | 1188 | 216 | 972 | 59.5% | 54.1% |
| react | 772 | 131 | 641 | 36.1% | 35.7% |
| typescript | 626 | 119 | 507 | 32.8% | 28.2% |
| javascript | 597 | 87 | 510 | 24.0% | 28.4% |
| openai | 417 | 73 | 344 | 20.1% | 19.1% |
| fastapi | 317 | 57 | 260 | 15.7% | 14.5% |
| node.js | 305 | 50 | 255 | 13.8% | 14.2% |
| css | 299 | 35 | 264 | 9.6% | 14.7% |
| next.js | 288 | 59 | 229 | 16.3% | 12.7% |
| claude | 285 | 42 | 243 | 11.6% | 13.5% |

Среднее количество `built_with` тегов: winners **9.26**, non-winners **7.98**; подробное распределение лежит в `../results/eda/eda_technology_count_distribution.csv`.

![Распространённость частых технологий](../results/eda/eda_top_technologies.svg)

Длины измерены в Unicode characters и whitespace-delimited words; это не semantic quality. Median description length: winners **4795 chars** (p90 8666), non-winners **3509 chars** (p90 7256); median tagline: winners **118**, non-winners **129 chars**. Missing/blank values исключены из статистики: description **0/2161**, tagline **0/2161**. Распределения асимметричны; mean/median не следует интерпретировать как качество.

![Длины описаний и tagline](../results/eda/eda_text_lengths.svg)

## Наличие материалов и выборочная проверка ссылок

Presence в snapshot отличается от текущей HTTP-доступности. В known subset: GitHub URL 1719; непустой README 1309; video URL 1684. Таблица ниже показывает пересечение всех восьми комбинаций.

| GitHub URL | README content | Video URL | Projects | Winners | Non-winners |
|---|---|---|---:|---:|---:|
| N | N | N | 121 | 4 | 117 |
| N | N | Y | 321 | 41 | 280 |
| N | Y | N | 0 | 0 | 0 |
| N | Y | Y | 0 | 0 | 0 |
| Y | N | N | 107 | 7 | 100 |
| Y | N | Y | 303 | 54 | 249 |
| Y | Y | N | 249 | 36 | 213 |
| Y | Y | Y | 1060 | 221 | 839 |

![Пересечение ссылок и материалов](../results/eda/eda_link_coverage.svg)

Limited check: детерминированно выбрано **16** projects (по одному winner и non-winner на каждый из восьми eligible events); для каждого было проверено не более одной GitHub URL и одной video URL — **21** однократных `HEAD` запросов максимум. Пауза 1.0s, timeout 15s, без retries, авторизации, обхода anti-bot, repository cloning или video download. Link status cache хранит individual project IDs/URLs только под `../data/raw/` (ignored, не публиковать).

| Link type | HTTP/network status | Checks |
|---|---|---:|
| github | http_200 | 10 |
| github | http_404 | 1 |
| video | http_200 | 10 |

`403` — доступ запрещён; `405` — HEAD не поддержан; `429` — rate-limited; ошибки сети/timeout — ресурс не классифицирован. Никакие из этих ответов не меняют snapshot presence. HEAD `2xx` говорит только, что URL отвечал на момент проверки, а не что repo содержимое качественно/доступно для структурного парсинга. UNKNOWN statuses не трактуются как dead URLs.

## Потенциальные признаки и риск утечки

Лексический screening title/tagline/description выявил award/winner-подобные слова у **102/2161** проектов, а embedded README — у **72/2161**. Это индикаторы ручного контроля, не label verification и не доказательство утечки. `results` и `is_winner` — target/source of label, не X.

| Сигнал | Момент доступности | Для pre-end baseline? |
|---|---|---|
| `project_id` | Snapshot; это ключ | Нет: только identifier |
| `hackathon` | Известно как group ID | Нет как predictor; использовать для group split |
| `built_with` / count / one-hot | Timestamp отсутствует | Пока нет; только retrospective EDA |
| Description/tagline lengths/text | Timestamp отсутствует; возможны post-event edits | Нет до cutoff audit; prose содержит outcome-style terms |
| GitHub URL / README / video presence | Timestamp отсутствует; submission material мог быть добавлен после результата | Нет до подтверждения temporal availability |
| `results` / `is_winner` | Outcome поле | Target only; исключить из X |
| Текущий HTTP status | Измерен после snapshot | Нет; volatile future state |

Полный feature inventory с dtype/missing/leakage/disposition — `../results/eda/eda_feature_inventory.csv`. По структуре dataset нет явного timestamp на поля проекта, поэтому из этой выгрузки нельзя доказать доступность feature до окончания хакатона. Любой baseline здесь должен быть помечен как retrospective association/prediction-on-snapshot, если не будет найден point-in-time snapshot.

## Материалы для анализа репозиториев

У 1 309 проектов сохранены GitHub-ссылка и читаемый README. Распределение по событиям и исходам позволяет оценить отбор этой подвыборки. Ссылка сама по себе не подтверждает доступность репозитория, а сохранённый README не подтверждает дату публикации. [Распределение по событиям](../results/eda/eda_github_readme_by_event.csv) · [Отдельный графовый корпус](graph_corpus.md)

## Ограничения

- Независимая outcome spot-check остаётся неподтверждённой: предыдущая ограниченная проверка Devpost получила HTTP 403.
- HTTP check в данном этапе ограничен 21 URLs; он не оценивает общую долю доступных repos/videos.
- Нет timestamps, judging criteria, contest-level metadata/prize pool, temporal snapshots и стабильного мерила качества.
- Event differences, prevalence и text length — descriptive; никаких причинных выводов.
- Модели не обучались.

## Воспроизведение

Сценарий использует стандартную библиотеку и модули проекта. Установите пакет из корня репозитория (`uv pip install --python .venv/Scripts/python.exe -e .`). В проекте проверен Python 3.12.

```bash
python scripts/data_quality_eda.py
```

Скрипт читает локальный JSONL закреплённой ревизии из `data/raw/`. Таблица проектов без описаний и URL сохраняется в игнорируемом `data/processed/`, агрегаты и SVG — в `results/eda/`. Текущий сценарий подписывает новые графики по-русски. Опубликованные графики сохраняют оформление исходного запуска. Выборочная проверка ограничена 16 проектами и 32 URL. Ответы кэшируются в `data/raw/`. `--refresh-link-checks` повторяет ограниченную проверку. `--skip-link-checks` не отправляет запросы: использует individual cache, а если его нет — существующую агрегированную сводку; индивидуальные данные не восстанавливаются.
