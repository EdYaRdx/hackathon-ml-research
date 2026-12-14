#!/usr/bin/env python3
"""Аудит закреплённой версии датасета Devpost.

Читает локальный JSONL или загружает его из Hugging Face. Проверяет качество
данных и сохраняет CSV со сводкой по событиям. Проверка Devpost ограничена четырьмя запросами.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from hackathon_ml.data.snapshot import (
    DATASET,
    EXPECTED_SOURCE_ROWS,
    REVISION,
    known_outcome,
    read_jsonl,
    readme_repos,
)

BASE_API = "https://datasets-server.huggingface.co/rows"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / f"{DATASET.split('/')[-1]}-{REVISION}.jsonl"
CSV_PATH = ROOT / "results" / "audit" / "data_audit_summary.csv"
DEVPOST_CHECK_CACHE = ROOT / "data" / "raw" / f"devpost-spotcheck-{REVISION}.json"
PAGE_SIZE = 100
MAX_DEVPOST_REQUESTS = 4


def request_json(url: str) -> dict:
    """Получает страницу JSON с ограничением времени ожидания."""
    req = urllib.request.Request(url, headers={"User-Agent": "hackathon-ml-coursework-audit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def get_source_rows(force: bool = False) -> tuple[list[dict], dict]:
    """Возвращает строки и сведения об источнике; по умолчанию использует кэш."""
    if CACHE.exists() and not force:
        rows = read_jsonl(CACHE)
        return rows, {"cache": True, "path": str(CACHE.relative_to(ROOT)), "revision": REVISION}

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    offset = 0
    expected_total = None
    # API отдаёт данные страницами; offset — число уже полученных записей.
    while expected_total is None or offset < expected_total:
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "all",
                "split": "train",
                "offset": offset,
                "length": PAGE_SIZE,
                "revision": REVISION,
            }
        )
        payload = request_json(f"{BASE_API}?{query}")
        if expected_total is None:
            expected_total = int(payload["num_rows_total"])
            if expected_total != EXPECTED_SOURCE_ROWS:
                raise RuntimeError(
                    f"Размер закреплённого снимка изменился: {expected_total}, ожидалось {EXPECTED_SOURCE_ROWS}"
                )
        batch = [item["row"] for item in payload["rows"]]
        if not batch:
            break
        all_rows.extend(batch)
        offset += len(batch)

    # Неполная загрузка не должна заменить локальный кэш.
    if expected_total is None or len(all_rows) != expected_total:
        raise RuntimeError(f"Hugging Face вернул {len(all_rows)} строк. Ожидалось {expected_total}")
    temporary = None
    try:
        # Публикуем только полностью записанный файл на том же диске. При ошибке
        # сериализации или замены прежний кэш остаётся пригодным для чтения.
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=CACHE.parent,
            prefix=f".{CACHE.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for row in all_rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, CACHE)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return all_rows, {"cache": False, "path": str(CACHE.relative_to(ROOT)), "revision": REVISION}


def is_missing(value) -> bool:
    """Считает пропуском None и пустую строку; пустой список проверяется отдельно."""
    return value is None or (isinstance(value, str) and not value.strip())


def github_links(row: dict) -> set[str]:
    """Извлекает уникальные пары owner/repo из ссылок проекта."""
    found = set()
    for value in row.get("other_links") or []:
        try:
            parsed = urllib.parse.urlsplit(str(value).strip())
        except ValueError:
            continue
        host = (parsed.hostname or "").lower()
        if host == "github.com" or host.endswith(".github.com"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0].lower() not in {
                "topics",
                "orgs",
                "features",
                "settings",
                "sponsors",
            }:
                found.add(f"{parts[0].lower()}/{parts[1].removesuffix('.git').lower()}")
    return found


def describe_type(value) -> str:
    """Описывает тип, рекурсивно учитывая поля словарей и элементы списков."""
    if value is None:
        return "null"
    # bool — подкласс int, поэтому порядок этих двух проверок важен.
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, dict):
        return "struct{" + ", ".join(f"{key}:{describe_type(value[key])}" for key in sorted(value)) + "}"
    if isinstance(value, list):
        element_types = sorted({describe_type(item) for item in value})
        return "list[" + (" | ".join(element_types) if element_types else "unknown") + "]"
    return type(value).__name__


def outcome(row: dict) -> str:
    """Обозначает неизвестный исход строкой unknown для таблиц аудита."""
    return known_outcome(row) or "unknown"


def text_leak_flags(row: dict) -> dict[str, bool]:
    # Совпадение слова — повод для проверки, а не доказанная утечка.
    pattern = re.compile(
        r"\b(winner|winning|won|award(?:ed)?|prize|first place|second place|third place|finalist)\b", re.I
    )
    description = " ".join(str(row.get(k) or "") for k in ("title", "tagline", "description"))
    readme = " ".join(str((r or {}).get("content") or "") for r in (row.get("readmes") or []))
    other = " ".join(str(x) for x in (row.get("built_with") or []))
    return {
        "description_keyword": bool(pattern.search(description)),
        "readme_keyword": bool(pattern.search(readme)),
        "built_with_keyword": bool(pattern.search(other)),
    }


def audit(rows: list[dict]) -> dict:
    """Возвращает сводки качества данных и локальную выборку для проверки меток."""
    if not rows:
        raise RuntimeError("Исходный набор данных пуст")
    # Группировка сохраняет порядок проектов; Counter возвращает 0 для отсутствующего класса.
    event_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        event_rows[str(row.get("hackathon") or "UNKNOWN")].append(row)

    events = sorted(event_rows)
    event_stats = []
    for event in events:
        subset = event_rows[event]
        counts = Counter(outcome(row) for row in subset)
        linked = [github_links(row) for row in subset]
        repos = [readme_repos(row) for row in subset]
        n_known = counts["winner"] + counts["non_winner"]
        event_stats.append(
            {
                "hackathon": event,
                "projects": len(subset),
                "winner": counts["winner"],
                "non_winner": counts["non_winner"],
                "unknown_result": counts["unknown"],
                "winner_share_known": counts["winner"] / n_known if n_known else None,
                "missing_results": sum(is_missing(r.get("results")) for r in subset),
                "missing_is_winner": sum(r.get("is_winner") is None for r in subset),
                "projects_with_github_links": sum(bool(x) for x in linked),
                "github_link_count": sum(len(x) for x in linked),
                "projects_with_readme": sum(bool(x) for x in repos),
                "unique_readme_repositories": len(set().union(*repos)) if repos else 0,
                "unique_github_link_repositories": len(set().union(*linked)) if linked else 0,
            }
        )

    # Поле может отсутствовать в части записей; учитываем объединение всех ключей.
    columns = sorted({key for row in rows for key in row})
    missing = {key: sum(is_missing(row.get(key)) for row in rows) for key in columns}
    blank_strings = {
        key: sum(isinstance(row.get(key), str) and not row[key].strip() for row in rows) for key in columns
    }
    # Сортировка ключей делает хеш независимым от порядка полей JSON.
    exact_hashes = [
        hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        for row in rows
    ]
    id_counts = Counter(str(r.get("project_id")) for r in rows if not is_missing(r.get("project_id")))
    url_counts = Counter(
        str(r.get("url")).strip().rstrip("/").lower() for r in rows if not is_missing(r.get("url"))
    )
    duplicate_id_groups = {k: v for k, v in id_counts.items() if v > 1}
    duplicate_url_groups = {k: v for k, v in url_counts.items() if v > 1}

    # Считаем совпадения слов по типу текста и классу, без автоматического изменения меток.
    leak = Counter()
    leak_by_outcome = defaultdict(Counter)
    for row in rows:
        flags = text_leak_flags(row)
        for name, present in flags.items():
            if present:
                leak[name] += 1
                leak_by_outcome[outcome(row)][name] += 1

    # Для вложенных полей собираем все наблюдавшиеся типы, а не только тип первой строки.
    schema = {}
    for key in columns:
        observed = [r.get(key) for r in rows if key in r and r.get(key) is not None]
        types = sorted({describe_type(value) for value in observed})
        schema[key] = {
            "types": types,
            "nulls": missing[key],
            "blank_strings": blank_strings[key],
            "empty_lists": sum(isinstance(row.get(key), list) and not row[key] for row in rows),
        }

    # По одному проекту каждого класса из первых двух подходящих событий.
    # Фиксированный seed сохраняет состав проверки. Исходные строки sample остаются локальными.
    rng = random.Random(2118)
    sample = []
    for event in events:
        winners = [r for r in event_rows[event] if outcome(r) == "winner"]
        non_winners = [r for r in event_rows[event] if outcome(r) == "non_winner"]
        if winners and non_winners:
            sample.append(rng.choice(winners))
            sample.append(rng.choice(non_winners))
        if len(sample) >= MAX_DEVPOST_REQUESTS:
            break
    return {
        "n_rows": len(rows),
        "events": events,
        "event_stats": event_stats,
        "schema": schema,
        "missing": missing,
        "blank_strings": blank_strings,
        "unique_project_ids": len(id_counts),
        "duplicate_id_groups": duplicate_id_groups,
        "duplicate_url_groups": duplicate_url_groups,
        "exact_duplicate_rows": len(rows) - len(set(exact_hashes)),
        "label_counts": dict(Counter(outcome(r) for r in rows)),
        "winner_flag_result_conflicts": sum(
            not is_missing(r.get("results"))
            and r.get("is_winner") is not ("winner" in str(r.get("results")).lower())
            for r in rows
        ),
        "leak_counts": dict(leak),
        "leak_by_outcome": {k: dict(v) for k, v in leak_by_outcome.items()},
        "sample": sample,
    }


def verify_devpost(sample: list[dict]) -> list[dict]:
    """Использует кэш проверки; без него делает не более четырёх запросов Devpost."""
    if DEVPOST_CHECK_CACHE.exists():
        return json.loads(DEVPOST_CHECK_CACHE.read_text(encoding="utf-8"))
    checks = []
    for index, row in enumerate(sample[:MAX_DEVPOST_REQUESTS]):
        url = str(row.get("url") or "")
        result = {
            "project_id": row.get("project_id"),
            "hackathon": row.get("hackathon"),
            "expected": outcome(row),
            "url": url,
            "status": "not_checked",
            "observed": None,
        }
        if urllib.parse.urlsplit(url).hostname not in {"devpost.com", "www.devpost.com"}:
            result["status"] = "skipped_non_devpost_url"
            checks.append(result)
            continue
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; coursework-data-audit/1.0)"}
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                body = response.read(1_000_000).decode("utf-8", errors="replace")
                result["http_status"] = response.status
            plain = html.unescape(re.sub(r"<[^>]+>", " ", body))
            plain = re.sub(r"\s+", " ", plain).lower()
            expected = str(row.get("results") or "").strip().lower()
            result["observed"] = expected if expected and expected in plain else "not_found_in_page_text"
            result["status"] = "matched" if expected and expected in plain else "page_loaded_unverified"
        except urllib.error.HTTPError as exc:
            result["status"] = f"http_{exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            result["status"] = f"request_failed:{type(exc).__name__}"
        checks.append(result)
        if index + 1 < min(len(sample), MAX_DEVPOST_REQUESTS):
            time.sleep(1.0)
    DEVPOST_CHECK_CACHE.parent.mkdir(parents=True, exist_ok=True)
    DEVPOST_CHECK_CACHE.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    return checks


def group_fold_feasibility(event_stats: list[dict]) -> list[dict]:
    """Показывает наличие обоих известных классов по событиям, без обучения моделей."""
    result = []
    for event in event_stats:
        positive = event["winner"]
        negative = event["non_winner"]
        unknown = event["unknown_result"]
        result.append(
            {
                "held_out_hackathon": event["hackathon"],
                "held_out_winners": positive,
                "held_out_non_winners": negative,
                "held_out_unknown": unknown,
                "both_known_classes": positive > 0 and negative > 0,
            }
        )
    return result


def write_csv(stats: dict) -> None:
    """Сохраняет сводку по хакатонам; доли округляет до шести знаков."""
    fields = [
        "hackathon",
        "projects",
        "winner",
        "non_winner",
        "unknown_result",
        "winner_share_known",
        "missing_results",
        "missing_is_winner",
        "projects_with_github_links",
        "github_link_count",
        "projects_with_readme",
        "unique_readme_repositories",
        "unique_github_link_repositories",
    ]
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in stats["event_stats"]:
            out = dict(row)
            if out["winner_share_known"] is not None:
                out["winner_share_known"] = f"{out['winner_share_known']:.6f}"
            writer.writerow(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="загрузить закреплённую версию заново вместо использования кэша",
    )
    parser.add_argument("--no-devpost-check", action="store_true", help="пропустить проверку страниц Devpost")
    args = parser.parse_args()
    rows, source = get_source_rows(force=args.refresh)
    stats = audit(rows)
    checks = [] if args.no_devpost_check else verify_devpost(stats["sample"])
    stats["devpost_checks"] = checks
    write_csv(stats)
    print(
        json.dumps(
            {
                "revision": REVISION,
                "rows": stats["n_rows"],
                "unique_project_ids": stats["unique_project_ids"],
                "events": len(stats["events"]),
                "labels": stats["label_counts"],
                "exact_duplicate_rows": stats["exact_duplicate_rows"],
                "devpost_requests": len(checks),
                "cache": source["path"],
                "summary": str(CSV_PATH),
                "events_with_both_classes": sum(
                    group["both_known_classes"] for group in group_fold_feasibility(stats["event_stats"])
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
