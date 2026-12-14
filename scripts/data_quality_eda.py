#!/usr/bin/env python3
"""Разведочный анализ локального датасета после аудита.

Готовит аналитическую таблицу, агрегаты и графики. Тексты и отдельные записи
остаются в data/. Проверка ссылок ограничена выборкой из 16 проектов.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from hackathon_ml.data.snapshot import REVISION, known_outcome, read_jsonl, readme_repos

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / f"devpost-hacks-{REVISION}.jsonl"
LINK_CACHE = ROOT / "data" / "raw" / f"eda-link-checks-{REVISION}.json"
OUT = ROOT / "data" / "processed"
EDA_RESULTS = ROOT / "results" / "eda"
LINK_SUMMARY_CSV = EDA_RESULTS / "eda_link_check_summary.csv"
MAX_SAMPLE_PROJECTS = 100
SAMPLE_PER_CLASS_EVENT = 1  # 8 событий по 2 класса — не более 16 проектов
REQUEST_DELAY_SECONDS = 1.0

ANALYTICAL_FIELDS = [
    "project_id",
    "hackathon",
    "outcome",
    "built_with_count",
    "description_chars",
    "description_words",
    "tagline_chars",
    "tagline_words",
    "github_url_present",
    "github_url_count",
    "unique_github_repositories",
    "readme_record_present",
    "readme_content_present",
    "unique_readme_repositories",
    "video_link_present",
    "github_readme_video_all",
]


def read_rows() -> list[dict]:
    """Читает закреплённый JSONL; при отсутствии файла предлагает запустить аудит."""
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Не найден JSONL закреплённой версии: {SOURCE}. Запустите scripts/data_audit.py"
        )
    return read_jsonl(SOURCE)


def outcome(row: dict) -> str | None:
    return known_outcome(row)


def text(value) -> str:
    return value if isinstance(value, str) else ""


def is_github_url(value) -> bool:
    try:
        parsed = urllib.parse.urlsplit(str(value).strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and (host == "github.com" or host.endswith(".github.com"))


def normalized_github_repos(row: dict) -> set[str]:
    """Извлекает уникальные owner/repo из HTTP(S)-ссылок на GitHub."""
    repos = set()
    for value in row.get("other_links") or []:
        try:
            parsed = urllib.parse.urlsplit(str(value).strip())
        except ValueError:
            continue
        host = (parsed.hostname or "").lower()
        if host != "github.com" and not host.endswith(".github.com"):
            continue
        if parsed.scheme not in {"http", "https"}:
            continue
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[0].lower() not in {"topics", "orgs", "features", "settings", "sponsors"}:
            repos.add(f"{parts[0].lower()}/{parts[1].removesuffix('.git').lower()}")
    return repos


def normalized_technologies(row: dict) -> set[str]:
    """Нормализует теги для описательной статистики, без ML-фильтра по исходам."""
    return {str(value).strip().casefold() for value in (row.get("built_with") or []) if str(value).strip()}


def make_project(row: dict) -> dict:
    """Преобразует одну запись в метку, характеристики и локальные материалы для EDA."""
    github_repos = normalized_github_repos(row)
    readmes = row.get("readmes") or []
    has_readme_record = bool(readmes)
    usable_readme_repos = readme_repos(row)
    has_readme_content = bool(usable_readme_repos)
    has_readme_any_content = any(text((item or {}).get("content")).strip() for item in readmes)
    has_readme_any_repo = any(str((item or {}).get("repo") or "").strip() for item in readmes)
    github_urls = [str(value).strip() for value in (row.get("other_links") or []) if is_github_url(value)]
    video_url = text(row.get("video_link")).strip()
    # None и пустой текст дают пропуск длины, а не ноль символов.
    description_raw = row.get("description")
    tagline_raw = row.get("tagline")
    description_missing = description_raw is None or (
        isinstance(description_raw, str) and not description_raw.strip()
    )
    tagline_missing = tagline_raw is None or (isinstance(tagline_raw, str) and not tagline_raw.strip())
    description = text(description_raw)
    tagline = text(tagline_raw)
    technologies = normalized_technologies(row)
    return {
        "project_id": str(row.get("project_id") or ""),
        "hackathon": str(row.get("hackathon") or ""),
        "outcome": outcome(row),
        "built_with_count": len(technologies),
        "description_chars": None if description_missing else len(description),
        "description_words": None if description_missing else len(description.split()),
        "tagline_chars": None if tagline_missing else len(tagline),
        "tagline_words": None if tagline_missing else len(tagline.split()),
        "github_url_present": bool(github_urls),
        "github_url_count": len(github_urls),
        "unique_github_repositories": len(github_repos),
        "readme_record_present": has_readme_record,
        "readme_any_content": has_readme_any_content,
        "readme_any_repo": has_readme_any_repo,
        "readme_content_present": has_readme_content,
        "unique_readme_repositories": len(usable_readme_repos),
        "video_link_present": bool(video_url),
        "github_readme_video_all": bool(github_urls and has_readme_content and video_url),
        "technologies": technologies,
        "github_urls": github_urls,
        "video_url": video_url,
        "source": row,  # Нужен для проверок; analytical_rows не переносит его в CSV.
    }


def percentile(values: list[int | float | None], q: float) -> int | float | None:
    """Возвращает квантиль методом ближайшего ранга, пропуская None."""
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def mean(values: list[int | float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return sum(observed) / len(observed) if observed else None


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(rows: list[dict], projects: list[dict]) -> dict:
    """Возвращает сводки событий, технологий, материалов и длин текстов."""
    # Неизвестные исходы исключаются из сравнений классов, но остаются в аудите README.
    known = [item for item in projects if item["outcome"] is not None]
    events = sorted({item["hackathon"] for item in known})
    event_summary = []
    # Две группировки строятся за один проход и используются в нескольких сводках.
    projects_by_event = defaultdict(list)
    known_by_outcome = defaultdict(list)
    for project in known:
        projects_by_event[project["hackathon"]].append(project)
        known_by_outcome[project["outcome"]].append(project)
    for event in events:
        subset = projects_by_event[event]
        winners = [p for p in subset if p["outcome"] == "winner"]
        non_winners = [p for p in subset if p["outcome"] == "non_winner"]
        counts = Counter(p["outcome"] for p in subset)
        event_summary.append(
            {
                "hackathon": event,
                "projects": len(subset),
                "winners": counts["winner"],
                "non_winners": counts["non_winner"],
                "winner_share": rate(counts["winner"], len(subset)),
                "github_url_projects": sum(p["github_url_present"] for p in subset),
                "github_url_share": rate(sum(p["github_url_present"] for p in subset), len(subset)),
                "readme_records": sum(p["readme_record_present"] for p in subset),
                "readme_content_projects": sum(p["readme_content_present"] for p in subset),
                "video_projects": sum(p["video_link_present"] for p in subset),
                "github_readme_projects": sum(
                    p["github_url_present"] and p["readme_content_present"] for p in subset
                ),
                "all_three_projects": sum(p["github_readme_video_all"] for p in subset),
                "mean_technology_count_winner": mean([p["built_with_count"] for p in winners]),
                "mean_technology_count_non_winner": mean([p["built_with_count"] for p in non_winners]),
                "median_description_chars_winner": percentile([p["description_chars"] for p in winners], 0.5),
                "median_description_chars_non_winner": percentile(
                    [p["description_chars"] for p in non_winners], 0.5
                ),
                "median_tagline_chars_winner": percentile([p["tagline_chars"] for p in winners], 0.5),
                "median_tagline_chars_non_winner": percentile([p["tagline_chars"] for p in non_winners], 0.5),
            }
        )

    # Частоты считаются на уровне проектов: повтор тега внутри проекта уже удалён.
    technology_stats = Counter()
    technology_by_outcome: dict[str, Counter] = defaultdict(Counter)
    technology_counts_by_outcome = Counter(p["outcome"] for p in known)
    for project in known:
        for technology in project["technologies"]:
            technology_stats[technology] += 1
            technology_by_outcome[project["outcome"]][technology] += 1
    technology_summary = []
    for technology, total in sorted(technology_stats.items(), key=lambda item: (-item[1], item[0])):
        winner_n = technology_by_outcome["winner"][technology]
        non_winner_n = technology_by_outcome["non_winner"][technology]
        technology_summary.append(
            {
                "technology": technology,
                "project_count": total,
                "winner_projects": winner_n,
                "non_winner_projects": non_winner_n,
                "winner_prevalence": rate(winner_n, technology_counts_by_outcome["winner"]),
                "non_winner_prevalence": rate(non_winner_n, technology_counts_by_outcome["non_winner"]),
                "prevalence_difference_winner_minus_non_winner": (
                    rate(winner_n, technology_counts_by_outcome["winner"])
                    - rate(non_winner_n, technology_counts_by_outcome["non_winner"])
                ),
            }
        )

    # Все восемь комбинаций наличия GitHub, README и видео, включая пустые группы.
    intersection_counts = Counter()
    for project in known:
        key = (
            project["github_url_present"],
            project["readme_content_present"],
            project["video_link_present"],
        )
        intersection_counts[(key, project["outcome"])] += 1
    intersections = []
    for key in sorted(
        (github, readme, video)
        for github in (False, True)
        for readme in (False, True)
        for video in (False, True)
    ):
        winner_n = intersection_counts[(key, "winner")]
        non_winner_n = intersection_counts[(key, "non_winner")]
        intersections.append(
            {
                "github_url_present": key[0],
                "readme_content_present": key[1],
                "video_link_present": key[2],
                "projects": winner_n + non_winner_n,
                "winners": winner_n,
                "non_winners": non_winner_n,
                "winner_share": rate(winner_n, winner_n + non_winner_n),
            }
        )

    # Квантили считаются по наблюдаемым длинам; число пропусков сохраняется отдельно.
    text_summary = []
    for label in ("winner", "non_winner"):
        subset = known_by_outcome[label]
        for feature in ("description_chars", "description_words", "tagline_chars", "tagline_words"):
            values = [item[feature] for item in subset]
            observed_values = [value for value in values if value is not None]
            text_summary.append(
                {
                    "outcome": label,
                    "measure": feature,
                    "projects": len(values),
                    "observed": len(observed_values),
                    "missing": len(values) - len(observed_values),
                    "mean": mean(values),
                    "p50": percentile(values, 0.5),
                    "p75": percentile(values, 0.75),
                    "p90": percentile(values, 0.9),
                    "maximum": max(observed_values) if observed_values else None,
                }
            )

    github_readme = [p for p in known if p["github_url_present"] and p["readme_content_present"]]
    github_readme_by_event = []
    for event in events:
        subset = [p for p in github_readme if p["hackathon"] == event]
        counts = Counter(p["outcome"] for p in subset)
        github_readme_by_event.append(
            {
                "hackathon": event,
                "projects": len(subset),
                "winners": counts["winner"],
                "non_winners": counts["non_winner"],
            }
        )

    # Наличие записи README и наличие пригодного текста — разные показатели.
    readme_all = [p for p in projects if p["readme_record_present"]]
    readme_nonempty = [p for p in projects if p["readme_content_present"]]
    empty_readme_records = [p for p in readme_all if not p["readme_content_present"]]
    readme_unusable_reasons = Counter()
    for project in empty_readme_records:
        if not project["readme_any_content"]:
            reason = "no non-empty content"
        elif not project["readme_any_repo"]:
            reason = "no repo identifier"
        else:
            reason = "repo and content not paired in one entry"
        readme_unusable_reasons[reason] += 1
    readme_any_content_count = sum(p["readme_any_content"] for p in projects)
    readme_any_repo_count = sum(p["readme_any_repo"] for p in projects)
    github_row_total = sum(p["github_url_present"] for p in projects)
    technology_count_distribution = []
    tech_count_counts = {
        label: Counter(p["built_with_count"] for p in known_by_outcome[label])
        for label in ("winner", "non_winner")
    }
    for k in sorted(set(tech_count_counts["winner"]) | set(tech_count_counts["non_winner"])):
        technology_count_distribution.append(
            {
                "built_with_count": k,
                "winner_projects": tech_count_counts["winner"][k],
                "non_winner_projects": tech_count_counts["non_winner"][k],
            }
        )

    return {
        "n_source": len(rows),
        "n_known": len(known),
        "n_unknown": len(rows) - len(known),
        "projects": known,
        "events": event_summary,
        "technology_summary": technology_summary,
        "intersections": intersections,
        "text_summary": text_summary,
        "github_readme": github_readme,
        "github_readme_by_event": github_readme_by_event,
        "github_projects_source_all": github_row_total,
        "readme_record_count_all": len(readme_all),
        "readme_content_count_all": len(readme_nonempty),
        "readme_any_content_count_all": readme_any_content_count,
        "readme_any_repo_count_all": readme_any_repo_count,
        "empty_readme_records_all": len(empty_readme_records),
        "readme_unusable_reasons": dict(readme_unusable_reasons),
        "readme_record_count_known": sum(p["readme_record_present"] for p in known),
        "readme_content_count_known": sum(p["readme_content_present"] for p in known),
        "technology_count_distribution": technology_count_distribution,
        "technology_by_outcome": technology_by_outcome,
        "technology_n_by_outcome": technology_counts_by_outcome,
        "known_by_outcome": known_by_outcome,
    }


def analytical_rows(projects: list[dict]) -> list[dict]:
    """Выбирает поля локальной аналитической таблицы, преобразуя bool в 0/1."""
    # Явный список исключает source и URL. Работа O(NK): N проектов, K выбранных полей.
    rows = []
    for project in projects:
        row = {}
        for field in ANALYTICAL_FIELDS:
            value = project[field]
            row[field] = int(value) if isinstance(value, bool) else value
        rows.append(row)
    return rows


def build_stratified_sample(projects: list[dict]) -> list[dict]:
    """Выбирает по одному winner и non_winner каждого события с фиксированным seed."""
    rng = random.Random(2118)
    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for project in projects:
        by_stratum[(project["hackathon"], project["outcome"])].append(project)
    sample = []
    for event in sorted({key[0] for key in by_stratum}):
        for label in ("winner", "non_winner"):
            group = sorted(by_stratum[(event, label)], key=lambda p: p["project_id"])
            if group:
                sample.append(rng.choice(group))
    if len(sample) > MAX_SAMPLE_PROJECTS:
        raise RuntimeError("Стратифицированная выборка превышает предел в 100 проектов")
    return sample


def host_category(url: str, link_type: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if link_type == "github":
        return "github.com"
    if host in {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }:
        return "youtube"
    if host in {"vimeo.com", "www.vimeo.com", "player.vimeo.com"}:
        return "vimeo"
    return host or "unknown-host"


def check_one_url(url: str, link_type: str, project: dict) -> dict:
    """Проверяет ответ на один HEAD-запрос, не скачивая содержимое ресурса."""
    parsed = urllib.parse.urlsplit(url)
    record = {
        "project_id": project["project_id"],
        "hackathon": project["hackathon"],
        "outcome": project["outcome"],
        "link_type": link_type,
        "host_category": host_category(url, link_type),
        "status": "not_checked",
    }
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        record["status"] = "invalid_url"
        return record
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={
            "User-Agent": "hackathon-ml-coursework-eda/1.0",
            "Accept": "*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            record["status"] = f"http_{response.status}"
            record["final_host_category"] = host_category(response.geturl(), link_type)
    except urllib.error.HTTPError as exc:
        record["status"] = f"http_{exc.code}"
        exc.close()
    except urllib.error.URLError as exc:
        record["status"] = f"network_error:{type(exc.reason).__name__}"
    except (TimeoutError, OSError) as exc:
        record["status"] = f"network_error:{type(exc).__name__}"
    return record


def perform_link_checks(projects: list[dict], refresh: bool, skip: bool) -> tuple[list[dict], int]:
    """Возвращает проверки ссылок и размер выборки, переиспользуя кэш.

    При skip запросов нет. Без индивидуального кэша используется лишь
    сохранённая агрегированная сводка; URL и project_id не восстанавливаются.
    """
    if LINK_CACHE.exists() and (skip or not refresh):
        cached = json.loads(LINK_CACHE.read_text(encoding="utf-8"))
        return cached["checks"], int(cached["sample_projects"])
    if skip:
        if LINK_SUMMARY_CSV.exists():
            with LINK_SUMMARY_CSV.open(newline="", encoding="utf-8-sig") as f:
                checks = [
                    {
                        "link_type": row["link_type"],
                        "host_category": row["host_category"],
                        "status": row["status"],
                    }
                    for row in csv.DictReader(f)
                    for _ in range(int(row["checks"]))
                ]
            return checks, len(build_stratified_sample(projects))
        return [], 0
    sample = build_stratified_sample(projects)
    checks = []
    for project in sample:
        urls = []
        if project["github_urls"]:
            urls.append(("github", project["github_urls"][0]))
        if project["video_url"]:
            urls.append(("video", project["video_url"]))
        for link_type, url in urls:
            if checks:
                time.sleep(REQUEST_DELAY_SECONDS)
            checks.append(check_one_url(url, link_type, project))
    LINK_CACHE.parent.mkdir(parents=True, exist_ok=True)
    LINK_CACHE.write_text(
        json.dumps(
            {"revision": REVISION, "sample_projects": len(sample), "checks": checks},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return checks, len(sample)


def summarize_link_checks(checks: list[dict]) -> list[dict]:
    counts = Counter((item["link_type"], item["host_category"], item["status"]) for item in checks)
    return [
        {"link_type": kind, "host_category": host, "status": status, "checks": count}
        for (kind, host, status), count in sorted(counts.items())
    ]


def feature_inventory(summary: dict) -> dict:
    """Считает пропуски и совпадения слов о наградах для сводки терминала."""
    known_n = summary["n_known"]
    known_projects = summary["projects"]
    missing_built_with = sum(project["source"].get("built_with") is None for project in known_projects)
    missing_description = sum(project["description_chars"] is None for project in known_projects)
    missing_tagline = sum(project["tagline_chars"] is None for project in known_projects)
    pattern = re.compile(
        r"\b(winner|winning|won|award(?:ed)?|prize|first place|second place|third place|finalist)\b", re.I
    )
    lexical_description = sum(
        bool(
            pattern.search(
                " ".join(text(p["source"].get(key)) for key in ("title", "tagline", "description"))
            )
        )
        for p in summary["projects"]
    )
    lexical_readme = sum(
        any(pattern.search(text((item or {}).get("content"))) for item in (p["source"].get("readmes") or []))
        for p in summary["projects"]
    )
    return {
        "missing_share_known": {
            "built_with": missing_built_with / known_n,
            "description": missing_description / known_n,
            "tagline": missing_tagline / known_n,
        },
        "description_keyword_projects": lexical_description,
        "readme_keyword_projects": lexical_readme,
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def svg_text(x: float, y: float, value: str, cls: str = "", size: int = 14, anchor: str = "start") -> str:
    safe = html.escape(str(value), quote=True)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}">{safe}</text>'
    )


def write_svg(path: Path, width: int, height: int, title: str, body: str) -> None:
    style = "text{font-family:system-ui,sans-serif;fill:#111827;paint-order:stroke;stroke:#fff;stroke-width:2px;stroke-linejoin:round}.muted{fill:#64748b}.winner{fill:#2563eb}.nonwinner{fill:#d97706}.axis{stroke:#94a3b8;stroke-width:1}.track{fill:#cbd5e1;opacity:.45}"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title, quote=True)}">'
        f"<style>{style}</style>{svg_text(24, 30, title, size=20)}{body}</svg>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def chart_events(events: list[dict]) -> None:
    width, height, x0, chart_w, row_h = 900, 430, 260, 440, 38
    body = [svg_text(x0, 60, "Доля победителей среди проектов с известным исходом", "muted", 13)]
    for i, row in enumerate(events):
        y = 88 + i * row_h
        share = row["winner_share"] or 0
        body.append(svg_text(x0 - 14, y + 5, row["hackathon"], "", 13, "end"))
        body.append(f'<rect x="{x0}" y="{y - 10}" width="{chart_w}" height="17" rx="4" class="track"/>')
        body.append(
            f'<rect x="{x0}" y="{y - 10}" width="{chart_w * share / 0.35:.1f}" height="17" rx="4" class="winner"/>'
        )
        body.append(
            svg_text(x0 + chart_w + 12, y + 5, f"{share:.1%}  ({row['winners']}/{row['projects']})", "", 13)
        )
    body.append(
        svg_text(
            x0, height - 20, "На момент сбора итоги HackTech 2026 ещё не были опубликованы.", "muted", 12
        )
    )
    write_svg(
        EDA_RESULTS / "eda_event_winner_share.svg",
        width,
        height,
        "Доля победителей по хакатонам",
        "".join(body),
    )


def chart_technologies(technology_summary: list[dict], total_known: int) -> None:
    top = technology_summary[:12]
    width, height, x0, chart_w = 980, 130 + 38 * len(top), 250, 420
    body = [
        svg_text(x0, 60, "Доля проектов с тегом внутри каждого класса", "muted", 13),
        svg_text(x0, 82, "Победители", "winner", 12),
        svg_text(x0 + 100, 82, "Остальные", "nonwinner", 12),
    ]
    for i, row in enumerate(top):
        y = 110 + i * 38
        win_rate, non_rate = row["winner_prevalence"], row["non_winner_prevalence"]
        body.append(svg_text(x0 - 14, y + 7, row["technology"], "", 13, "end"))
        body.append(
            f'<rect x="{x0}" y="{y - 7}" width="{chart_w * win_rate / 0.8:.1f}" height="11" rx="3" class="winner"/>'
        )
        body.append(
            f'<rect x="{x0}" y="{y + 7}" width="{chart_w * non_rate / 0.8:.1f}" height="11" rx="3" class="nonwinner"/>'
        )
        body.append(
            svg_text(
                x0 + chart_w + 10,
                y + 3,
                f"Победители {win_rate:.1%}, n={row['winner_projects']}",
                "muted",
                11,
            )
        )
        body.append(
            svg_text(
                x0 + chart_w + 10,
                y + 17,
                f"Остальные {non_rate:.1%}, n={row['non_winner_projects']}",
                "muted",
                11,
            )
        )
    body.append(svg_text(x0, height - 14, f"Самые частые теги среди {total_known} проектов.", "muted", 12))
    write_svg(
        EDA_RESULTS / "eda_top_technologies.svg",
        width,
        height,
        "Распространённость технологий по классам",
        "".join(body),
    )


def chart_availability(intersections: list[dict]) -> None:
    ordered = sorted(
        intersections,
        key=lambda r: (
            r["projects"],
            r["github_url_present"],
            r["readme_content_present"],
            r["video_link_present"],
        ),
    )
    width, height, x0, chart_w, row_h = 940, 80 + 35 * len(ordered), 270, 460, 35
    body = [svg_text(x0, 60, "Число проектов по сочетаниям материалов", "muted", 13)]
    for i, row in enumerate(ordered):
        label = f"GitHub {'+' if row['github_url_present'] else '−'} / README {'+' if row['readme_content_present'] else '−'} / Видео {'+' if row['video_link_present'] else '−'}"
        y = 91 + i * row_h
        body.append(svg_text(x0 - 14, y + 5, label, "", 13, "end"))
        body.append(
            f'<rect x="{x0}" y="{y - 9}" width="{chart_w * row["projects"] / max(1, max(x["projects"] for x in ordered)):.1f}" height="18" rx="4" class="track"/>'
        )
        body.append(
            svg_text(
                x0 + chart_w + 12,
                y + 5,
                f"{row['projects']} (победители {row['winners']}, остальные {row['non_winners']})",
                "",
                12,
            )
        )
    write_svg(
        EDA_RESULTS / "eda_link_coverage.svg", width, height, "Доступность ссылок и материалов", "".join(body)
    )


def chart_lengths(text_summary: list[dict]) -> None:
    data = [row for row in text_summary if row["measure"] in {"description_chars", "tagline_chars"}]
    width, height, x0, chart_w = 900, 250, 250, 450
    maxval = max((row["p50"] or 0 for row in data), default=1)
    body = [svg_text(x0, 60, "Медианная длина в символах, единая шкала", "muted", 13)]
    for i, row in enumerate(data):
        y = 100 + i * 42
        measure = "Описание" if row["measure"] == "description_chars" else "Слоган"
        outcome_label = "победители" if row["outcome"] == "winner" else "остальные"
        label = f"{measure} / {outcome_label}"
        barcls = "winner" if row["outcome"] == "winner" else "nonwinner"
        body.append(svg_text(x0 - 14, y + 5, label, "", 13, "end"))
        body.append(
            f'<rect x="{x0}" y="{y - 9}" width="{chart_w * (row["p50"] or 0) / maxval:.1f}" height="18" rx="4" class="{barcls}"/>'
        )
        body.append(
            svg_text(
                x0 + chart_w + 12,
                y + 5,
                f"p50={row['p50']}  p90={row['p90']}  наблюдений={row['observed']}",
                "",
                12,
            )
        )
    write_svg(
        EDA_RESULTS / "eda_text_lengths.svg",
        width,
        height,
        "Длина описания и слогана по классам",
        "".join(body),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-link-checks",
        action="store_true",
        help="повторить HEAD-проверки той же выборки из 16 проектов",
    )
    parser.add_argument(
        "--skip-link-checks",
        action="store_true",
        help="не отправлять HTTP-запросы; использовать имеющийся кэш",
    )
    args = parser.parse_args()
    raw = read_rows()
    projects_all = [make_project(row) for row in raw]
    project_ids = [project["project_id"] for project in projects_all]
    if any(not project_id for project_id in project_ids) or len(project_ids) != len(set(project_ids)):
        raise RuntimeError("В каждой строке источника нужен непустой уникальный project_id")
    projects = [project for project in projects_all if project["outcome"] is not None]
    summary = summarize(raw, projects_all)
    if len(projects) != 2161:
        raise RuntimeError(f"В выборке с известным исходом {len(projects)} строк. Ожидалось 2161")

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "analytical_projects.csv", analytical_rows(projects), ANALYTICAL_FIELDS)

    event_fields = list(summary["events"][0])
    write_csv(EDA_RESULTS / "eda_event_summary.csv", summary["events"], event_fields)
    tech_fields = list(summary["technology_summary"][0])
    write_csv(EDA_RESULTS / "eda_technology_summary.csv", summary["technology_summary"], tech_fields)
    write_csv(
        EDA_RESULTS / "eda_technology_count_distribution.csv",
        summary["technology_count_distribution"],
        ["built_with_count", "winner_projects", "non_winner_projects"],
    )
    write_csv(
        EDA_RESULTS / "eda_availability_intersections.csv",
        summary["intersections"],
        [
            "github_url_present",
            "readme_content_present",
            "video_link_present",
            "projects",
            "winners",
            "non_winners",
            "winner_share",
        ],
    )
    write_csv(
        EDA_RESULTS / "eda_text_length_summary.csv",
        summary["text_summary"],
        ["outcome", "measure", "projects", "observed", "missing", "mean", "p50", "p75", "p90", "maximum"],
    )
    write_csv(
        EDA_RESULTS / "eda_github_readme_by_event.csv",
        summary["github_readme_by_event"],
        ["hackathon", "projects", "winners", "non_winners"],
    )

    checks, sample_n = perform_link_checks(projects, args.refresh_link_checks, args.skip_link_checks)
    write_csv(
        LINK_SUMMARY_CSV, summarize_link_checks(checks), ["link_type", "host_category", "status", "checks"]
    )

    chart_events(summary["events"])
    chart_technologies(summary["technology_summary"], summary["n_known"])
    chart_availability(summary["intersections"])
    chart_lengths(summary["text_summary"])
    print(
        json.dumps(
            {
                "revision": REVISION,
                "source_rows": len(raw),
                "analytical_projects": len(projects),
                "winners": sum(p["outcome"] == "winner" for p in projects),
                "non_winners": sum(p["outcome"] == "non_winner" for p in projects),
                "events": len(summary["events"]),
                "github_readme_projects": len(summary["github_readme"]),
                "readme_records_all": summary["readme_record_count_all"],
                "readme_content_all": summary["readme_content_count_all"],
                "empty_readme_records_all": summary["empty_readme_records_all"],
                "link_sample_projects": sample_n,
                "link_checks": len(checks),
                "feature_checks": feature_inventory(summary),
                "results": str(EDA_RESULTS),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
