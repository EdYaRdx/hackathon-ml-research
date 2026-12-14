"""Сбой обновления не должен уничтожить закреплённый JSONL-кэш."""

import json
from types import SimpleNamespace

import pytest

from scripts import data_audit


@pytest.fixture
def cached_source(tmp_path, monkeypatch):
    cache = tmp_path / "data/raw/snapshot.jsonl"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"previous cache\n")
    monkeypatch.setattr(data_audit, "ROOT", tmp_path)
    monkeypatch.setattr(data_audit, "CACHE", cache)
    monkeypatch.setattr(data_audit, "EXPECTED_SOURCE_ROWS", 2, raising=False)
    return cache


def response(rows, total=2):
    return {"num_rows_total": total, "rows": [{"row": row} for row in rows]}


def test_serialization_failure_preserves_previous_cache(cached_source, monkeypatch):
    monkeypatch.setattr(data_audit, "request_json", lambda url: response([{"n": 1}, {"n": 2}]))

    def serialize(row, **kwargs):
        if row["n"] == 2:
            raise RuntimeError("Ошибка сериализации")
        return json.dumps(row, **kwargs)

    monkeypatch.setattr(data_audit, "json", SimpleNamespace(dumps=serialize))
    with pytest.raises(RuntimeError, match="сериализации"):
        data_audit.get_source_rows(force=True)
    assert cached_source.read_bytes() == b"previous cache\n"
    assert list(cached_source.parent.iterdir()) == [cached_source]


def test_unexpected_revision_size_is_rejected(cached_source, monkeypatch):
    monkeypatch.setattr(data_audit, "request_json", lambda url: response([{}, {}, {}], total=3))
    with pytest.raises(RuntimeError, match="закреплён"):
        data_audit.get_source_rows(force=True)
    assert cached_source.read_bytes() == b"previous cache\n"


def test_partial_response_preserves_previous_cache(cached_source, monkeypatch):
    pages = iter([response([{"n": 1}]), response([])])
    monkeypatch.setattr(data_audit, "request_json", lambda url: next(pages))
    with pytest.raises(RuntimeError):
        data_audit.get_source_rows(force=True)
    assert cached_source.read_bytes() == b"previous cache\n"


def test_publish_failure_preserves_previous_cache(cached_source, monkeypatch):
    monkeypatch.setattr(data_audit, "request_json", lambda url: response([{}, {}]))

    def fail(source, target):
        raise OSError("Не удалось опубликовать файл")

    monkeypatch.setattr(data_audit.os, "replace", fail)
    with pytest.raises(OSError, match="опубликовать"):
        data_audit.get_source_rows(force=True)
    assert cached_source.read_bytes() == b"previous cache\n"
    assert list(cached_source.parent.iterdir()) == [cached_source]


def test_complete_response_keeps_original_jsonl_format(cached_source, monkeypatch):
    rows = [{"text": "один\u2028два", "n": 1}, {"n": 2}]
    monkeypatch.setattr(data_audit, "request_json", lambda url: response(rows))
    actual, info = data_audit.get_source_rows(force=True)
    assert actual == rows and info["cache"] is False
    assert cached_source.read_text(encoding="utf-8") == "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    assert list(cached_source.parent.iterdir()) == [cached_source]
