"""Недоверенные архивы проверяются без сети и исполнения исходников."""

import io
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import graph_corpus_inputs

    return graph_corpus_inputs


def archive(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
        for name, payload, kind in entries:
            item = tarfile.TarInfo(name)
            item.type = kind
            item.size = len(payload) if kind == tarfile.REGTYPE else 0
            if kind == tarfile.SYMTYPE:
                item.linkname = "../../outside.py"
            bundle.addfile(item, io.BytesIO(payload) if item.size else None)
    return stream.getvalue()


def test_source_archive_stages_bytes_without_running_code(tmp_path, corpus):
    payload = b"raise RuntimeError('source must never run')\n"
    data = archive(
        [
            ("repo/main.py", payload, tarfile.REGTYPE),
            ("repo/node_modules/dependency.js", b"ignored", tarfile.REGTYPE),
        ]
    )
    root = tmp_path / "source"
    result = corpus.stage_archive(data, root)
    assert result["staged_source_files"] == 1
    assert result["staged_bytes"] == len(payload)
    assert (root / "main.py").read_bytes() == payload
    assert not (root / "node_modules").exists()


@pytest.mark.parametrize(
    "name,kind,reason",
    [
        ("repo/../outside.py", tarfile.REGTYPE, "unsafe_archive_path"),
        ("repo/C:/outside.py", tarfile.REGTYPE, "unsafe_archive_path"),
        ("repo/CON.py", tarfile.REGTYPE, "unsafe_archive_path"),
        ("repo/link.py", tarfile.SYMTYPE, "archive_nonregular_source"),
        ("repo/.gitmodules", tarfile.REGTYPE, "archive_has_submodules"),
    ],
)
def test_unsafe_archive_is_rejected(tmp_path, name, kind, reason, corpus):
    with pytest.raises(corpus.Excluded, match=reason):
        corpus.stage_archive(archive([(name, b"pass\n", kind)]), tmp_path / "source")
    assert not (tmp_path / "outside.py").exists()


def test_case_insensitive_archive_collision_is_rejected(tmp_path, corpus):
    data = archive([(f"repo/{name}", b"pass\n", tarfile.REGTYPE) for name in ("Main.py", "main.py")])
    with pytest.raises(corpus.Excluded, match="archive_path_collision"):
        corpus.stage_archive(data, tmp_path / "source")


def test_archive_source_budget_is_enforced_before_writing(tmp_path, monkeypatch, corpus):
    monkeypatch.setattr(corpus, "FILE_CAP", 2)
    with pytest.raises(corpus.Excluded, match="source_size_or_file_cap"):
        corpus.stage_archive(archive([("repo/main.py", b"pass\n", tarfile.REGTYPE)]), tmp_path / "source")
    assert not (tmp_path / "source/main.py").exists()


@pytest.mark.parametrize("date,accepted", [("2025-01-01T00:00:00Z", True), ("2025-01-03T00:00:00Z", False)])
def test_commit_selection_checks_committer_date(tmp_path, monkeypatch, date, accepted, corpus):
    boundary = {"cutoff_utc": "2025-01-02T00:00:00Z"}
    response = [{"sha": "a" * 40, "commit": {"author": {"date": date}, "committer": {"date": date}}}]
    monkeypatch.setattr(corpus, "github", lambda *args: response)
    if accepted:
        result = corpus.pick_commit("owner/repo", boundary, "2024-01-01T00:00:00Z")
        assert result["historical_eligible"]
        assert not result["strict_eligible"]
        assert result["public_by_cutoff"] == "unverified"
    else:
        with pytest.raises(corpus.Excluded, match="invalid_commit_response"):
            corpus.pick_commit("owner/repo", boundary, "2024-01-01T00:00:00Z")
