"""Deterministic Devpost candidates and bounded, static GitHub inputs."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
import gzip
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from graph_features import EXCLUDED, SUFFIXES
from hackathon_ml.data.snapshot import known_outcome, read_jsonl

MIB = 1024**2
ARCHIVE_CAP = 24 * MIB
EXPANDED_CAP = 160 * MIB
SOURCE_CAP = 8 * MIB
FILE_CAP = 1 * MIB
MEMBER_CAP = 25_000
SOURCE_FILE_CAP = 400
REPO_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,38}/[a-z0-9_.-]{1,100}\Z", re.I | re.ASCII)
SHA = re.compile(r"[0-9a-f]{40}\Z")
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"{stem}{i}" for stem in ("COM", "LPT") for i in "123456789¹²³")}
URL_NAMESPACES = {"about", "apps", "collections", "contact", "events", "explore", "features", "gist", "issues",
                  "login", "marketplace", "new", "notifications", "orgs", "pricing", "pulls", "search", "settings",
                  "site", "sponsors", "topics", "trending", "users"}
CONFIG_FILES = {"package.json", "tsconfig.json", "jsconfig.json"}


class Excluded(Exception):
    def __init__(self, reason: str, *, retryable: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


@dataclass(frozen=True)
class Candidate:
    project_id: str
    hackathon: str
    outcome: str
    repos: tuple[str, ...]


def repo_slug(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        return None
    parts = parsed.path.lstrip("/").split("/", 2)
    if len(parts) < 2:
        return None
    owner, repo = (unquote(part).lower() for part in parts[:2])
    slug = f"{owner}/{repo.removesuffix('.git')}"
    if owner not in URL_NAMESPACES and repo not in {".", "..", ".git"} and REPO_NAME.fullmatch(slug):
        return slug
    return None


def load_candidates(path: Path) -> tuple[list[Candidate], dict[str, list[Candidate]], list[Candidate]]:
    groups = defaultdict(list)
    owners = defaultdict(list)
    labeled = []
    seen = set()
    for row in read_jsonl(path):
        project_id = row["project_id"]
        if not project_id or project_id in seen:
            raise ValueError("Pinned dataset requires unique nonempty project IDs")
        seen.add(project_id)
        outcome = known_outcome(row)
        if outcome is None:
            continue
        repos = tuple(sorted({slug for value in row["other_links"] if (slug := repo_slug(value))}))
        candidate = Candidate(project_id, row["hackathon"], outcome, repos)
        labeled.append(candidate)
        if repos:
            groups[candidate.hackathon].append(candidate)
        for slug in repos:
            owners[slug].append(candidate)
    queues = deque(deque(sorted(rows, key=lambda row: (
        sha256(f"graph-corpus-v1\0{row.project_id}".encode()).digest(), row.project_id)))
        for _, rows in sorted(groups.items()))
    ordered = []
    while queues:
        queue = queues.popleft()
        ordered.append(queue.popleft())
        if queue:
            queues.append(queue)
    return ordered, dict(owners), labeled


def utc(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Timestamp must include UTC offset")
    return result


def github(endpoint: str, fields: dict[str, str] | None = None):
    cmd = ["gh", "api", "--hostname", "github.com", "--method", "GET", endpoint]
    for key, value in (fields or {}).items():
        cmd.extend(("-f", f"{key}={value}"))
    for attempt in range(3):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=22, check=False)
        except subprocess.TimeoutExpired:
            code, transient = "github_timeout", True
        else:
            if proc.returncode == 0:
                return json.loads(proc.stdout)
            error = proc.stderr.lower()
            status = re.search(rb"http (\d{3})", error)
            http = int(status[1]) if status else 0
            limited = http == 429 or http == 403 and b"rate limit" in error
            code = ("github_rate_limited" if limited else "github_inaccessible" if http in {403, 404, 451}
                    else "github_empty_repository" if http == 409 else f"github_http_{http}" if http
                    else "github_cli_failed")
            transient = limited or http in {0, 408, 500, 502, 503, 504}
        if not transient or attempt == 2:
            raise Excluded(code, retryable=transient)
        time.sleep(2**attempt)
    raise AssertionError("bounded GitHub attempts exhausted without a result")


def pick_commit(slug: str, boundary: dict, created: str) -> dict:
    cutoff = boundary["cutoff_utc"]
    endpoint = f"repos/{slug}/commits"
    historic = github(endpoint, {"per_page": "1", "until": cutoff}) if cutoff else []
    commits = historic or github(endpoint, {"per_page": "1"})
    if not commits:
        raise Excluded("github_empty_repository")
    commit = commits[0]
    revision = commit["sha"]
    author = commit["commit"]["author"]["date"]
    committer = commit["commit"]["committer"]["date"]
    if not SHA.fullmatch(revision) or historic and utc(committer) > utc(cutoff):
        raise Excluded("invalid_commit_response")
    dated = bool(historic)
    historical = dated and utc(created) <= utc(cutoff)
    evidence = ("dated_commit_current_default_lineage" if historical else "repo_created_after_cutoff" if dated
                else "no_commit_by_cutoff" if cutoff else "no_confirmed_cutoff")
    return {"sha": revision, "author_date": author, "committer_date": committer,
            "historical_commit_found": dated, "historical_eligible": historical,
            "availability_evidence": evidence, "strict_eligible": False,
            "public_by_cutoff": "unverified", "snapshot_policy": "commits_current_default_branch"}


class CodeloadOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        location = urlsplit(newurl)
        if location.scheme != "https" or location.netloc != "codeload.github.com":
            raise Excluded("unexpected_archive_redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_archive(slug: str, revision: str) -> bytearray:
    request = Request(f"https://codeload.github.com/{slug}/tar.gz/{revision}",
                      headers={"User-Agent": "hackathon-ml-research/Graphify"})
    opener = build_opener(CodeloadOnly)
    for attempt in range(2):
        try:
            with opener.open(request, timeout=9) as response:
                if int(response.headers.get("Content-Length", 0)) > ARCHIVE_CAP:
                    raise Excluded("archive_compressed_cap")
                archive = bytearray()
                deadline = time.monotonic() + 18
                while len(archive) <= ARCHIVE_CAP:
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    chunk = response.read1(min(MIB, ARCHIVE_CAP + 1 - len(archive)))
                    if not chunk:
                        break
                    archive.extend(chunk)
            if len(archive) > ARCHIVE_CAP:
                raise Excluded("archive_compressed_cap")
            return archive
        except HTTPError as exc:
            reason, transient = f"archive_http_{exc.code}", exc.code in {408, 429, 500, 502, 503, 504}
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            reason, transient = "archive_transport_error", True
        if not transient or attempt == 1:
            raise Excluded(reason, retryable=transient) from None
        time.sleep(2**attempt)
    raise AssertionError("bounded archive attempts exhausted without a result")


class BoundedInflation:
    def __init__(self, stream):
        self.stream = stream
        self.left = EXPANDED_CAP

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(min(size, self.left + 1))
        self.left -= len(chunk)
        if self.left < 0:
            raise Excluded("archive_expanded_cap")
        return chunk


def stage_archive(archive: bytes | bytearray, root: Path) -> dict:
    """Copy only ordinary selected members. Never extract paths or links from tar as-is."""
    root.mkdir()
    prefix = None
    staged = set()
    code_count = total = 0
    try:
        with gzip.GzipFile(fileobj=BytesIO(archive)) as inflated, tarfile.open(
            fileobj=BoundedInflation(inflated), mode="r|"
        ) as tar:
            for i, member in enumerate(tar, 1):
                if i > MEMBER_CAP:
                    raise Excluded("archive_member_cap")
                name = member.name.rstrip("/")
                parts = name.split("/")
                if any(not p or p in {".", ".."} or re.search(r"[\\:\x00-\x1f]", p) for p in parts):
                    raise Excluded("unsafe_archive_path")
                if prefix is None:
                    prefix = parts[0]
                if parts[0] != prefix or len(parts) == 1 and not member.isdir():
                    raise Excluded("unsafe_archive_root")
                parts = parts[1:]
                if not parts or member.isdir() or any(p.casefold() in EXCLUDED for p in parts):
                    continue
                if parts == [".gitmodules"]:
                    raise Excluded("archive_has_submodules")
                rel = Path(*parts)
                code = rel.suffix.lower() in SUFFIXES and not rel.name.endswith((".min.js", ".d.ts"))
                if not code and rel.name not in CONFIG_FILES:
                    continue
                if any(p.rstrip(" .") != p or p.split(".", 1)[0].upper() in RESERVED_NAMES
                       or re.search(r'[<>"|?*]', p) for p in parts):
                    raise Excluded("unsafe_archive_path")
                if not member.isfile() or member.issparse():
                    raise Excluded("archive_nonregular_source")
                key = rel.as_posix().casefold()
                if key in staged:
                    raise Excluded("archive_path_collision")
                if member.size > FILE_CAP or total + member.size > SOURCE_CAP or len(staged) >= SOURCE_FILE_CAP:
                    raise Excluded("source_size_or_file_cap")
                staged.add(key)
                with tar.extractfile(member) as content:
                    payload = content.read()
                if payload.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                    raise Excluded("archive_lfs_source_pointer")
                dest = root / rel
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as output:
                        output.write(payload)
                except (FileExistsError, NotADirectoryError, IsADirectoryError):
                    raise Excluded("archive_path_collision") from None
                code_count += code
                total += len(payload)
            # tarfile can stop at the end marker without consuming the gzip trailer.
            while tar.fileobj.read(1 << 20):
                pass
    except (tarfile.TarError, gzip.BadGzipFile, EOFError):
        raise Excluded("invalid_or_truncated_archive") from None
    if not code_count:
        raise Excluded("empty_source_inventory")
    return {"staged_source_files": code_count, "staged_bytes": total,
            "archive_bytes": len(archive), "archive_sha256": sha256(archive).hexdigest()}
