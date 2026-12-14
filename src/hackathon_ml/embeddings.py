"""Замороженный Qwen: проверка файлов, подготовка текста и вычисление векторов."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

from .artifacts import read_json, sha

ROOT = Path(__file__).resolve().parents[2]


CONFIG = {
    "model": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "dimension": 128,
    "chunk_tokens": 512,
    "batch_size": 8,
    "pooling": "last_nonpadding_token",
    "reduction": "first_128_then_l2",
    "aggregation": "token_weighted_chunk_mean_then_l2",
    "dtype": "float16",
    "attention": "sdpa",
    "padding_side": "left",
    "add_special_tokens": False,
    "prompt": "",
    "overlap": 0,
    "truncation": False,
    "redaction": "competition_result_lines_v1",
    "use_cache": False,
    "corpus_batch_order": "length_then_content_key_then_chunk_index",
    "deterministic_algorithms": True,
    "allow_tf32": False,
}


# Удаляется вся строка, даже если упоминание оказалось частью программной логики.
# Правило не использует метки, но не распознаёт все языки и косвенные указания.
RESULT = re.compile(
    r"\b(?:winners?|winning|awards?|prizes?)\b|\bwon\s+(?:the|a|an|first|second|third)\b"
    r"|\b(?:1st|2nd|3rd|first|second|third)\s+place\b"
    r"|победител|наград|призов|занял[аи]?\s+\d+\s*мест",
    re.I,
)


def verify_model_files(path: Path, manifest: dict) -> dict:
    """Сверяет локальные веса и токенизатор с заранее заявленными SHA-256."""
    config = manifest.get("config", {})
    files = manifest.get("model_file_sha256", {})
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
    if (
        not isinstance(config, dict)
        or config.get("model") != CONFIG["model"]
        or config.get("revision") != CONFIG["revision"]
        or not isinstance(files, dict)
        or not required <= files.keys()
    ):
        raise ValueError("Манифест не подтверждает закреплённые Qwen и токенизатор")
    if any(
        not isinstance(name, str)
        or Path(name).name != name
        or name in (".", "..")
        or not isinstance(value, str)
        or re.fullmatch(r"[0-9a-f]{64}", value) is None
        for name, value in files.items()
    ):
        raise ValueError("Манифест модели содержит некорректное имя файла или SHA-256")
    if {p.name for p in path.iterdir()} != set(files):
        raise ValueError("Набор локальных файлов модели не совпадает с заявленным манифестом")
    for name, expected in files.items():
        item = path / name
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"Файл модели отсутствует или является ссылкой: {name}")
        with item.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 файла модели не совпадает с манифестом: {name}")
    return {"model": config["model"], "revision": config["revision"], "files": files.copy()}


def vector_digest(value: np.ndarray) -> str:
    """Хеширует непрерывные байты float32-вектора для проверки кэша."""
    return sha(np.ascontiguousarray(value, dtype=np.float32).tobytes())


def normalize(vector: np.ndarray) -> np.ndarray:
    """Возвращает единичный float32-вектор; нулевой или неконечный вход запрещён."""
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError("Эмбеддинг должен быть конечным и ненулевым")
    return (vector / norm).astype(np.float32)


def clean_text(payload: bytes) -> tuple[str, dict]:
    """Строго декодирует UTF-8 и исключает строки с явным указанием результата."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return "", {"status": "invalid_utf8", "removed_lines": 0, "retained_char_fraction": 0.0}
    lines = text.splitlines(keepends=True)
    retained = [line for line in lines if not RESULT.search(line)]
    cleaned = "".join(retained)
    return cleaned, {
        "status": "ready" if cleaned.strip() else "empty_after_filter",
        "removed_lines": len(lines) - len(retained),
        "retained_char_fraction": len(cleaned) / len(text) if text else 0.0,
    }


def chunk_ids(tokens: list[int], size: int = 512) -> list[list[int]]:
    """Без пропусков и перекрытий делит L токенов за O(L) времени и памяти."""
    if size < 1:
        raise ValueError("Размер фрагмента должен быть положительным")
    return [tokens[i : i + size] for i in range(0, len(tokens), size)]


class Encoder:
    """Замороженная модель; вычисляет последний токен и MRL-срез без обучения."""

    def __init__(self, path: Path, manifest_path: Path = ROOT / "results/graph_a4/pilot.json"):
        # Проверяем файлы до загрузки Transformers и до любого нового извлечения.
        self.model_identity = verify_model_files(path, read_json(manifest_path))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Для данного пилота требуется доступная CUDA")
        torch.manual_seed(7)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="left", trust_remote_code=False
        )
        self.model = (
            AutoModel.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            .eval()
            .to("cuda")
        )
        self.model.requires_grad_(False)
        self.load_seconds = None

    def tokenize(self, text: str) -> list[list[int]]:
        return chunk_ids(self.tokenizer.encode(text, add_special_tokens=False), CONFIG["chunk_tokens"])

    def encode_chunks(self, chunks: list[list[int]]) -> np.ndarray:
        """Возвращает нормированные 128-мерные строки; пустые фрагменты запрещены."""
        if not chunks or any(not part or len(part) > CONFIG["chunk_tokens"] for part in chunks):
            raise ValueError("Нужны непустые фрагменты в пределах контекста")
        torch = self.torch
        batch = self.tokenizer.pad({"input_ids": chunks}, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hidden = (
                self.model(**batch, use_cache=False).last_hidden_state[:, -1, : CONFIG["dimension"]].float()
            )
            values = hidden.cpu().numpy()
        return np.stack([normalize(value) for value in values])

    def encode(self, chunks: list[list[int]]) -> np.ndarray:
        embeddings = []
        for i in range(0, len(chunks), CONFIG["batch_size"]):
            embeddings.extend(self.encode_chunks(chunks[i : i + CONFIG["batch_size"]]))
        # Вес последнего короткого фрагмента пропорционален числу его токенов.
        return normalize(np.average(embeddings, axis=0, weights=list(map(len, chunks))))
