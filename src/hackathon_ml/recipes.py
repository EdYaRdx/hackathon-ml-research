"""Явные вычислительные зависимости новых рецептов D, D2, A3 и A4."""

from __future__ import annotations

import warnings
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "computational-v2"

# Список намеренно явный: протоколы видны при чтении, обход импортов не нужен.
COMMON = (
    "src/hackathon_ml/__init__.py",
    "src/hackathon_ml/data/__init__.py",
    "src/hackathon_ml/features/__init__.py",
    "src/hackathon_ml/evaluation/__init__.py",
    "src/hackathon_ml/recipes.py",
    "src/hackathon_ml/artifacts.py",
    "src/hackathon_ml/graph_features.py",
    "src/hackathon_ml/graph_data.py",
    "src/hackathon_ml/evaluation/graph.py",
    "src/hackathon_ml/evaluation/audit.py",
    "scripts/experiment_recipe.py",
    "src/hackathon_ml/data/snapshot.py",
    "src/hackathon_ml/data/baseline.py",
    "src/hackathon_ml/features/metadata.py",
    "src/hackathon_ml/features/technology.py",
    "src/hackathon_ml/evaluation/metrics.py",
    "src/hackathon_ml/evaluation/splits.py",
    "src/hackathon_ml/gnn.py",
    "scripts/graph_features.py",
    "scripts/graphify_to_pyg.py",
    "experiments/graph_loho_protocol.py",
    "experiments/graph_exploratory_inputs.py",
    "experiments/graph_exploratory_results.py",
    "experiments/graph_exploratory.py",
    "requirements.txt",
    "requirements-gpu.txt",
)
D2 = ("experiments/graph_d2.py", "experiments/graph_d2_symbols.py", "scripts/graphify_symbol_pyg.py")
A3 = ("experiments/graph_a3_study.py",)
DEPENDENCIES = {
    "D": COMMON,
    "D2": COMMON + D2,
    "A3": COMMON + D2 + A3,
    "A4": COMMON
    + D2
    + A3
    + (
        "src/hackathon_ml/embeddings.py",
        "src/hackathon_ml/embedding_cache.py",
        "experiments/graph_a4_study.py",
        "scripts/graph_a4_embeddings.py",
    ),
    "A4-embeddings": (
        "src/hackathon_ml/__init__.py",
        "src/hackathon_ml/recipes.py",
        "src/hackathon_ml/artifacts.py",
        "src/hackathon_ml/embeddings.py",
        "src/hackathon_ml/embedding_cache.py",
        "scripts/experiment_recipe.py",
        "scripts/graph_a4_embeddings.py",
        "requirements-gpu.txt",
    ),
}


def build_recipe(stage: str, root: Path = ROOT) -> dict:
    """Возвращает SHA-256 байтов всех явно перечисленных зависимостей этапа."""
    if stage not in DEPENDENCIES:
        raise ValueError(f"Неизвестный вычислительный этап: {stage}")
    hashes = {}
    for relative in DEPENDENCIES[stage]:
        with (root / relative).open("rb") as stream:
            hashes[relative] = file_digest(stream, "sha256").hexdigest()
    return {"format": FORMAT, "stage": stage, "files": hashes}


def validate_recipe(plan: dict, stage: str, *, historical: bool = False, root: Path = ROOT) -> None:
    """Сверяет новый рецепт; старый допускает только с явной отметкой ограничения."""
    recipe = plan.get("computational_recipe")
    if recipe is None:
        if not historical:
            raise ValueError("Исторический рецепт требует явного режима --historical-recipe")
        warnings.warn(
            "Исторический рецепт: полный состав вычислительного кода не подтверждён; "
            "артефакты не получают идентификатор нового рецепта",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    if historical:
        raise ValueError("Новый рецепт нельзя проверять в историческом режиме")
    if recipe != build_recipe(stage, root):
        raise ValueError(f"Изменились вычислительные зависимости рецепта {stage}")
