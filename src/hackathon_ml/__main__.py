"""Офлайн-демонстрация и сверка публичных результатов через установленный пакет."""

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Разбирает команду; ошибки входных данных дают ненулевой код завершения."""
    parser = argparse.ArgumentParser(description="Hackathon ML Research: демонстрация и проверка агрегатов")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Синтетический LOHO-пример NumPy LR без сети, data/ и GPU")
    verify = commands.add_parser(
        "verify", help="Сверить опубликованные CSV, JSON, SVG и агрегирование метрик"
    )
    verify.add_argument("--results", type=Path, default=Path("results"), help="Каталог публичных результатов")
    args = parser.parse_args(argv)
    try:
        # Help не требует загрузки научных библиотек или графового окружения.
        if args.command == "demo":
            from hackathon_ml.demo import run_demo

            report = run_demo()
        else:
            from hackathon_ml.evaluation.public_results import verify_public_results

            report = verify_public_results(args.results)
    except ModuleNotFoundError as error:
        parser.exit(
            1,
            f"Ошибка: отсутствует зависимость {error.name}. Установите основную среду из requirements.txt.\n",
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
