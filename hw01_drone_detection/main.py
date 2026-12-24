"""Command-line entry point for the DUT detection experiments."""

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile

from hw1.prepare import dataset_identity, prepare_dataset

ROOT = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    """Dispatch one command and return a nonzero exit code on failure."""
    parser = argparse.ArgumentParser(description="ДЗ №1 · DUT Anti-UAV Detection")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Очистить архивы DUT Detection")
    prepare.add_argument(
        "--source", type=Path, default=ROOT / "data/raw", help="Каталог с тремя ZIP"
    )
    prepare.add_argument("--seed", type=int, default=42, help="Seed разбиения train (42)")
    for command, description in (
        ("smoke", "Проверить восемь конфигураций на небольшой выборке DUT"),
        ("check-models", "Проверить два детектора на батче DUT"),
        ("check-pseudo", "Проверить псевдометки 04 и 08"),
        ("check-stages", "Проверить разморозку и LR на DUT"),
    ):
        check = commands.add_parser(command, help=description)
        check.add_argument("--version", type=Path)
        check.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    full = commands.add_parser("run", help="Восемь полных запусков на GPU")
    full.add_argument("--profile", choices=["full"], required=True)
    full.add_argument("--series", required=True)
    full.add_argument("--source", type=Path, default=ROOT / "data/raw")
    full.add_argument("--version", type=Path)
    full.add_argument("--check-only", action="store_true", help="Проверки и замер без серии")
    restart = commands.add_parser("check-restart", help="Проверить продолжение двух моделей")
    resume = commands.add_parser("resume", help="Продолжить прерванную серию")
    resume.add_argument("--series", required=True)
    for sub in (restart, resume):
        sub.add_argument("--version", type=Path)
        sub.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    report = commands.add_parser("report", help="Собрать отчёт по готовым журналам")
    report.add_argument("--series", required=True)
    commands.add_parser("check-report", help="Построить пример на искусственных предсказаниях")
    args = parser.parse_args(argv)
    try:
        if args.command in {"report", "check-report"}:
            from hw1.report import build_report

            if args.command == "check-report":
                from hw1.check_report import demo_series

                series = demo_series(ROOT)
            else:
                series = args.series
            print(f"Отчёт: {build_report(ROOT, series)}")
            return 0
        if args.command != "prepare" and args.version is None:
            args.version, _, _ = dataset_identity(ROOT / "data")
        if args.command == "run":
            from hw1.full import run_full

            run_full(
                ROOT, args.version, args.series, source=args.source, check_only=args.check_only
            )
            return 0
        if args.command == "smoke":
            from hw1.smoke import smoke

            folder = smoke(ROOT, args.version, args.device)
            print(f"Отчёт: {folder}")
            return 0
        if args.command in {"check-restart", "resume"}:
            from hw1.check_restart import check_restart, resume_series

            if args.command == "resume":
                output = resume_series(ROOT, args.version, args.device, args.series)
            else:
                output = check_restart(ROOT, args.version, args.device)
            print(f"Отчёт: {output}")
            return 0
        if args.command in {"check-models", "check-stages", "check-pseudo"}:
            try:
                if args.command == "check-pseudo":
                    from hw1.check_pseudo import check_pseudo as run_check
                elif args.command == "check-stages":
                    from hw1.check_stages import check_stages as run_check
                else:
                    from hw1.check_models import check_models as run_check
            except ImportError as error:
                raise ValueError(f"Проверьте установку группы train: {error}") from error
            print(f"Отчёт: {run_check(ROOT, args.version, args.device)}")
            return 0
        folder = prepare_dataset(args.source, ROOT / "data", seed=args.seed)
    except (
        ValueError,
        OSError,
        BadZipFile,
        RuntimeError,
        ImportError,
        FloatingPointError,
    ) as error:
        print(f"Ошибка команды: {error}", file=sys.stderr)
        return 1
    print(f"Проверенная версия: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
