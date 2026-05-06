from __future__ import annotations


def print_title(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def print_section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def print_metric(label: str, value: float, digits: int = 3) -> None:
    print(f"{label:<34} {value:>10.{digits}f}")
