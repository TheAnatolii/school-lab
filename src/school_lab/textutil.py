"""Единое определение «строки» для всех анализаторов и проверок диапазонов evidence."""

from __future__ import annotations


def split_lines(content: str) -> list[str]:
    """Строки в исходной нумерации (1..N). Завершающий перевод строки не даёт лишней строки."""
    return content.splitlines()


def is_blank(line: str) -> bool:
    return not line.strip()


def count_nonempty(content: str) -> int:
    return sum(1 for line in split_lines(content) if not is_blank(line))
