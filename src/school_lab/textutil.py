"""Единое определение «строки» для всех анализаторов и проверок диапазонов evidence."""

from __future__ import annotations


def split_lines(content: str) -> list[str]:
    """Нумерация как у tokenize после нормализации LF, CRLF и CR."""
    if not content:
        return []
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.removesuffix("\n").split("\n")


def is_blank(line: str) -> bool:
    return not line.strip()


def count_nonempty(content: str) -> int:
    return sum(1 for line in split_lines(content) if not is_blank(line))
