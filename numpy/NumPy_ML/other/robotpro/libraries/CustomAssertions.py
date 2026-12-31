"""General assertions that BuiltIn and Collections do not have."""

from __future__ import annotations

from robot.api.deco import keyword, library


@library(scope="GLOBAL")
class CustomAssertions:
    @keyword
    def numbers_should_be_close(self, actual: float, expected: float, tolerance: float = 0.01, msg: str | None = None):
        """For money and other rounded values, where exact float equality is too strict."""
        if abs(actual - expected) > tolerance:
            raise AssertionError(msg or f"{actual} differs from {expected} by more than {tolerance}")

    @keyword
    def list_should_be_sorted(self, values: list, descending: bool = False, msg: str | None = None):
        expected = sorted(values, reverse=descending)
        if list(values) != expected:
            index = next(i for i, (actual, wanted) in enumerate(zip(values, expected, strict=True)) if actual != wanted)
            order = "descending" if descending else "ascending"
            raise AssertionError(
                msg
                or f"List is not in {order} order: item {index} is {values[index]!r}, "
                f"expected {expected[index]!r}. Full list: {list(values)}"
            )

    @keyword
    def item_should_mention(self, item: dict, term: str, *fields: str):
        """Passes when ``term`` appears (case-insensitive) in any of ``fields``. Lists are searched too."""
        fields = fields or tuple(item)
        texts = []
        for field in fields:
            value = item.get(field)
            if isinstance(value, list):
                texts.extend(map(str, value))
            elif value is not None:
                texts.append(str(value))
        if term.lower() not in " ".join(texts).lower():
            raise AssertionError(f"'{term}' not found in {', '.join(fields)} of item {item.get('id', item)}")
