"""Tests for DOM compression and snapshot formatting."""

from pagebird.dom import format_elements_snapshot
from pagebird.types import DOMElement


def test_format_elements_snapshot_empty() -> None:
    assert "no visible interactive elements" in format_elements_snapshot([])


def test_format_elements_snapshot_compact_lines() -> None:
    elements = [
        DOMElement(
            index=0,
            tag="input",
            input_type="search",
            placeholder="Search products",
            name="q",
            value="laptop",
            selector='input[name="q"]',
        ),
        DOMElement(
            index=1,
            tag="button",
            role="button",
            text="Add to Cart",
            disabled=True,
            selector="#add-btn",
        ),
        DOMElement(
            index=2,
            tag="input",
            input_type="checkbox",
            checked=True,
            selector="#agree",
        ),
    ]
    out = format_elements_snapshot(elements)
    lines = out.splitlines()
    assert len(lines) == 3
    assert "value='laptop'" in lines[0]
    assert "disabled" in lines[1]
    assert '[1] button role=\'button\' disabled "Add to Cart"' in lines[1]
    assert "checked=true" in lines[2]
