"""DOM distiller for turning noisy HTML into token-efficient LLM context."""

from __future__ import annotations

from collections.abc import Sequence

from pagebird.types import DOMElement

INTERACTIVE_SNAPSHOT_JS = r"""
(maxElements) => {
  const candidates = document.querySelectorAll(
    'a, button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], '
    + '[role="checkbox"], [role="radio"], [role="tab"], [contenteditable="true"]'
  );

  function buildSelector(el) {
    if (el.id) {
      return '#' + CSS.escape(el.id);
    }
    const testId = el.getAttribute('data-testid') || el.getAttribute('data-test');
    if (testId) {
      return `[data-testid="${CSS.escape(testId)}"]`;
    }
    const name = el.getAttribute('name');
    if (name && el.tagName) {
      return `${el.tagName.toLowerCase()}[name="${CSS.escape(name)}"]`;
    }
    const aria = el.getAttribute('aria-label');
    if (aria && el.tagName) {
      return `${el.tagName.toLowerCase()}[aria-label="${CSS.escape(aria)}"]`;
    }
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && parts.length < 4) {
      let part = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift('#' + CSS.escape(cur.id));
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        const sameTag = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
        if (sameTag.length > 1) {
          part += `:nth-of-type(${sameTag.indexOf(cur) + 1})`;
        }
      }
      parts.unshift(part);
      cur = parent;
    }
    return parts.join(' > ');
  }

  function isVisible(el) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  const results = [];
  for (const el of candidates) {
    if (results.length >= maxElements) break;
    if (!isVisible(el)) continue;
    const text = (el.innerText || el.value || '').replace(/\s+/g, ' ').trim().slice(0, 120);
    results.push({
      index: results.length,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || null,
      text,
      placeholder: el.getAttribute('placeholder') || null,
      name: el.getAttribute('name') || null,
      aria_label: el.getAttribute('aria-label') || null,
      href: el.getAttribute('href') || null,
      input_type: el.tagName.toLowerCase() === 'input' ? (el.getAttribute('type') || 'text') : null,
      selector: buildSelector(el),
    });
  }
  return results;
}
"""

VISIBLE_TEXT_JS = r"""
(maxChars) => {
  const clone = document.body ? document.body.cloneNode(true) : null;
  if (!clone) return '';
  clone.querySelectorAll('script, style, noscript, svg, template').forEach(n => n.remove());
  const text = (clone.innerText || clone.textContent || '')
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .join('\n');
  return text.slice(0, maxChars);
}
"""


def format_elements_snapshot(elements: Sequence[DOMElement]) -> str:
    """Format interactive elements into a compact newline-delimited prompt block."""
    if not elements:
        return "(no visible interactive elements found)"
    return "\n".join(el.to_compact_line() for el in elements)


def snapshot_interactive_elements(page: object, max_elements: int = 120) -> list[DOMElement]:
    """Extract visible interactive elements from a Playwright Page."""
    raw = page.evaluate(INTERACTIVE_SNAPSHOT_JS, max_elements)  # type: ignore[attr-defined]
    return [DOMElement.model_validate(item) for item in raw]


def extract_visible_text(page: object, max_chars: int = 12000) -> str:
    """Extract clean visible body text with scripts, styles, and SVGs stripped."""
    text = page.evaluate(VISIBLE_TEXT_JS, max_chars)  # type: ignore[attr-defined]
    return str(text)
