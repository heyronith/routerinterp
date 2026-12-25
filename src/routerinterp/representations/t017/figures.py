"""Publication-style SVG figures for T017. Stdlib only."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


def _write(path: Path, body: str, *, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="#ffffff"/>\n'
        f"{body}</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")


def _scale(value: float, lo: float, hi: float, start: float, end: float) -> float:
    if hi == lo:
        return 0.5 * (start + end)
    return start + (float(value) - lo) * (end - start) / (hi - lo)


def forest_intervals(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    xlabel: str,
) -> None:
    width, height = 1080, 96 + 36 * len(rows)
    left, right, top = 360, 1020, 56
    lows = [float(row["low"]) for row in rows] + [0.0]
    highs = [float(row["high"]) for row in rows] + [0.0]
    lo = min(lows)
    hi = max(highs)
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    lo -= pad
    hi += pad
    zero = _scale(0.0, lo, hi, left, right)
    parts = [
        f'<text x="24" y="32" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="18" font-weight="700">{escape(title)}</text>\n',
        f'<line x1="{zero:.2f}" y1="{top - 8}" x2="{zero:.2f}" y2="{height - 40}" '
        f'stroke="#888888" stroke-dasharray="4 3"/>\n',
        f'<text x="{(left + right) / 2:.1f}" y="{height - 28}" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="13">'
        f"{escape(xlabel)}</text>\n",
        f'<text x="{left:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="11">{lo:.3f}</text>\n',
        f'<text x="{right:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="11">{hi:.3f}</text>\n',
        f'<text x="{zero:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="11">0</text>\n',
    ]
    for index, row in enumerate(rows):
        y = top + index * 36
        x1 = _scale(float(row["low"]), lo, hi, left, right)
        x2 = _scale(float(row["high"]), lo, hi, left, right)
        xm = _scale(float(row["mean"]), lo, hi, left, right)
        parts.append(
            f'<text x="24" y="{y + 4}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="12">{escape(str(row["label"]))}</text>\n'
        )
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y}" '
            f'stroke="#1f4e79" stroke-width="2"/>\n'
        )
        parts.append(
            f'<circle cx="{xm:.2f}" cy="{y}" r="4.5" fill="#1f4e79"/>\n'
        )
    _write(path, "".join(parts), width=width, height=height)


def grouped_bars(
    path: Path,
    labels: list[str],
    series: list[dict[str, Any]],
    *,
    title: str,
    ylabel: str,
) -> None:
    width, height = 980, 520
    left, right, top, bottom = 80, 940, 56, 430
    values = [float(v) for item in series for v in item["values"]]
    lo = min(0.0, min(values) if values else 0.0)
    hi = max(0.0, max(values) if values else 1.0)
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    lo -= pad
    hi += pad
    n = max(len(labels), 1)
    group_w = (right - left) / n
    bar_w = group_w / (len(series) + 1)
    zero = _scale(0.0, lo, hi, bottom, top)
    colors = ["#1f4e79", "#c47b17", "#2e7d4f", "#8b3a3a", "#5b4b8a", "#3d6b7a"]
    parts = [
        f'<text x="24" y="32" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="18" font-weight="700">{escape(title)}</text>\n',
        f'<line x1="{left}" y1="{zero:.2f}" x2="{right}" y2="{zero:.2f}" '
        f'stroke="#888888"/>\n',
        f'<text x="18" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 18 '
        f'{(top + bottom) / 2:.1f})" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="13">{escape(ylabel)}</text>\n',
    ]
    for s_index, item in enumerate(series):
        color = colors[s_index % len(colors)]
        for i, value in enumerate(item["values"]):
            x = left + i * group_w + (s_index + 0.5) * bar_w
            y = _scale(float(value), lo, hi, bottom, top)
            y0 = min(y, zero)
            h = abs(zero - y)
            parts.append(
                f'<rect x="{x:.2f}" y="{y0:.2f}" width="{bar_w * 0.9:.2f}" '
                f'height="{h:.2f}" fill="{color}"/>\n'
            )
        parts.append(
            f'<rect x="{left + s_index * 140}" y="470" width="12" height="12" '
            f'fill="{color}"/>\n'
        )
        parts.append(
            f'<text x="{left + 18 + s_index * 140}" y="481" '
            f'font-family="Helvetica,Arial,sans-serif" font-size="12">'
            f'{escape(str(item["label"]))}</text>\n'
        )
    for i, label in enumerate(labels):
        x = left + i * group_w + group_w / 2
        parts.append(
            f'<text x="{x:.2f}" y="452" text-anchor="end" '
            f'transform="rotate(-28 {x:.2f} 452)" '
            f'font-family="Helvetica,Arial,sans-serif" font-size="11">'
            f"{escape(label)}</text>\n"
        )
    _write(path, "".join(parts), width=width, height=height)


def topic_means_plot(
    path: Path,
    topic_means: dict[str, float],
    *,
    title: str,
    ylabel: str,
) -> None:
    labels = [
        (label[:26] + "…") if len(label) > 27 else label for label in topic_means
    ]
    values = [float(topic_means[label]) for label in topic_means]
    grouped_bars(
        path,
        labels,
        [{"label": "topic mean", "values": values}],
        title=title,
        ylabel=ylabel,
    )
