"""Publication-quality SVG diagnostic figures for T011."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from routerinterp.representations.spec import N_RECURRENCES


def _polyline(xs: list[float], ys: list[float], color: str) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys, strict=True))
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}" />'
    )


def line_chart(
    *,
    title: str,
    series: dict[str, list[float | None]],
    ylabel: str,
    path: Path,
    ymin: float = 0.4,
    ymax: float = 1.0,
) -> None:
    width, height = 720, 420
    left, right, top, bottom = 70, 20, 40, 50
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = ["#1f4e79", "#b85c38", "#2e7d4f", "#6b4c9a", "#555555"]
    xs = [
        left + (i / max(N_RECURRENCES - 1, 1)) * plot_w for i in range(N_RECURRENCES)
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-size="16" '
        f'font-family="Georgia, serif">{escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" '
        'stroke="#222" />',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" '
        f'y2="{top+plot_h}" stroke="#222" />',
        f'<text x="18" y="{top+plot_h/2}" transform="rotate(-90 18 '
        f'{top+plot_h/2})" text-anchor="middle" font-size="12" '
        f'font-family="Georgia, serif">{escape(ylabel)}</text>',
        f'<text x="{left+plot_w/2}" y="{height-12}" text-anchor="middle" '
        'font-size="12" font-family="Georgia, serif">Recurrent iteration</text>',
    ]
    for tick in range(5):
        value = ymin + (ymax - ymin) * tick / 4
        y = top + plot_h - ((value - ymin) / (ymax - ymin)) * plot_h
        parts.append(
            f'<line x1="{left-4}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" '
            'stroke="#222" />'
        )
        parts.append(
            f'<text x="{left-8}" y="{y+4:.2f}" text-anchor="end" font-size="11" '
            f'font-family="Georgia, serif">{value:.2f}</text>'
        )
    for i in range(N_RECURRENCES):
        parts.append(
            f'<text x="{xs[i]:.2f}" y="{top+plot_h+18}" text-anchor="middle" '
            f'font-size="11" font-family="Georgia, serif">{i}</text>'
        )
    for idx, (name, values) in enumerate(series.items()):
        ys = []
        for value in values:
            v = ymin if value is None else float(value)
            v = min(max(v, ymin), ymax)
            ys.append(top + plot_h - ((v - ymin) / (ymax - ymin)) * plot_h)
        color = colors[idx % len(colors)]
        parts.append(_polyline(xs, ys, color))
        parts.append(
            f'<text x="{left+12}" y="{top+16+16*idx}" font-size="12" '
            f'fill="{color}" font-family="Georgia, serif">{escape(name)}</text>'
        )
    parts.append("</svg>\n")
    path.write_text("".join(parts), encoding="utf-8")


def write_figures(results: dict[str, Any], dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for construct in ("desperation", "relaxation"):
        bundle = results["primary"][construct]
        series = {
            "Independent probe": [],
            "Difference-of-means": [],
            "TF-IDF logistic": [],
            "BoW logistic": [],
        }
        for iteration in range(N_RECURRENCES):
            item = bundle["iterations"][str(iteration)]
            series["Independent probe"].append(item["probe"]["auroc"])
            series["Difference-of-means"].append(item["direction"]["auroc"])
            series["TF-IDF logistic"].append(item["lexical_tfidf"]["auroc"])
            series["BoW logistic"].append(item["lexical_bow"]["auroc"])
        path = dest / f"{construct}_auroc_by_iteration.svg"
        line_chart(
            title=f"{construct.capitalize()} held-out-topic AUROC",
            series=series,
            ylabel="AUROC",
            path=path,
        )
        written.append(str(path))
        resid = {
            "Raw direction": [],
            "VAD residualized": [],
            "TF-IDF residualized": [],
            "Style/length residualized": [],
        }
        for iteration in range(N_RECURRENCES):
            item = bundle["iterations"][str(iteration)]
            resid["Raw direction"].append(item["direction"]["auroc"])
            resid["VAD residualized"].append(
                item["residualized"]["direction"]["vad"]["auroc"]
            )
            resid["TF-IDF residualized"].append(
                item["residualized"]["direction"]["tfidf_score"]["auroc"]
            )
            resid["Style/length residualized"].append(
                item["residualized"]["direction"]["style_length"]["auroc"]
            )
        path = dest / f"{construct}_residualized_auroc.svg"
        line_chart(
            title=f"{construct.capitalize()} residualized direction AUROC",
            series=resid,
            ylabel="AUROC",
            path=path,
        )
        written.append(str(path))
    disc = results["discriminants"]["relaxation_versus_calmness"]
    series = {
        "Relaxation vs calmness probe": [],
        "Relaxation vs calmness direction": [],
    }
    for iteration in range(N_RECURRENCES):
        item = disc["iterations"][str(iteration)]
        series["Relaxation vs calmness probe"].append(item["probe"]["auroc"])
        series["Relaxation vs calmness direction"].append(item["direction"]["auroc"])
    path = dest / "relaxation_versus_calmness_auroc.svg"
    line_chart(
        title="Relaxation versus calmness discriminant AUROC",
        series=series,
        ylabel="AUROC",
        path=path,
    )
    written.append(str(path))
    return written
