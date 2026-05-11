from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


def create_figures(predictions: pd.DataFrame, feature_importance: pd.DataFrame, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "actual_vs_predicted.html",
        output_dir / "residual_distribution.html",
        output_dir / "feature_importance.html",
    ]
    paths[0].write_text(_page("Actual vs Predicted Scores", _scatter_svg(predictions)), encoding="utf-8")
    paths[1].write_text(_page("Residual Distribution", _histogram_svg(predictions["prediction_error"])), encoding="utf-8")
    paths[2].write_text(_page("Feature Importance", _bar_svg(feature_importance.head(12))), encoding="utf-8")
    return paths


def _scatter_svg(predictions: pd.DataFrame) -> str:
    width, height = 820, 520
    margin = {"top": 36, "right": 28, "bottom": 58, "left": 70}
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    actual = predictions["actual_score"].to_numpy(dtype=float)
    predicted = predictions["predicted_score"].to_numpy(dtype=float)
    min_value = max(0.0, float(min(actual.min(), predicted.min())) - 4)
    max_value = min(100.0, float(max(actual.max(), predicted.max())) + 4)

    def scale_x(value: float) -> float:
        return margin["left"] + (value - min_value) / (max_value - min_value) * plot_w

    def scale_y(value: float) -> float:
        return margin["top"] + (1 - (value - min_value) / (max_value - min_value)) * plot_h

    elements = _axes(width, height, margin, min_value, max_value, "Actual Score", "Predicted Score")
    elements.append(
        f'<line x1="{scale_x(min_value):.1f}" y1="{scale_y(min_value):.1f}" '
        f'x2="{scale_x(max_value):.1f}" y2="{scale_y(max_value):.1f}" stroke="#16a34a" stroke-width="2" stroke-dasharray="6 4"/>'
    )
    for row in predictions.itertuples(index=False):
        x = scale_x(float(row.actual_score))
        y = scale_y(float(row.predicted_score))
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#2563eb" opacity="0.72">'
            f'<title>{escape(row.student_id)} actual {row.actual_score}, predicted {row.predicted_score}</title></circle>'
        )
    return f'<svg viewBox="0 0 {width} {height}" role="img">{"".join(elements)}</svg>'


def _histogram_svg(values: pd.Series) -> str:
    width, height = 820, 420
    margin = {"top": 36, "right": 28, "bottom": 54, "left": 70}
    counts, bins = np.histogram(values.to_numpy(dtype=float), bins=14)
    max_count = max(counts.max(), 1)
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    bar_w = plot_w / len(counts)
    elements = [
        f'<text x="{width / 2}" y="24" text-anchor="middle" class="title">Prediction Error Distribution</text>',
        f'<line x1="{margin["left"]}" y1="{margin["top"] + plot_h}" x2="{margin["left"] + plot_w}" y2="{margin["top"] + plot_h}" class="axis-line"/>',
        f'<line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{margin["top"] + plot_h}" class="axis-line"/>',
    ]
    for index, count in enumerate(counts):
        x = margin["left"] + index * bar_w + 2
        h = count / max_count * plot_h
        y = margin["top"] + plot_h - h
        label = f"{bins[index]:.1f} to {bins[index + 1]:.1f}: {count}"
        elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 4:.1f}" height="{h:.1f}" fill="#0891b2"><title>{label}</title></rect>')
    elements.append(f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" class="axis">Prediction error: actual - predicted</text>')
    return f'<svg viewBox="0 0 {width} {height}" role="img">{"".join(elements)}</svg>'


def _bar_svg(importance: pd.DataFrame) -> str:
    width, height = 900, 540
    margin = {"top": 42, "right": 36, "bottom": 34, "left": 260}
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    values = importance["importance"].to_numpy(dtype=float)
    max_value = max(values.max(), 1e-9)
    row_h = plot_h / len(importance)
    elements = [
        f'<text x="{width / 2}" y="26" text-anchor="middle" class="title">Top Model Features</text>',
    ]
    for index, row in enumerate(importance.itertuples(index=False)):
        y = margin["top"] + index * row_h
        bar_w = float(row.importance) / max_value * plot_w
        label = str(row.feature)
        elements.append(f'<text x="{margin["left"] - 10}" y="{y + row_h * 0.65:.1f}" text-anchor="end" class="axis">{escape(label)}</text>')
        elements.append(f'<rect x="{margin["left"]}" y="{y + 4:.1f}" width="{bar_w:.1f}" height="{max(row_h - 8, 8):.1f}" rx="3" fill="#7c3aed"><title>{escape(label)}: {float(row.importance):.3f}</title></rect>')
    return f'<svg viewBox="0 0 {width} {height}" role="img">{"".join(elements)}</svg>'


def _axes(
    width: int,
    height: int,
    margin: dict[str, int],
    min_value: float,
    max_value: float,
    x_label: str,
    y_label: str,
) -> list[str]:
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    elements = [
        f'<text x="{width / 2}" y="24" text-anchor="middle" class="title">Actual vs Predicted Final Scores</text>',
        f'<line x1="{margin["left"]}" y1="{margin["top"] + plot_h}" x2="{margin["left"] + plot_w}" y2="{margin["top"] + plot_h}" class="axis-line"/>',
        f'<line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{margin["top"] + plot_h}" class="axis-line"/>',
    ]
    for tick in np.linspace(min_value, max_value, 6):
        x = margin["left"] + (tick - min_value) / (max_value - min_value) * plot_w
        y = margin["top"] + (1 - (tick - min_value) / (max_value - min_value)) * plot_h
        elements.append(f'<line x1="{x:.1f}" y1="{margin["top"]}" x2="{x:.1f}" y2="{margin["top"] + plot_h}" class="grid-line"/>')
        elements.append(f'<line x1="{margin["left"]}" y1="{y:.1f}" x2="{margin["left"] + plot_w}" y2="{y:.1f}" class="grid-line"/>')
        elements.append(f'<text x="{x:.1f}" y="{height - 32}" text-anchor="middle" class="axis">{tick:.0f}</text>')
        elements.append(f'<text x="{margin["left"] - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick:.0f}</text>')
    elements.append(f'<text x="{width / 2}" y="{height - 8}" text-anchor="middle" class="axis">{escape(x_label)}</text>')
    elements.append(f'<text x="18" y="{height / 2}" text-anchor="middle" class="axis" transform="rotate(-90 18,{height / 2})">{escape(y_label)}</text>')
    return elements


def _page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{
      margin: 0;
      padding: 28px;
      font-family: Arial, Helvetica, sans-serif;
      background: #f7f8fa;
      color: #172033;
    }}
    h1 {{
      margin: 0 0 18px;
      font-size: 28px;
      letter-spacing: 0;
    }}
    svg {{
      width: 100%;
      height: auto;
      background: #ffffff;
      border: 1px solid #d9dee8;
      border-radius: 8px;
    }}
    .title {{
      font-size: 18px;
      font-weight: 700;
      fill: #172033;
    }}
    .axis {{
      font-size: 12px;
      fill: #334155;
    }}
    .axis-line {{
      stroke: #475569;
      stroke-width: 1.2;
    }}
    .grid-line {{
      stroke: #e2e8f0;
      stroke-width: 1;
    }}
  </style>
</head>
<body>
  <h1>{escape(title)}</h1>
  {body}
</body>
</html>
"""
