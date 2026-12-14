"""Оформление таблиц, графиков и фрагментов кода в исследовательских ноутбуках."""

from itertools import count

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

WINNER_COLOR = "#2563eb"
NONWINNER_COLOR = "#d97706"

_TABLE_IDS = count(1)
_TABLE_STYLE = """
<style>
.research-output {
  --table-text: var(--vscode-editor-foreground, #172033);
  --table-bg: var(--vscode-editor-background, #ffffff);
  --table-header: var(--vscode-editorWidget-background, #e9eff7);
  --table-border: var(--vscode-panel-border, #cbd5e1);
  max-width: 100%; overflow-x: auto; margin: 4px 0 10px;
}
@media (prefers-color-scheme: dark) {
  .research-output {
    --table-text: var(--vscode-editor-foreground, #e6edf3);
    --table-bg: var(--vscode-editor-background, #0d1117);
    --table-header: var(--vscode-editorWidget-background, #21262d);
    --table-border: var(--vscode-panel-border, #30363d);
  }
}
.research-output .research-table {
  width: max-content; border: 0; border-collapse: collapse;
  font: 13px/1.35 'Segoe UI', sans-serif;
}
.research-output .research-table th, .research-output .research-table td {
  color: var(--table-text) !important;
  background-color: var(--table-bg) !important;
  border: 0; border-bottom: 1px solid var(--table-border);
  padding: 5px 9px; vertical-align: top;
  white-space: normal; overflow-wrap: anywhere; max-width: 32ch;
}
.research-output .research-table thead th {
  background-color: var(--table-header) !important;
  min-width: 7ch; max-width: 24ch; font-weight: 600; text-align: left;
}
.research-output .research-table tbody th { font-weight: 500; text-align: left; }
.research-output .research-table tbody td { text-align: left; }
</style>
"""

_CODE_STYLE = (
    "background:#0d1117 !important;color:#e6edf3 !important;border:1px solid #30363d;"
    "border-radius:6px;padding:12px;max-width:100%;overflow-x:auto;"
    "font:13px/1.5 Consolas,monospace;white-space:pre;tab-size:4;"
)


def configure_plots() -> None:
    """Задаёт общий стиль графиков и непрозрачный фон сохранённых изображений."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "savefig.transparent": False,
            "text.color": "#172033",
            "axes.labelcolor": "#172033",
            "axes.edgecolor": "#172033",
            "xtick.color": "#172033",
            "ytick.color": "#172033",
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def show_table(frame: pd.DataFrame) -> None:
    """Показывает таблицу с цветами темы, переносом заголовков и прокруткой."""
    table_id = f"research-table-{next(_TABLE_IDS)}"
    # nth-of-type считает только ячейки td, независимо от числа уровней индекса.
    numeric = [
        f"#{table_id} tbody td:nth-of-type({i})"
        for i, dtype in enumerate(frame.dtypes, start=1)
        if pd.api.types.is_numeric_dtype(dtype)
    ]
    alignment = (
        f"<style>{','.join(numeric)}{{text-align:right;white-space:nowrap;}}</style>" if numeric else ""
    )
    table = frame.to_html(border=0, classes="research-table", table_id=table_id, escape=True)
    # Семантическая таблица остаётся пригодной для чтения, если просмотрщик уберёт CSS.
    html = (
        f'{_TABLE_STYLE}{alignment}<div class="research-output" role="region" '
        f'aria-label="Таблица" tabindex="0">{table}</div>'
    )
    display({"text/plain": repr(frame), "text/html": html}, raw=True)


def show_code(source: str, language: str = "python") -> None:
    """Показывает подсвеченный фрагмент кода и сохраняет текстовую версию."""
    tokens = highlight(
        source,
        get_lexer_by_name(language),
        HtmlFormatter(style="github-dark", noclasses=True, nowrap=True),
    )
    html = (
        f'<pre class="research-code" style="{_CODE_STYLE}">'
        '<code style="color:inherit !important;background:transparent !important;'
        f'font:inherit;">{tokens}</code></pre>'
    )
    display({"text/plain": source, "text/html": html}, raw=True)
