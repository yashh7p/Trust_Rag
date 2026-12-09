"""Utilities to export matplotlib Figures to downloadable binary payloads."""
from __future__ import annotations

import io
import matplotlib.pyplot as plt


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Export a matplotlib figure to PNG byte array."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def figure_to_pdf_bytes(fig: plt.Figure) -> bytes:
    """Export a matplotlib figure to PDF byte array."""
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()

