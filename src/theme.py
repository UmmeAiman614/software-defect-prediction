"""Shared colour palette for the Streamlit UI and offline figures.

The palette follows the project brief: navy, beige, off-white, white cards and
dark text.  Keeping the constants in one module makes the web app and the
saved evaluation figures visually consistent.
"""

from __future__ import annotations

NAVY = "#123458"
NAVY_DARK = "#0B2239"
BEIGE = "#D4C9BE"
OFF_WHITE = "#F1EFEC"
WHITE = "#FFFFFF"
TEXT = "#1F2933"
MUTED = "#52606D"

# A muted terracotta is used only as an accent for the positive (Buggy) class.
# It keeps charts readable without departing from the warm neutral palette.
ACCENT = "#A65A3A"
TEAL = "#5E7C8B"
BROWN = "#8B6F5A"

PALETTE = [NAVY, ACCENT, BEIGE, TEAL, BROWN]
