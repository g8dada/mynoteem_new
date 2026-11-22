"""Shared viz helpers — CJK-capable font setup for matplotlib.

The base image ships no CJK font (DejaVu only), so Chinese song names render as
tofu boxes. A conda package bundles GoNotoCurrent (merged Noto, full CJK), which
we register with matplotlib so titles/labels show 勸賭歌 etc. correctly.
"""

import os
import matplotlib

# GoNotoCurrent is bundled by a conda package; fall back gracefully if absent.
_CJK_CANDIDATES = [
    '/opt/conda/lib/python3.10/site-packages/static/fonts/GoNotoCurrent-Regular.ttf',
    '/opt/conda/lib/python3.1/site-packages/static/fonts/GoNotoCurrent-Regular.ttf',
]


def setup_cjk_font():
    """Register a CJK font and make it matplotlib's default sans-serif.

    Returns the font family name used (or None if no CJK font was found)."""
    from matplotlib import font_manager
    for path in _CJK_CANDIDATES:
        if os.path.isfile(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            matplotlib.rcParams['font.family'] = 'sans-serif'
            matplotlib.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            return name
    return None
