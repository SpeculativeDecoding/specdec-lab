"""Colour theme shared by the report figures (report_figures.py) and the poster (poster_figures.py).

SERIES is a four-hue categorical palette (teal, ochre, indigo, raspberry) checked with the dataviz
palette validator on a white surface: lightness band, chroma floor, colour-blind separation and
contrast all pass. Colour follows the method in every figure: EAGLE-3 teal, TALON ochre, other
fixed trees indigo, DFlash raspberry. RAMP is a one-hue teal ramp, light to dark, for magnitudes
(drafts accepted per step). Greys are cool to match.
"""
SERIES = ["#00897b", "#b98200", "#3949ab", "#c2185b"]
EAGLE, TALON, OTHER, DFLASH = SERIES
INK, INK_2, GRID, SURFACE, AXIS = "#1b2233", "#4a5263", "#e3e6ec", "#ffffff", "#b4bac6"
NULL_BAND = "#cfd4dc"
RAMP = ["#ddf4f0", "#b1e0d7", "#82cbbf", "#52b5a7", "#219e8f", "#008477", "#006b60", "#004f46"]
