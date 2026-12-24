"""Color-only palette construction; named legacy palettes remain available."""

from .categorical import categorical as categorical
from .categorical import maximin as maximin
from .contrast import color_for_luminance as color_for_luminance
from .contrast import contrast_grid as contrast_grid
from .model import GeneratedPalette as GeneratedPalette
from .ordered import diverging as diverging
from .ordered import sequential as sequential
