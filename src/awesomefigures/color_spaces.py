"""Compatibility imports; use awesomefigures.colors for new code."""

from .colors.parsing import RGBLike as RGBLike
from .colors.parsing import _as_rgb_array as _as_rgb_array
from .colors.parsing import to_rgb as to_rgb
from .colors.parsing import to_hex as to_hex
from .colors.conversions import srgb_to_linear as srgb_to_linear
from .colors.conversions import linear_to_srgb as linear_to_srgb
from .colors.luminance import relative_luminance as relative_luminance
from .colors.luminance import contrast_ratio as contrast_ratio
from .colors.conversions import oklch_to_linear_srgb as oklch_to_linear_srgb
from .colors.gamut import in_srgb_gamut as in_srgb_gamut
from .colors.conversions import srgb_to_oklab as srgb_to_oklab
from .colors.conversions import delta_e_ok as delta_e_ok
