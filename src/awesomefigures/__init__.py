"""Scientific color science and reproducible Matplotlib figure tools.

Plotting dependencies are imported only when plotting functionality is used.
"""

from importlib import import_module
from typing import Any

__version__ = "1.0.0rc1"
from .accessibility import (
    DEFAULT_ACCESSIBILITY_MODES,
    figure_to_rgba,
    figure_variants,
    simulate_cvd_image,
    simulate_figure,
    show_accessibility_panel,
    save_accessibility_panel,
    to_grayscale_image,
    to_print_stress_image,
)
from .vector_accessibility import show_vector_accessibility_panel
from .alpha import AlphaCompensation, compensate_alpha, composite, minimum_alpha
from .api import (
    DEFAULT_LINESTYLES,
    DEFAULT_MARKERS,
    color_palette,
    contrast_palette,
    plot_scheme,
    scatter_scheme,
    show_palette,
)
from .color_spaces import contrast_ratio, delta_e_ok, relative_luminance, srgb_to_oklab, to_hex, to_rgb
from .contrast import luminance_contrast, luminance_ladder
from .presets import PalettePreset, register_palette, get_palette, available_palettes
from .publication import (
    TEX_PT_PER_INCH,
    LatexLayout,
    LatexProbeError,
    LatexFontInfo,
    find_latex_font,
    FigureAudit,
    FitResult,
    PublicationStyle,
    inspect_latex,
    latex_style,
    audit_figure,
    fit_figure_to_latex,
    verify_latex_placement,
)
from .auto_publication import (
    Publication, PublicationError, ExportRecord, paper,
    clear_publication_cache,
)
from .charts import pie_plot
from .named_palettes import (
    NamedPalette,
    available_named_palettes,
    get_named_palette,
    named_palette,
    named_colormap,
)
from .elegant import apply_elegant_axes, nice_tick_bounds
from .contrast import print_safe_luminances
from .style import (
    HERI_CMAP,
    HERI_IRIDESCENT_HEX,
    HERI_NEUTRAL,
    HERI_PALETTE,
    available_styles,
    panel_label,
    save_figure,
    set_style,
    style_context,
)
from .palette import (
    ColorCell,
    ContrastGrid,
    Palette,
    RenderedColor,
    color_for_luminance,
    contrast_grid,
)

__all__ = [
    "Publication",
    "PublicationError",
    "ExportRecord",
    "paper",
    "clear_publication_cache",
    "TEX_PT_PER_INCH",
    "LatexLayout",
    "LatexProbeError",
    "LatexFontInfo",
    "find_latex_font",
    "FigureAudit",
    "FitResult",
    "PublicationStyle",
    "inspect_latex",
    "latex_style",
    "audit_figure",
    "fit_figure_to_latex",
    "verify_latex_placement",
    "AlphaCompensation",
    "HERI_CMAP",
    "HERI_IRIDESCENT_HEX",
    "HERI_NEUTRAL",
    "HERI_PALETTE",
    "ColorCell",
    "DEFAULT_LINESTYLES",
    "DEFAULT_MARKERS",
    "ContrastGrid",
    "Palette",
    "PalettePreset",
    "register_palette",
    "get_palette",
    "available_palettes",
    "NamedPalette",
    "available_named_palettes",
    "get_named_palette",
    "named_palette",
    "named_colormap",
    "RenderedColor",
    "color_for_luminance",
    "color_palette",
    "compensate_alpha",
    "composite",
    "contrast_grid",
    "contrast_ratio",
    "delta_e_ok",
    "luminance_contrast",
    "luminance_ladder",
    "minimum_alpha",
    "contrast_palette",
    "relative_luminance",
    "srgb_to_oklab",
    "show_palette",
    "available_styles",
    "apply_elegant_axes",
    "nice_tick_bounds",
    "panel_label",
    "plot_scheme",
    "pie_plot",
    "print_safe_luminances",
    "scatter_scheme",
    "DEFAULT_ACCESSIBILITY_MODES",
    "figure_to_rgba",
    "figure_variants",
    "simulate_cvd_image",
    "simulate_figure",
    "show_accessibility_panel",
    "show_vector_accessibility_panel",
    "save_accessibility_panel",
    "to_grayscale_image",
    "to_print_stress_image",
    "save_figure",
    "set_style",
    "style_context",
    "to_hex",
    "to_rgb",
]

_EXPORTS = {
    "Publication": ".auto_publication",
    "PublicationError": ".auto_publication",
    "ExportRecord": ".auto_publication",
    "paper": ".auto_publication",
    "clear_publication_cache": ".auto_publication",
    "TEX_PT_PER_INCH": ".publication",
    "LatexLayout": ".publication",
    "LatexProbeError": ".publication",
    "LatexFontInfo": ".publication",
    "find_latex_font": ".publication",
    "FigureAudit": ".publication",
    "FitResult": ".publication",
    "PublicationStyle": ".publication",
    "inspect_latex": ".publication",
    "latex_style": ".publication",
    "audit_figure": ".publication",
    "fit_figure_to_latex": ".publication",
    "verify_latex_placement": ".publication",
    "AlphaCompensation": ".alpha",
    "HERI_CMAP": ".style",
    "HERI_IRIDESCENT_HEX": ".style",
    "HERI_NEUTRAL": ".style",
    "HERI_PALETTE": ".style",
    "ColorCell": ".palette",
    "DEFAULT_LINESTYLES": ".api",
    "DEFAULT_MARKERS": ".api",
    "ContrastGrid": ".palette",
    "Palette": ".palette",
    "PalettePreset": ".presets",
    "register_palette": ".presets",
    "get_palette": ".presets",
    "available_palettes": ".presets",
    "NamedPalette": ".named_palettes",
    "available_named_palettes": ".named_palettes",
    "get_named_palette": ".named_palettes",
    "named_palette": ".named_palettes",
    "named_colormap": ".named_palettes",
    "RenderedColor": ".palette",
    "color_for_luminance": ".palette",
    "color_palette": ".api",
    "compensate_alpha": ".alpha",
    "composite": ".alpha",
    "contrast_grid": ".palette",
    "contrast_ratio": ".color_spaces",
    "delta_e_ok": ".color_spaces",
    "luminance_contrast": ".contrast",
    "luminance_ladder": ".contrast",
    "minimum_alpha": ".alpha",
    "contrast_palette": ".api",
    "relative_luminance": ".color_spaces",
    "srgb_to_oklab": ".color_spaces",
    "show_palette": ".api",
    "available_styles": ".style",
    "apply_elegant_axes": ".elegant",
    "nice_tick_bounds": ".elegant",
    "panel_label": ".style",
    "plot_scheme": ".api",
    "pie_plot": ".charts",
    "print_safe_luminances": ".contrast",
    "scatter_scheme": ".api",
    "DEFAULT_ACCESSIBILITY_MODES": ".accessibility",
    "figure_to_rgba": ".accessibility",
    "figure_variants": ".accessibility",
    "simulate_cvd_image": ".accessibility",
    "simulate_figure": ".accessibility",
    "show_accessibility_panel": ".accessibility",
    "show_vector_accessibility_panel": ".vector_accessibility",
    "save_accessibility_panel": ".accessibility",
    "to_grayscale_image": ".accessibility",
    "to_print_stress_image": ".accessibility",
    "save_figure": ".style",
    "set_style": ".style",
    "style_context": ".style",
    "to_hex": ".color_spaces",
    "to_rgb": ".color_spaces",
}


def __getattr__(name: str) -> Any:
    """Resolve an existing root export without initializing the renderer."""
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
        globals()[name] = value
        return value
    if name in {"colors", "palettes", "styles", "layout", "export", "diagnostics", "typography"}:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
