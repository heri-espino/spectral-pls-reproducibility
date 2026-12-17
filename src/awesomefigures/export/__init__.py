"""Vector-first fixed-size export and machine-readable provenance."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class ExportSettings:
    """Renderer settings. DPI controls raster layers, not vector geometry."""

    dpi: int = 300
    transparent: bool = False
    svg_text_as_paths: bool = True


def save(
    fig: "Figure",
    path: str | Path,
    *,
    settings: ExportSettings = ExportSettings(),
    metadata: dict[str, str | None] | None = None,
    provenance: dict[str, Any] | None = None,
    manifest: bool = True,
) -> Path:
    """Export an existing Figure at its physical size without closing it.

    PDF uses TrueType font embedding where the backend supports it; SVG text
    paths prioritize visual portability over editability. TIFF lacks arbitrary
    metadata support. The sidecar records output hash and user configuration.
    This does not claim manuscript-exact font provenance (use paper for that).
    """
    import matplotlib as mpl
    from matplotlib.font_manager import findfont
    from matplotlib.text import Text

    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in {".pdf", ".svg", ".png", ".tif", ".tiff"}:
        raise ValueError("Use PDF, SVG, PNG or TIFF.")
    if isinstance(settings.dpi, bool) or not isinstance(settings.dpi, int) or settings.dpi <= 0:
        raise ValueError("DPI must be a positive integer.")
    if metadata and suffix in {".tif", ".tiff"}:
        raise ValueError("TIFF metadata is not supported; put it in provenance.")
    # Serialize before rendering to catch invalid inputs before creating files.
    json.dumps(provenance or {}, allow_nan=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(
        rc={
            "savefig.bbox": None,
            "svg.hashsalt": "awesomefigures",
            "pdf.fonttype": 42,
            "svg.fonttype": "path" if settings.svg_text_as_paths else "none",
        }
    ):
        file_metadata = dict(metadata or {})
        if suffix == ".pdf":
            file_metadata = {"CreationDate": None, "ModDate": None, **file_metadata}
        elif suffix == ".svg":
            file_metadata = {"Date": None, **file_metadata}
        kwargs = {"metadata": file_metadata} if file_metadata else {}
        fig.savefig(
            target, dpi=settings.dpi, transparent=settings.transparent, bbox_inches=None, **kwargs
        )
    if manifest:
        fonts = sorted(
            {
                str(findfont(artist.get_fontproperties()))
                for artist in fig.findobj(Text)
                if artist.get_text()
            }
        )
        record = {
            "schema_version": 1,
            "file": target.name,
            "sha256": sha256(target.read_bytes()).hexdigest(),
            "size_inches": list(map(float, fig.get_size_inches())),
            "backend": mpl.get_backend(),
            "versions": {name: version(name) for name in ("awesomefigures", "numpy", "matplotlib")},
            "fonts": [Path(font).name for font in fonts],
            "settings": asdict(settings),
            "metadata": file_metadata,
            "configuration": provenance or {},
        }
        target.with_suffix(target.suffix + ".json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return target
