# Handoff

The current manuscript uses the completed [three-order benchmark](results/published/matched_timing_benchmark/) from `results/full/matched_timing_benchmark/` at commit `6017ba4`. The three original files moved unchanged. [The checksum manifest](results/checksums.sha256) also covers the archived CV and forecasting outputs, independent validation records, earlier smoke outputs, and historical timing records and reports.

Default replay reconstructs manuscript timing and discrepancy tables, figures, and counts under `supplementary_material/replay/`. See the [artifact map](REPRODUCIBILITY.md) and the data-only [reporting entry point](experiments/publication.py). `results/published_timing/` contains the distinct 6,510-search third-order study, and `results/historical/` holds the original reports and smoke outputs. Replay uses only `results/published/`.

Fresh smoke and full modes write under `runs/` and can resume a validated timing CSV. A clean Linux smoke run (Python 3.11.18, SymPy 1.14.0, NumPy 2.4.6, SciPy 1.17.1) completed 45 searches and 225 evaluations with all 36 paired selections agreeing. Its five-point certificate matched the archived JSON apart from line endings. The check excluded full and resume modes. The first 6,045 archived searches lack session-specific environment metadata. The underlying curve samples for the two archived CV figures are unavailable, so replay preserves their existing figures. The benchmark stores paired discrepancy summaries for each search and selected grid indices. Preserve all original records and verify future reporting changes with archive-only tests.

Release environment snapshots are documented in [environments](environments/README.md). Both Linux installations passed the archive and lock checks, replay and smoke. The Linux Conda builds were installed with micromamba from a local mirror of the 108 SHA-256-verified files. Both installations reproduced identical replay tables and manifests. Windows has a 95-package Conda solution and verified wheel availability. The author subsequently reported a successful Windows installation, eight passing tests and publication replay. The environment snapshot describes the original Linux verification session. The locks describe release checks, not a reconstruction of missing session metadata.

For version 1.1.0, use the complete source tree and [release notes](RELEASE_NOTES.md). The former development hashes in this file and the environment record document provenance before consolidation. Replay uses the tracked files directly. Zenodo registered v1.0.0 on 2026-12-24 as [10.5281/zenodo.25615000](https://doi.org/10.5281/zenodo.25615000). Keep this version-specific DOI in citations of the benchmark.

## experiment001 — selective timing replication

The original 6,045 unlogged records cover 39 complete first-order cells
(all except n=2048 with M=400). The other 13,485 rows are excluded.
From the repository root run `python experiment001.py` to verify the archive
and display the selection. In the locked environment on PCAG103A-15 use
`python experiment001.py --run` once, or `python experiment001.py --resume`
after interruption. Each completed criterion cell is checkpointed.
Preserve runs/experiment001 externally, including CSV, session history,
environment and comparison JSON. Review failures, index changes, score
differences and timing changes before considering a new publication archive.
The original records remain unaltered and their session metadata remain unknown.
The separate replication is archived under results/replications/experiment001 and excluded from publication replay.
