# Project instructions

Keep this artifact self-contained and specific to the spectral PLS paper. Preserve the vendored source and license notices in `src/`. Generate synthetic inputs only from documented parameters and seeds. Keep newly generated datasets out of Git.

Treat `results/published/`, `results/published_timing/`, and `results/historical/` as immutable. The current manuscript timing source is `results/published/matched_timing_benchmark/new_timings.csv` and its adjacent environment and session metadata. `results/published_timing/` contains the historical third-order benchmark. Keep it and the early reports under `results/historical/` out of current publication reports. Verify the archive against `results/checksums.sha256` and preserve raw bytes and metadata.

The default replay reads only publication records and generates tables, figures, and agreement statistics under `supplementary_material/replay/`. Smoke and full produce new observations under their separate ignored `runs/` directories. Run setup or experimental workloads only with explicit authorization. Qualify timing rankings as archive-specific and leave the first 6,045 records' session environments unidentified. Replay copies both archived CV certificates unchanged. Compare fresh certificates as parsed JSON to allow for platform line endings.

Use the existing descriptive folders under `experiments/` and use `supplementary_material/` for supplementary reports. Do not add manuscript, `paper/`, `provenance/`, `archive/`, or `docs/` trees.

Keep the archive version in pyproject.toml and CITATION.cff synchronized. Preserve the bundled libraries’ independent versions and notices. Keep the release locks under environments/ fixed. Use a fresh prefix for validation. Preserve pyproject.toml compatibility ranges separately. Record actual platform execution separately from dependency resolution.
