# Spectral PLS reproducibility

**Status: migration in progress; not a validated release.**

Independent computational artifact for CSDA Paper I. Original research: https://github.com/heri-espino/trendestimation/tree/afd0043d88b23b9834a828055104d652545e14bb/paper/csda-numerical-methods-for-cv-I.

Target library: https://github.com/trendestimation/trendestimation/tree/2b687404ce321f7a0b4aa5cbb2d28b9eb8919c80.

Preserve original numerical records separately from regenerated results. Planned execution modes: smoke, replay, full. No mode is claimed operational until validated.

The original timing protocol comprises 6,510 searches and 1,627,500 candidate scores through n=2048 (Experiments 026–027). Experiment 028 was cancelled and is historical, not part of the final timing cohort. Rendering uses Experiment 031; verify active manuscript figure references before packaging. Original rendering dependency was official AwesomeFigures commit a9760351c1f72ccf7a1a2ef2ff14136d6e280d88; any newer version requires parity validation.
