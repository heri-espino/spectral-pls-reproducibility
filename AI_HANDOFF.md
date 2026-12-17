# Handoff

Partial migration: published timing CSV records (6510 searches); replay generates median timings; smoke runs five methods for d=1,2,3 and checks fits against dense direct solves. Full benchmark configuration is implemented but has not been executed. A fresh full benchmark writes separate results and must not replace published timings.

Still required: migrate mathematical validation, nonconvexity and forecasting experiments; numerical score verification against independent deletion refits; migrate candidate score and selected-fit records if needed for published numerical agreement; reproduce all published tables and figures and add supplementary material; verify new library API compatibility and AwesomeFigures rendering; clean conda installation, lock versions and comprehensive tests; execute full d=1,2,3 benchmark on suitable machine; implement robust resume/checkpointing and complete master workflow. Original d=3 benchmark numerical outputs must remain distinct from fresh timings.

Upstream AwesomeFigures pyproject contains duplicate dependency keys; source is vendored directly. No clean packaging or rendering validation has been completed.
