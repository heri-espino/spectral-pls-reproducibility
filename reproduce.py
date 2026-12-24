"""Replay the paper's archive or explicitly run fresh experiments."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "published"


def experimental_workflow(out, smoke, resume):
    from experiments.matched_timing_benchmark.run import run_timing

    timing = out / "matched_timing_benchmark"
    if resume:
        for stage in ("mathematical_validation", "cv_nonconvexity", "reference_and_forecasting"):
            if not (out / stage).is_dir():
                raise FileNotFoundError(f"Missing earlier stage: {out / stage}")
        if timing.resolve() != timing:
            raise ValueError(f"Timing checkpoint directory must be local to {out}")
        run_timing(timing, smoke, resume=True)
        return

    from experiments.cv_nonconvexity.run import beta_illustration, four_point
    from experiments.cv_nonconvexity.five_point import verify_to_file
    from experiments.mathematical_validation.run import validate
    from experiments.reference_and_forecasting.run import run as run_forecasting

    import awesomefigures as af

    out.mkdir(parents=True, exist_ok=False)
    validate(out / "mathematical_validation",
             orders=(1,) if smoke else (1, 2, 3),
             lambdas=(1.0,) if smoke else (0.02, 1.0, 100.0))
    cv_out = out / "cv_nonconvexity"
    cv_out.mkdir()
    af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
    four_point(cv_out)
    verify_to_file(cv_out / "cv_five_point.json")
    beta_illustration(cv_out, 2001 if smoke else 6001)
    run_forecasting(out / "reference_and_forecasting",
                    orders=(1,) if smoke else (1, 2, 3),
                    grid_size=1001 if smoke else 6001)
    run_timing(timing, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("replay", "smoke", "full"), default="replay")
    parser.add_argument("--output", type=Path, help="Override this mode's default output directory")
    parser.add_argument("--resume", action="store_true", help="Resume an existing full or smoke timing checkpoint")
    args = parser.parse_args()
    if args.resume and args.mode == "replay":
        parser.error("--resume requires --mode full or smoke")

    replay_output = ROOT / "supplementary_material" / "replay"
    default = replay_output if args.mode == "replay" else ROOT / "runs" / args.mode
    out = (args.output or default).resolve()
    protected = (ROOT / "results", ROOT / "experiments", ROOT / "src", ROOT / ".git")
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        parser.error("output must be separate from archived results, source directories, and Git metadata")
    if args.mode != "replay" and (out.is_relative_to(replay_output) or replay_output.is_relative_to(out)):
        parser.error("experimental output must be separate from the default replay directory")

    sys.path.insert(0, str(ROOT / "src"))
    if args.mode == "replay":
        from experiments.publication import replay

        replay(ARCHIVE, out)
        print(f"Publication reports written to {out}")
        return

    experimental_workflow(out, smoke=args.mode == "smoke", resume=args.resume)


if __name__ == "__main__":
    main()
