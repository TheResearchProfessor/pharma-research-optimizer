"""Command-line entry points, also usable via python -m pharma_optimizer.cli."""

import argparse
from pathlib import Path

from .data_quality import audit_table
from .doe import box_behnken, central_composite, full_factorial, randomize
from .io import read_table, report_json
from .release import fit_release


def main(argv=None):
    parser = argparse.ArgumentParser(description="PHARMA-RESEARCH-OPTIMIZER: research analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Nondestructive CSV/XLSX data-quality report")
    audit.add_argument("input", type=Path)
    audit.add_argument("--numeric", nargs="*", default=[])
    audit.add_argument("--id-column")
    audit.add_argument("--output", type=Path, required=True)
    design = commands.add_parser("doe", help="Generate coded design CSV")
    design.add_argument("--kind", choices=["factorial", "bbd", "ccd"], default="bbd")
    design.add_argument("--factors", type=int, default=3)
    design.add_argument("--seed", type=int, default=42)
    design.add_argument("--output", type=Path, required=True)
    release = commands.add_parser("release", help="Fit CSV/XLSX columns time and fraction")
    release.add_argument("input", type=Path)
    release.add_argument(
        "--model", choices=["zero_order", "first_order", "higuchi", "peppas"], default="higuchi"
    )
    release.add_argument("--time-unit", choices=["s", "min", "h", "day"], default="h")
    release.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.command == "audit":
            frame = read_table(args.input)
            result = audit_table(frame, numeric_columns=args.numeric, id_column=args.id_column)
            args.output.write_text(
                report_json(
                    result,
                    {"numeric_columns": args.numeric, "id_column": args.id_column},
                    args.input.read_bytes(),
                ),
                encoding="utf-8",
            )
        elif args.command == "doe":
            fun = {"factorial": full_factorial, "bbd": box_behnken, "ccd": central_composite}[
                args.kind
            ]
            randomize(fun(args.factors), args.seed).to_csv(args.output, index=False)
        else:
            frame = read_table(args.input, ["time", "fraction"])
            result = fit_release(frame.time, frame.fraction, args.model, args.time_unit)
            text = report_json(
                {
                    "parameters": result.parameters,
                    "parameter_se": result.parameter_se,
                    "metrics": result.metrics,
                    "notes": result.notes,
                    "observations": result.observations.to_dict("records"),
                },
                {"model": args.model, "time_unit": args.time_unit},
                args.input.read_bytes(),
            )
            args.output.write_text(text, encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
