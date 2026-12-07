"""``torch-lab analyze-traces``: HTA analysis of profiler traces with an LLM report from Brine.

* Not on an Alliance cluster -> run here.
* Inside a Slurm job (salloc, Open OnDemand) -> run here.
* On an Alliance login node -> refuse; trace analysis is too heavy for login nodes.
"""

import argparse
import os
import sys
from pathlib import Path

from torch_trace_lab import cluster
from torch_trace_lab.hta_llm import settings

LAYOUT = """\
trace layout (file names don't matter):
  one run:       torch-lab analyze-traces my-run/          (or my-run/trace.json)
  compare runs:  torch-lab analyze-traces experiments/     (each subdirectory is a run)
                 torch-lab analyze-traces runA/ runB/ ...
  multi-GPU run: torch-lab analyze-traces my-ddp-run/      (one trace file per rank)
  compare multi-GPU runs: torch-lab analyze-traces scaling/   (ddp-4gpu/, ddp-8gpu/, ...)
  Each run directory holds the trace file(s) of one run, one file per rank.
  resume:        torch-lab analyze-traces hta-report/      (earlier output: only redo Brine)
  Given a directory with an earlier run's bundle.json and prompt.md, the tool sends that
  prompt.md to Brine again, replaces report.md there and adds to run.log. prompt.md is
  sent exactly as written.

Only aggregated tables are sent to SHARCNET Brine, never raw traces. Keep sensitive
information (paths, usernames, job IDs, account names) out of --run-note text and
run directory names; prompt.md shows exactly what is sent.
"""


DEFAULT_OUTPUT = "hta-report"

# Options that only shape the analysis, so they do nothing on a resume.
ANALYSIS_OPTIONS = {"run_note": "--run-note", "meta": "--meta", "baseline": "--baseline",
                    "top_n": "--top-n", "diff_rank": "--diff-rank", "no_llm": "--no-llm"}


class UsageError(Exception):
    """A command line that can't be acted on; the message says why."""


def login_node_message() -> str:
    return (
        f"You are on a login node of the Alliance cluster '{os.environ.get('CC_CLUSTER')}'. "
        "Trace analysis needs several GB of memory and minutes of CPU time, which is too heavy "
        "for a login node.\n"
        "Start an interactive job and run the command there, for example:\n"
        f"  salloc --time=0:30:0 --cpus-per-task=4 --mem={settings.SUGGESTED_MEM} "
        "--account=<your-account>\n"
        "A GPU is not needed. You can also use an Open OnDemand desktop or JupyterLab session.")


def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {value!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {n}")
    return n


def diff_rank(value: str) -> int | str:
    """--diff-rank: ``slowest`` or a rank number (0 or more)."""
    if value == "slowest":
        return value
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be 'slowest' or a rank number, not {value!r}")
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 'slowest' or a rank number, not {n}")
    return n


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "analyze-traces",
        help="Analyze profiler traces with HTA and get an LLM report from SHARCNET Brine.",
        description=(
            "Run Holistic Trace Analysis on PyTorch Profiler traces, compute rule-based "
            "performance flags, and ask an LLM on SHARCNET Brine for a ranked report. One run "
            "answers 'how can I make this faster?'; several runs answer 'why do they differ?'; "
            "one multi-GPU run answers 'where are the distributed-training bottlenecks?'; "
            "several runs on different GPU setups also get scaling efficiency."),
        epilog=LAYOUT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", type=Path, metavar="PATH",
                        help="A run directory, a trace file, a directory of run directories, "
                             "or two or more run directories.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"Where to write the report and bundle (default: "
                             f"./{DEFAULT_OUTPUT}). A resume writes into the directory it "
                             "resumes.")
    parser.add_argument("--run-note", action="append", default=[], metavar="[LABEL=]TEXT",
                        help="Free-text context for a run, e.g. baseline=\"bs 64, 8 workers\". "
                             "Repeatable. Sent to Brine: no sensitive information.")
    parser.add_argument("--meta", type=Path, metavar="FILE.toml",
                        help="Optional run metadata: top-level keys apply to all runs, "
                             "[runs.\"LABEL\"] tables to one run. Unknown keys are ignored. "
                             "Sent to Brine: no sensitive information.")
    parser.add_argument("--baseline", metavar="LABEL",
                        help="Baseline run for comparisons (default: the first run).")
    parser.add_argument("--diff-rank", type=diff_rank, default=0, metavar="{0,slowest,N}",
                        help="Comparisons: the rank of each multi-GPU run whose trace is "
                             "diffed against the baseline's: a rank number (default 0), or "
                             "'slowest' (each run's rank with the most busy GPU time). "
                             "Single-GPU runs always use their only rank.")
    parser.add_argument("--top-n", type=positive_int, default=settings.TOP_N,
                        help=f"Kernels per table (default: {settings.TOP_N}).")
    parser.add_argument("--model", help="Brine model (default: $TORCH_LAB_BRINE_MODEL, "
                                        f"$BRINE_MODEL, or {settings.BRINE_DEFAULT_MODEL}).")
    parser.add_argument("--no-llm", action="store_true",
                        help="Write the bundle, prompt and a flags-only report; don't call Brine.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None,
                        help="For a directory holding both traces and an earlier run's output: "
                             "--resume only redoes the Brine call, --no-resume reruns the "
                             "analysis. Without either, you are asked.")
    parser.add_argument("--list-flags", action="store_true",
                        help="Print the rule-based flags, what each means and when it fires, "
                             "then exit. No PATH needed.")
    parser.set_defaults(func=run)


def run(args) -> int:
    if args.list_flags:
        from torch_trace_lab.hta_llm import heuristics
        print(heuristics.describe_flags())
        return 0
    if not args.paths:
        print("torch-lab analyze-traces: error: the following arguments are required: PATH "
              "(or use --list-flags)", file=sys.stderr)
        return 2
    try:
        mode = choose_mode(args)
    except UsageError as e:
        print(f"torch-lab analyze-traces: error: {e}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):  # at the resume question
        print("\nCancelled.", file=sys.stderr)
        return 130
    if mode == "resume":  # light: a small file read and one HTTPS call, fine on a login node
        from torch_trace_lab.hta_llm import resume
        try:
            return resume.run(args.paths[0], args.model)
        except KeyboardInterrupt:
            print("\nCancelled.", file=sys.stderr)
            return 130

    if cluster.on_login_node():
        print(login_node_message(), file=sys.stderr)
        return 1
    if cluster.in_slurm_job():
        os.environ.setdefault("OMP_NUM_THREADS", str(cluster.threaded_workers()))

    from torch_trace_lab.hta_llm import pipeline  # heavy imports only once placement is OK

    opts = pipeline.Options(paths=args.paths,
                            output_dir=args.output_dir or Path(DEFAULT_OUTPUT),
                            run_notes=args.run_note, baseline=args.baseline, top_n=args.top_n,
                            model=args.model, no_llm=args.no_llm, meta=args.meta,
                            diff_rank=args.diff_rank)
    try:
        return pipeline.run(opts)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130


def analysis_options(args, directory: Path) -> list[str]:
    """The options given that only make sense for an analysis, not a resume of
    ``directory``: the analysis-only ones, and an --output-dir other than ``directory``."""
    defaults = {"run_note": [], "meta": None, "baseline": None, "top_n": settings.TOP_N,
                "diff_rank": 0, "no_llm": False}
    given = [flag for name, flag in ANALYSIS_OPTIONS.items()
             if getattr(args, name) != defaults[name]]
    if args.output_dir is not None and args.output_dir.resolve() != directory.resolve():
        given.append("--output-dir")
    return given


def choose_mode(args) -> str:
    """'resume' (only redo the Brine step from earlier output) or 'analyze'.

    A single directory holding bundle.json and prompt.md is resumed. If it also holds trace
    files, --resume / --no-resume or any analysis-only option decides; otherwise the user is
    asked, and with no terminal to ask on it is an error. Raises UsageError.
    """
    from torch_trace_lab.hta_llm import resume

    with_outputs = [p for p in args.paths if resume.has_outputs(p)]
    if not with_outputs:
        if args.resume:
            raise UsageError(f"--resume: {args.paths[0]} holds no earlier output "
                             "(bundle.json and prompt.md).")
        return "analyze"
    directory = with_outputs[0]
    if len(args.paths) > 1:
        raise UsageError(f"{directory} holds the output of an earlier run. To resume it, pass "
                         "it on its own; to analyze traces, leave it out.")
    given = analysis_options(args, directory)
    if not resume.may_have_traces(directory):
        if args.resume is False:
            raise UsageError(f"--no-resume: {directory} holds no trace files, only earlier "
                             "output; there is nothing to analyze.")
        if given:
            raise UsageError(f"{', '.join(given)}: not used when resuming the earlier output "
                             f"in {directory}, which only redoes the Brine call and writes "
                             "there. To change the analysis, run on the trace directory.")
        return "resume"

    # Both trace files and earlier output.
    if args.resume:
        if given:
            raise UsageError(f"{', '.join(given)}: not used with --resume, which only redoes "
                             "the Brine call. Use --no-resume to rerun the analysis.")
        return "resume"
    if args.resume is False or given:
        return "analyze"
    if not sys.stdin.isatty():
        raise UsageError(f"{directory} holds both trace files and an earlier run's output. "
                         "Pass --resume to only redo the Brine call, or --no-resume to rerun "
                         "the analysis.")
    out = args.output_dir or Path(DEFAULT_OUTPUT)
    print(f"{directory} holds both trace files and an earlier run's output.\n"
          "Warning: answering n reruns the full analysis and overwrites the outputs in "
          f"{out}.", flush=True)
    while True:
        answer = input("Resume from the Brine step? [Y/n] ").strip().lower()
        if answer in ("", "y", "yes"):
            return "resume"
        if answer in ("n", "no"):
            return "analyze"
