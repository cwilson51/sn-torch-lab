"""Stages 5-6 of analyze-traces (Brine, report), and resuming them from earlier output.

A directory that holds ``bundle.json`` and ``prompt.md`` from an earlier run can be passed
back to analyze-traces to repeat only the Brine call: ``prompt.md`` is sent exactly as
written, since it is what the user could read and check. This module imports nothing
heavy, so a resume is fine on a login node.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from torch_trace_lab.hta_llm import brine, report, sanitize

OUTPUT_MARKERS = ("bundle.json", "prompt.md")
OUTPUT_NAMES = ("report.md", "bundle.md", "bundle.json", "prompt.md", "run.log")
SYSTEM_HEADING = "# System prompt\n\n"
USER_HEADING = "\n\n# User prompt\n\n"


class Log:
    """Messages for the terminal and run.log. Never given the API key."""

    def __init__(self):
        self.lines: list[str] = []

    def info(self, msg: str) -> None:
        self.lines.append(msg)
        print(msg, flush=True)

    def warn(self, msg: str) -> None:
        self.lines.append(f"WARNING: {msg}")
        print(f"Warning: {msg}", file=sys.stderr, flush=True)

    def error(self, msg: str) -> None:
        self.lines.append(f"ERROR: {msg}")
        print(f"Error: {msg}", file=sys.stderr, flush=True)


def prompt_markdown(system: str, user: str) -> str:
    return f"{SYSTEM_HEADING}{system.strip()}{USER_HEADING}{user.strip()}\n"


def split_prompt(prompt_md: str) -> tuple[str, str]:
    """The system and user prompts of a prompt.md written by prompt_markdown().

    Raises ValueError if the headings are missing."""
    if not prompt_md.startswith(SYSTEM_HEADING) or USER_HEADING not in prompt_md:
        raise ValueError("prompt.md does not start with '# System prompt' followed later by "
                         "'# User prompt'; restore those two headings.")
    system, user = prompt_md[len(SYSTEM_HEADING):].split(USER_HEADING, 1)
    return system.strip(), user.strip()


def has_outputs(directory: Path) -> bool:
    """Whether ``directory`` holds the output of an earlier analyze-traces run."""
    return directory.is_dir() and all((directory / n).is_file() for n in OUTPUT_MARKERS)


def _looks_like_trace(path: Path) -> bool:
    return (path.is_file() and path.name not in OUTPUT_NAMES
            and (path.name.endswith(".json") or path.name.endswith(".json.gz")))


def may_have_traces(directory: Path) -> bool:
    """Whether ``directory`` or one of its subdirectories holds candidate trace files.

    Judged by file name only, so it stays cheap; ingest decides what really is a trace."""
    if any(_looks_like_trace(p) for p in directory.iterdir()):
        return True
    return any(_looks_like_trace(p) for d in directory.iterdir() if d.is_dir()
               for p in d.iterdir())


def write_log(out: Path, log: Log, append: bool = False) -> None:
    """Write run.log, or with ``append`` add to it, so a resume keeps the analysis's log."""
    text = "\n".join(log.lines) + "\n"
    path = out / "run.log"
    if append and path.exists():
        with path.open("a") as f:
            f.write(text)
    else:
        path.write_text(text)


def finish(b: dict, out: Path, log: Log, code: int, reason: str | None = None,
           text: str | None = None, wrote: str = "report.md and run.log",
           append_log: bool = False) -> int:
    """Write report.md (the LLM's text, or flags only with ``reason``) and run.log."""
    (out / "report.md").write_text(text if text is not None else report.flags_only(b, reason))
    write_log(out, log, append_log)
    log.info(f"Wrote {wrote} to {out}")
    return code


def ask_brine(b: dict, system: str, user: str, prompt_md: str, model: str | None,
              out: Path, log: Log, no_llm: bool = False,
              wrote: str = "report.md and run.log", append_log: bool = False) -> int:
    """Stages 5-6: leak check, Brine call, report.md and run.log. On any problem a
    flags-only report is written and 1 is returned (the one failure rule, spec §4)."""
    def done(code: int, reason: str | None = None, text: str | None = None) -> int:
        return finish(b, out, log, code, reason, text, wrote, append_log)

    if no_llm:
        for leak in sanitize.find_leaks(prompt_md):
            log.warn(f"prompt.md contains {leak}; a Brine call would be blocked.")
        return done(0, "run with --no-llm.")

    try:
        key = brine.load_key()
    except brine.BrineError as e:
        log.error(str(e))
        return done(1, "no Brine API key.")

    leaks = sanitize.find_leaks(prompt_md, key=key)
    if leaks:
        log.error("Not sending the prompt to Brine: it contains " + "; ".join(leaks) + ". "
                  "Check --run-note text and run directory names, then see prompt.md.")
        return done(1, "the leak check blocked the Brine call.")

    model = brine.model_name(model)
    try:
        client = brine.Client(key)
        log.info(f"Checking model {model} on Brine ...")
        client.check_model(model)
        log.info("Asking Brine for the report (this can take a minute) ...")
        completion = client.chat(model, system, user)
    except brine.BrineError as e:
        log.error(str(e))
        return done(1, f"the Brine call failed: {e}")
    log.info(f"Brine answered in {completion.latency_s:.1f} s; usage: "
             f"{json.dumps(completion.usage)}")
    return done(0, text=report.llm_report(completion.content, completion.model))


def run(directory: Path, model: str | None, log: Log | None = None) -> int:
    """Repeat stages 5-6 from the bundle.json and prompt.md in ``directory``, writing
    report.md there and adding to its run.log."""
    log = log or Log()
    if (directory / "run.log").exists():  # a separator in run.log only, not on the terminal
        stamp = datetime.now().isoformat(sep=" ", timespec="seconds")
        log.lines.append(f"\n--- Resumed from the Brine step, {stamp} ---")
    log.info(f"Found bundle.json and prompt.md in {directory.name}/: resuming from the "
             "Brine step.")
    try:
        b = json.loads((directory / "bundle.json").read_text())
    except (OSError, ValueError) as e:
        log.error(f"bundle.json could not be read ({e}). Rerun the analysis on the traces.")
        write_log(directory, log, append=True)
        return 1
    if (directory / "report.md").exists():
        log.info("Replacing the existing report.md.")
    prompt_md = (directory / "prompt.md").read_text()
    try:
        system, user = split_prompt(prompt_md)
    except ValueError as e:
        log.error(str(e))
        return finish(b, directory, log, 1, "prompt.md could not be read.", append_log=True)
    return ask_brine(b, system, user, prompt_md, model, directory, log, append_log=True)
