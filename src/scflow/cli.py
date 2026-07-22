"""The ``scflow`` command-line entry point.

    scflow train      --data pbmc --task_type iid
    scflow rl tune    --metric edistance --data pbmc
    scflow rl apply   --metric edistance --data pbmc
    scflow metrics

Each subcommand owns its own parser, so ``scflow rl apply ...`` and
``python -m scflow.rl.apply ...`` accept exactly the same flags. Dispatch here
is positional and explicit: everything after the command path is handed to the
owning module untouched, so a value that happens to look like a command name
(``--cell_type train``) is never swallowed.
"""

from __future__ import annotations

import sys
from typing import Callable

from . import train_cli
from .metrics import REGISTRY
from .rl import apply as rl_apply
from .rl import tune as rl_tune
from .rl.algorithms import available_algorithms

USAGE = """\
usage: scflow <command> [options]

commands:
  train              Flow-matching pretraining + evaluation (produces best.pt).
  rl tune            Hyper-parameter study for metric-driven RLOO fine-tuning.
  rl apply           Run one fixed RL configuration and report before/after.
  metrics            List registered metrics and algorithms.

Run a command with --help for its full options, e.g.
  scflow rl apply --help
"""


def _list_metrics() -> None:
    print("Registered metrics:\n")
    for name in sorted(REGISTRY):
        cls = REGISTRY[name]
        direction = "maximise" if cls.higher_is_better else "minimise"
        flags = []
        if cls.needs_control:
            flags.append("needs control cells")
        if cls.supports_gradient:
            flags.append("differentiable")
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {name:<12} {direction}{suffix}")
    print(f"\nAlgorithms: {', '.join(available_algorithms())}")


#: Command path -> the module main that owns it.
COMMANDS: dict[tuple[str, ...], Callable[[list[str]], None]] = {
    ("train",): train_cli.main,
    ("rl", "tune"): rl_tune.main,
    ("rl", "apply"): rl_apply.main,
    ("metrics",): lambda _argv: _list_metrics(),
}

_HELP_FLAGS = {"-h", "--help"}


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in _HELP_FLAGS:
        print(USAGE, end="")
        return

    # Longest command path first, so ("rl", "tune") beats ("rl",).
    for path in sorted(COMMANDS, key=len, reverse=True):
        if tuple(args[: len(path)]) == path:
            COMMANDS[path](args[len(path):])
            return

    if args[0] == "rl":
        print(USAGE, end="")
        sys.exit(0 if len(args) > 1 and args[1] in _HELP_FLAGS else 2)

    print(f"scflow: unknown command {args[0]!r}\n", file=sys.stderr)
    print(USAGE, end="", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
