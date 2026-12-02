"""qam data|train|portfolio EXPERIMENT. The task picks the executor and the experiments folder."""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from qam.common.config import load_experiment
from qam.common.errors import ConfigError, NotBuiltError
from qam.data_processing.processor import DataProcessor
from qam.model.trainer import Trainer
from qam.portfolio.simulator import Simulator

EXECUTORS = {"data": DataProcessor, "train": Trainer, "portfolio": Simulator}
log = logging.getLogger("qam.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qam")
    tasks = parser.add_subparsers(dest="task", required=True)
    data = tasks.add_parser("data", help="build the feature and target tables of a model experiment")
    data.add_argument("experiment", help="name of a file in model/experiments/")
    data.add_argument("--start", type=dt.date.fromisoformat, help="overrides data.period.start (warns if it differs)")
    data.add_argument("--end", type=dt.date.fromisoformat, help="overrides data.period.end (warns if it differs)")
    train = tasks.add_parser("train", help="train, predict the test blocks, evaluate")
    train.add_argument("experiment", help="name of a file in model/experiments/")
    portfolio = tasks.add_parser("portfolio", help="strategies, PnL with costs, statistics")
    portfolio.add_argument("experiment", help="name of a file in portfolio/experiments/")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    executor = EXECUTORS[args.task]
    # Only when no handler would print the error (plain command line); a host that configured logging,
    # on qam or on the root (basicConfig), keeps control and the error is printed once.
    handler = None
    if not log.hasHandlers():
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(f"qam {args.task}: %(message)s"))
        log.addHandler(handler)
    try:
        exp, resolved = load_experiment(
            args.task,
            args.experiment,
            executor.Config,
            start=getattr(args, "start", None),
            end=getattr(args, "end", None),
        )
        executor(exp, resolved, args.experiment).run()
    except (ConfigError, NotBuiltError) as err:
        # Expected failures need only the message; anything else is a bug and keeps its traceback.
        log.error("%s", err)
        return 1
    finally:
        if handler is not None:
            log.removeHandler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
