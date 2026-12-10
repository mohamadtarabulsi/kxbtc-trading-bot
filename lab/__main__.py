"""Command line for the lab: python -m lab <command> [options].

    python -m lab fetch --days 7
    python -m lab backtest --all
    python -m lab train

Run `python -m lab <command> --help` for each command's options.
"""

import argparse
import sys

from . import backtest, fetch, train

COMMANDS = {"fetch": fetch, "backtest": backtest, "train": train}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, module in COMMANDS.items():
        sub = commands.add_parser(name, help=module.HELP, description=module.__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(sub)
        sub.set_defaults(run=module.run)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
