"""Uruchamianie etapów projektu.

    python -m hotel_cancellation                 # wszystkie etapy po kolei
    python -m hotel_cancellation eda models      # wybrane etapy
    python -m hotel_cancellation --list          # lista etapów
"""
from __future__ import annotations

import argparse
import importlib
import time
import warnings

from hotel_cancellation.experiments import STAGES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hotel_cancellation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="STAGE",
                        help=f"etapy do uruchomienia: {', '.join(STAGES)} (domyślnie wszystkie)")
    parser.add_argument("--list", action="store_true", help="wypisz dostępne etapy")
    args = parser.parse_args(argv)
    unknown = set(args.stages) - set(STAGES)
    if unknown:
        parser.error(f"nieznane etapy: {', '.join(sorted(unknown))}; dostępne: {', '.join(STAGES)}")
    if args.list:
        for i, (name, module) in enumerate(STAGES.items(), 1):
            doc = importlib.import_module(module).__doc__.strip().splitlines()[0]
            print(f"{i}. {name:9s} {doc}")
        return
    warnings.filterwarnings("ignore", category=FutureWarning)
    total = time.perf_counter()
    for name in args.stages or list(STAGES):
        print(f"\n{'=' * 80}\n▶ {name}\n{'=' * 80}")
        t0 = time.perf_counter()
        importlib.import_module(STAGES[name]).run()
        print(f"✔ {name}: {time.perf_counter() - t0:.0f} s")
    print(f"\nGotowe w {(time.perf_counter() - total) / 60:.1f} min. Wyniki: reports/figures, reports/tables")


if __name__ == "__main__":
    main()
