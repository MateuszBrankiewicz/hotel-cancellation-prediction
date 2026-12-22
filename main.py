"""Uruchamia cały projekt po kolei: EDA → przygotowanie danych → modele → strojenie + MLP → ewaluacja.

    python main.py            # wszystkie etapy
    python main.py 3 5        # wybrane etapy
"""
import runpy
import sys
import time
from pathlib import Path

SCRIPTS = sorted((Path(__file__).parent / "scripts").glob("0*.py"))

if __name__ == "__main__":
    wanted = {int(a) for a in sys.argv[1:]}
    for script in SCRIPTS:
        if wanted and int(script.name[:2]) not in wanted:
            continue
        print(f"\n{'=' * 80}\n▶ {script.name}\n{'=' * 80}")
        t0 = time.perf_counter()
        runpy.run_path(str(script), run_name="__main__")
        print(f"✔ {script.name} – {time.perf_counter() - t0:.0f} s")
