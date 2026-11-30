"""Run the numerical checks for the November 2026 statistical proofs."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so the assertions execute.")
    scripts = sorted(Path(__file__).with_name("checks").glob("*.py"))
    if not scripts:
        raise SystemExit("The checks directory is missing or empty.")
    for script in scripts:
        print(f"\n{script.name}", flush=True)
        run_path(str(script), run_name="__main__")
    print(f"\nAll {len(scripts)} check scripts passed.")
