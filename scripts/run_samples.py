"""Generate the two required sample runs against the REAL APIs (needs .env keys).
    python scripts/run_samples.py
Run 1: clear request, goes straight through.  Run 2: ambiguous request, pauses, answered with scripted replies."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scout.runner import run_scout, save_run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "samples"


def main():
    out = run_scout({"role": "Data Analyst", "location": "Bangalore"},
                    answer_clarify=lambda qs: (_ for _ in ()).throw(RuntimeError("unexpected pause: " + str(qs))))
    save_run(out, ROOT / "01_clear_data_analyst_bangalore")

    scripted = ["Software engineer (backend, Python)", "Houston city, not the whole state"]
    out = run_scout({"role": "Engineer", "location": "Texas"},
                    answer_clarify=lambda qs: [scripted[i] if i < len(scripted) else "No preference" for i in range(len(qs))])
    save_run(out, ROOT / "02_ambiguous_engineer_texas")
    print("Samples written to", ROOT)


if __name__ == "__main__":
    main()
