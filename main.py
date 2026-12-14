"""CLI:  python main.py "Data Analyst" "Bangalore" [--seniority senior] [--remote] [--currency INR] [--review-plan]"""
import argparse
import sys

from scout.runner import run_scout, save_run

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


def ask(questions):
    print("\nThe agent needs a bit more detail:")
    return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(questions, 1)]


def review(plan):
    print("\nProposed search plan:")
    for k, v in plan.items():
        print(f"  {k}: {v}")
    reply = input("Press Enter to approve, or type what to change: ").strip()
    return True if not reply else {"feedback": reply}


def main():
    ap = argparse.ArgumentParser(description="Talent Market Scout")
    ap.add_argument("role"); ap.add_argument("location")
    ap.add_argument("--seniority"); ap.add_argument("--currency"); ap.add_argument("--details")
    ap.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"])
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--user-id", default="default"); ap.add_argument("--out", help="folder to save brief.json / brief.md")
    a = ap.parse_args()
    req = {"role": a.role, "location": a.location, "seniority": a.seniority, "currency": a.currency,
           "details": a.details, "work_mode": a.work_mode}
    out = run_scout(req, ask, review if a.review_plan else None, user_id=a.user_id)
    print("\n" + out["brief_markdown"])
    if a.out:
        save_run(out, a.out); print(f"Saved to {a.out}/")


if __name__ == "__main__":
    main()