"""Q5: five judge runs on each of the three fixtures (15 calls), locally."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from run_judge_test import CASES, FULL_BRIEF, run_brief


async def main() -> None:
    rows = await run_brief("q5", FULL_BRIEF, 5)
    matches = sum(row["verdict"] == row["expected"] for row in rows)
    print(f"Q5 matches: {matches}/15")
    for name, expected in CASES.items():
        verdicts = [row["verdict"] for row in rows if row["case"] == name]
        print(f"  {name}: {verdicts} (reference {expected})")
    out = Path(__file__).resolve().parent / "out" / "q5-15.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    asyncio.run(main())
