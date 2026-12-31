"""What came of the tests and the rover, as Markdown for the page of a run.   python summary.py tests.xml [result.json]"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def tests(f: Path) -> list[str]:
    if not f.is_file():
        return ["**The tests didn't finish**, so there are no results."]
    cases = [(c.get("classname", ""), c.get("name", ""), "failed" if c.find("failure") is not None else "skipped" if c.find("skipped") is not None else "passed") for c in ET.parse(f).iter("testcase")]
    first, more = [c for c in cases if not c[0].endswith(", once more")], {(a.removesuffix(", once more"), b): s for a, b, s in cases if a.endswith(", once more")}
    names = lambda state: [f"`{a}.{b}`" for a, b, s in first if s == state]
    out = [f"**{len(names('passed'))} passed, {len(names('skipped'))} skipped, {len(names('failed'))} failed** at the first try, of {len(first)} tests."]
    if failed := [f"`{a}.{b}`" + (" (passed when run again by itself)" if more.get((a, b)) == "passed" else "") for a, b, s in first if s == "failed"]:
        out += ["", "Failed:", *(f"- {x}" for x in failed)]
    if names("skipped"):
        out += ["", "Skipped, because a program that they need isn't here:", *(f"- {x}" for x in names("skipped"))]
    return out


def rover(f: Path) -> list[str]:
    if not f.is_file():
        return ["", "**The rover demo didn't get to its end.**"]
    r = json.loads(f.read_text(encoding="utf-8"))
    line = lambda name, x: f"| {name} | {x['travel_mm']:.0f} mm | {x['left_to_the_wall_mm']:.0f} mm | {sum(s == 'met' for s in x['goals'].values())} of {len(x['goals'])} |"
    return ["", "| Rover, simulated | drove | left to the wall | goals met |", "|---|---|---|---|", line("Reacts too late", r["too_late"]), line("Corrected", r["corrected"]), "",
            *(f"Still open: {w['what']}. {w['said']}" for w in r["warnings"])]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(tests(Path(sys.argv[1])) + (rover(Path(sys.argv[2])) if len(sys.argv) > 2 else [])))
