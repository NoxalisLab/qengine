#!/usr/bin/env python3
"""Build the self-contained HTML page that replays recorded four-agent builds.

  build_page.py --meta meta.json --out demo.html --run qengine=DIR/run.json [--run vllm=DIR2/run.json]

Each --run is KEY=PATH: a run.json written by bench/agents.py, shown under the engine name
meta["engines"][KEY]. meta.json holds the labels and the comparison table printed under the replay
(see meta.example.json: its figures are those of 13 December 2026; replace them with your own
measurements before showing the page to anyone). The page embeds the data; it loads nothing from the
network.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", default=[], metavar="KEY=PATH", required=True)
    ap.add_argument("--template", default=os.path.join(HERE, "page_template.html"))
    a = ap.parse_args()
    meta = json.load(open(a.meta, encoding="utf-8"))
    runs = {}
    for spec in a.run:
        key, path = spec.split("=", 1)
        if key not in meta.get("engines", {}):
            sys.exit(f"--run {key}=...: meta.json has no engines[{key!r}] label")
        d = json.load(open(path, encoding="utf-8"))
        for s in d["samples"]:
            s.pop("agents", None)
        # test output, file lists and smoke-test text stay out of the page
        d["events"] = [{k: v for k, v in e.items() if k not in ("tail", "pytest", "files", "smoke")} for e in d["events"]]
        runs[key] = d
    t = open(a.template, encoding="utf-8").read()
    t = t.replace("/*DATA*/", json.dumps(runs, separators=(",", ":"))).replace("/*META*/", json.dumps(meta))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)
    print(a.out, len(t), "bytes, runs:", ", ".join(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
