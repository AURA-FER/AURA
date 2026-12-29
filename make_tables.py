import argparse
import json
from pathlib import Path

import pandas as pd

from aura.constants import DATASET_NAMES
from tables import COMPONENTS, DESIGNS, HOLDOUTS, SOURCES, TARGETS_B, UNSEEN_A

COLUMNS = ["protocol", "method", "setting", "run", "target", "accuracy"]
LABELS = {"erm": "ERM", "aura": "AURA (ours)", "aura_swad": "AURA + SWAD"}


def load_results(runs, external):
    rows = []
    for path in sorted(Path(runs).glob("*/*/*/seed_*/metrics.json")):
        protocol, method, setting, seed = path.parts[-5:-1]
        rows += [(protocol, method, setting, seed, target, value)
                 for target, value in json.loads(path.read_text(encoding="utf-8")).items()]
    results = pd.DataFrame(rows, columns=COLUMNS)
    if Path(external).exists():
        others = pd.read_csv(external, dtype={"run": str})
        results = pd.concat([results, others[COLUMNS]], ignore_index=True) if len(results) and len(others) else (
            others[COLUMNS] if len(others) else results)
    return results


def pivot(results, protocol, method, setting=None):
    part = results[(results["protocol"] == protocol) & (results["method"] == method)]
    if setting is not None:
        part = part[part["setting"] == setting]
    return part.pivot_table(index="run", columns="target", values="accuracy")


def cell(frame, target):
    return f"{frame[target].mean():.2f}" if target in frame else "--"


def average(frame, targets, deviation=True):
    if not set(targets) <= set(frame.columns):
        return "--"
    values = frame[targets].dropna().mean(axis=1)
    if values.empty:
        return "--"
    if deviation and len(values) > 1:
        return rf"{values.mean():.2f} $\pm$ {values.std(ddof=1):.2f}"
    return f"{values.mean():.2f}"


def external_methods(results, protocol):
    methods = results.loc[results["protocol"] == protocol, "method"].drop_duplicates()
    known = set(LABELS) | {variant for _, variant, _ in COMPONENTS} | {v for _, rows in DESIGNS for v, _ in rows}
    return [method for method in methods if method not in known]


def latex(header, body):
    lines = [r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for row in body:
        if isinstance(row, str):
            lines.append(rf"\multicolumn{{{len(header)}}}{{l}}{{\textit{{{row}}}}} \\")
        else:
            lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def names(datasets):
    return [DATASET_NAMES[dataset] for dataset in datasets]


def table_1(results):
    body = []
    for source in SOURCES:
        body.append(f"Trained on {DATASET_NAMES[source]}")
        unseen = [target for target in SOURCES if target != source]
        for method in [*external_methods(results, "protocol_a"), "aura"]:
            frame = pivot(results, "protocol_a", method, source)
            body.append([LABELS.get(method, method), *[cell(frame, target) for target in SOURCES],
                         average(frame, SOURCES), average(frame, unseen)])
    return latex(["Method", *names(SOURCES), "Mean", "Unseen"], body)


def table_2(results):
    body = []
    for method in ["erm", *external_methods(results, "protocol_b"), "aura"]:
        frame = pivot(results, "protocol_b", method)
        body.append([LABELS.get(method, method), *[cell(frame, target) for target in TARGETS_B],
                     average(frame, TARGETS_B)])
    return latex(["Method", *names(TARGETS_B), "Mean"], body)


def table_3(results):
    body = []
    for method in ["erm", *external_methods(results, "protocol_c"), "aura", "aura_swad"]:
        frame = pivot(results, "protocol_c", method)
        body.append([LABELS.get(method, method), *[cell(frame, target) for target in HOLDOUTS],
                     average(frame, HOLDOUTS)])
    return latex(["Method", *names(HOLDOUTS), "Avg."], body)


def table_5(results):
    body = []
    for number, variant, label in COMPONENTS:
        single = pivot(results, "protocol_a", variant, "rafdb")
        multiple = pivot(results, "protocol_c", variant)
        body.append([number, label, *[cell(single, target) for target in UNSEEN_A], average(single, UNSEEN_A),
                     average(multiple, HOLDOUTS)])
    return latex([r"\#", "Components", *names(UNSEEN_A), "P-A avg.", "P-C avg."], body)


def table_6(results):
    body = []
    for title, rows in DESIGNS:
        body.append(title)
        for variant, label in rows:
            body.append([label, average(pivot(results, "protocol_a", variant, "rafdb"), UNSEEN_A, False),
                         average(pivot(results, "protocol_c", variant), HOLDOUTS, False)])
    return latex(["Setting", "P-A", "P-C"], body)


BUILDERS = {1: table_1, 2: table_2, 3: table_3, 5: table_5, 6: table_6}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=int, nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--external", default="results/external.csv")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    results = load_results(args.runs, args.external)
    Path(args.output).mkdir(exist_ok=True)
    for number in args.tables:
        content = BUILDERS[number](results)
        (Path(args.output) / f"table_{number}.tex").write_text(content, encoding="utf-8")
        print(content)


if __name__ == "__main__":
    main()
