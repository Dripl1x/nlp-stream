import argparse
import csv
import statistics
import time

import numpy as np

from corpus import FilesHash, Read, Results, Save
from turns import Original, Pause, Rate


def Decisions(Trace, Limits):
    Rule = Pause(Limits)
    End = Trace["size"]
    Points = []
    Time = 0
    for Energy in Trace["values"]:
        Size = min(640, End - Time)
        Time += Size
        if Rule.Tick(Energy, Size) == "end":
            Points.append(Time)
    if Rule.Length > 0:
        Points.append(Time)
    return Points


def Errors(Trace, Points, Native):
    Matched = []
    Spans = Trace["marks"]
    Used = set()
    for I, (Start, End) in enumerate(Spans):
        Left = End
        if Native:
            Left = End - 1600
        Right = min(End + Rate, Trace["size"])
        if I + 1 < len(Spans):
            Right = min(Right, Spans[I + 1][0])
        for P in Points:
            if Left <= P <= Right and P not in Used:
                Matched.append((P - End) / Rate)
                Used.add(P)
                break
    return Matched, len(Points) - len(Used), len(Spans) - len(Used)


def Run(Split, Modes):
    Data = [Read(F) for F in sorted((Results / f"energy-{Split}").glob("group-*.json"))]
    Baseline = Read(Results / f"boundaries-{Split}.json")
    if len(Data) != len(Baseline["groups"]):
        raise ValueError("Не все данные готовы")
    Report = []
    Initial = time.monotonic()
    for Index, (Name, Limits) in enumerate(Modes.items(), 1):
        for Condition in Data[0]["rows"]:
            Delays = []
            Extra = 0
            Missed = 0
            for Group, Saved in zip(Data, Baseline["groups"]):
                Row = Group["rows"][Condition]
                Points = Decisions(Row, Limits)
                if Name == "v5" and Condition in ["1000", "1000-noise"]:
                    Key = "clean-adaptive"
                    if Condition.endswith("noise"):
                        Key = "noise-adaptive"
                    if Saved["ids"] != Group["ids"] or Saved[Key] != Points:
                        raise ValueError(f"Другая последовательность границ в {Group['ids'][0]}, {Key}")
                Times, Over, Under = Errors(Row, Points, Condition == "native")
                Delays.extend(Times)
                Extra += Over
                Missed += Under
            Row = {"split": Split, "mode": Name, "condition": Condition, "correct": len(Delays),
                   "extra": Extra, "missed": Missed, "median": round(statistics.median(Delays), 4),
                   "mean": round(statistics.mean(Delays), 4), "p90": round(float(np.quantile(Delays, 0.9)), 4)}
            Report.append(Row)
        Time = time.monotonic() - Initial
        print(f"{Index}/{len(Modes)}   {Index / len(Modes):.1%}   {Index / Time:.2f} режима/с   Осталось {Time * (len(Modes) - Index) / Index:.0f} c", flush = True)
    return Report


def Experiment(Split):
    Decision = Results / "turn-choice.json"
    Sources = FilesHash(["turns.py", "turn_eval.py", "turn_data.py"])
    Modes = {"v5": Original}
    if Split == "dev":
        for Milliseconds in [240, 280, 320, 360, 400, 440, 480, 520, 600, 720]:
            Modes[str(Milliseconds)] = (Milliseconds, 18000, min(360, Milliseconds), 28000)
    else:
        Plan = Read(Decision)
        if Plan["sources"] != Sources:
            raise ValueError("Изменились правила")
        Modes["v6"] = Plan["limits"]
    Rows = Run(Split, Modes)
    with (Results / f"turns-{Split}.csv").open("w", encoding = "utf-8-sig", newline = "") as Out:
        Table = csv.DictWriter(Out, fieldnames = list(Rows[0]))
        Table.writeheader()
        Table.writerows(Rows)
    if Split == "dev":
        Loss = {}
        for Mode in Modes:
            Cost = 0
            for Row in Rows:
                if Row["mode"] == Mode:
                    Weight = 1.0
                    if Row["condition"] == "native":
                        Weight = 3.0
                    if Row["condition"].startswith("400"):
                        Weight = 0.35
                    N = Row["correct"] + Row["missed"]
                    Bad = (3.0 * Row["extra"] + 2.0 * Row["missed"]) / N
                    Cost += Weight * (Row["mean"] + Bad)
            Loss[Mode] = Cost
        Key = min(Loss, key = Loss.get)
        Save(Decision, {"sources": Sources, "dev": Key, "limits": Modes[Key], "loss": Loss})
        print("Выбрано", Key, flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Experiment(Parser.parse_args().split)
