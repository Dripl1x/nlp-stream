import argparse
import csv
import statistics
import time

import numpy as np

from corpus import FilesHash, Read, Results, Save
from speech_turns import Split as Detector
from turn_eval import Errors


def Decisions(Trace, Scores, Setting, Class = Detector):
    Rule = Class(Setting)
    Time = 0
    Points = []
    if len(Trace["values"]) != len(Scores):
        raise ValueError("Разные длины")
    for P, Energy in zip(Scores, Trace["values"]):
        Size = min(640, Trace["size"] - Time)
        Time += Size
        if Rule.Tick(P, Energy, Size) == "end":
            Points.append(Time)
    if Rule.Length > 0:
        Points.append(Time)
    return Points


def Compare(Split, Modes, Class = Detector, Gain = 1):
    Data = []
    Path = Results / f"voice-{Split}"
    if Gain != 1:
        Path = Results / f"voice{Gain}-{Split}"
    for File in sorted((Results / f"energy-{Split}").glob("group-*.json")):
        Data.append((Read(File)["rows"], Read(Path / File.name)))
    Table = []
    Start = time.monotonic()
    for I, (Mode, Setting) in enumerate(Modes.items(), 1):
        for Key in Data[0][0]:
            Delays = []
            Extra = 0
            Missed = 0
            for Traces, Signals in Data:
                Trace = Traces[Key]
                Found = Decisions(Trace, Signals[Key], Setting, Class)
                Times, Over, Under = Errors(Trace, Found, Key == "native")
                Delays.extend(Times)
                Extra += Over
                Missed += Under
            Row = {"split": Split, "mode": Mode, "condition": Key,
                   "correct": len(Delays), "extra": Extra, "missed": Missed,
                   "median": round(statistics.median(Delays), 4), "mean": round(statistics.mean(Delays), 4),
                   "p90": round(float(np.quantile(Delays, 0.9)), 4)}
            Table.append(Row)
        Time = time.monotonic() - Start
        if I % 8 == 0 or I == len(Modes):
            print(f"{I}/{len(Modes)}   {I / len(Modes):.1%}   {I / Time:.2f} режима/с   Осталось {Time * (len(Modes) - I) / I:.0f} c", flush = True)
    return Table


def Cost(Mode, Table):
    Value = 0
    for Row in Table:
        if Row["mode"] != Mode:
            continue
        Weight = 1.0
        if Row["condition"] == "native":
            Weight = 3.0
        if Row["condition"].startswith("400"):
            Weight = 0.35
        N = Row["correct"] + Row["missed"]
        Penalty = (3.0 * Row["extra"] + 2.0 * Row["missed"]) / N
        Value += Weight * (Row["mean"] + Penalty)
    return Value


def Experiment(Split):
    Decision = Results / "speech-choice.json"
    Sources = FilesHash(["speech_eval.py", "speech_data.py", "turn_eval.py", "speech_turns.py", "turn_data.py"])
    Modes = {}
    if Split == "dev":
        for Entry, Exit in [(0.45, 0.2), (0.65, 0.35), (0.8, 0.5)]:
            for Gap in (160, 200, 240, 280, 320, 400, 480, 560):
                Key = f"{round(100 * Entry)}-{round(100 * Exit)}-{Gap}"
                Modes[Key] = [Entry, Exit, Gap]
                if Gap >= 320:
                    for Soft in [240, 320]:
                        Modes[f"{Key}-{Soft}"] = [Entry, Exit, Gap, Soft, 0.0003]
    else:
        Plan = Read(Decision)
        if Plan["sources"] != Sources:
            raise ValueError("Изменились условия")
        Modes["v6"] = Plan["limits"]
        if len(Plan["limits"]) > 3:
            Modes["vad"] = Plan["limits"][:3]
    Table = Compare(Split, Modes)
    with (Results / f"speech-turns-{Split}.csv").open("w", encoding = "utf-8-sig", newline = "") as Out:
        Writer = csv.DictWriter(Out, fieldnames = list(Table[0]))
        Writer.writeheader()
        Writer.writerows(Table)
    if Split == "dev":
        Costs = {Mode: Cost(Mode, Table) for Mode in Modes}
        Best = min(Costs, key = Costs.get)
        Save(Decision, {"sources": Sources, "dev": Best, "limits": Modes[Best], "loss": Costs})
        print(Best, Modes[Best], Costs[Best])


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Experiment(Parser.parse_args().split)
