import argparse
import time
from functools import partial
from itertools import product
from statistics import mean

from corpus import Corpus, Hash, Read, Results, Save
from draft import Draft
from fluent import Fluent
from instant import Words
from quality import Events
from replay import Load, PathFor, WriteTable
from smooth_scores import Aggregate, Reader


def Check(Rows, Factory):
    Values = []
    Missed = 0
    Passed = 0
    Used = 0
    for Row in Rows.values():
        Frames = Events(Row, Factory())
        Final = Words(Frames[-1][1])
        if not Final:
            Missed += 1
            continue
        Detail = Reader(Frames)
        Values.append(Detail)
        for T, Line in Frames:
            Shown = Words(Line)
            if Shown:
                Passed += int(Shown[0] == Final[0])
                Used += 1
                break
    Scores = Aggregate(Values)
    for K in ("show1", "show3", "stable1", "stable3", "show5", "stable5"):
        Scores["mean_" + K] = round(mean(V[K] for V in Values if K in V), 5)
    Scores["correct_start"] = round(Passed / Used, 5)
    for K in (1, 3, 5):
        First = f"show{K}"
        Stable = f"stable{K}"
        Valid = [V for V in Values if Stable in V]
        Scores[f"unchanged{K}"] = sum(V[First] == V[Stable] for V in Valid)
    Scores["within_1_5"] = sum(V.get("stable3", float("inf")) <= 1.5 for V in Values)
    Scores["within_2"] = sum(V.get("stable3", float("inf")) <= 2 for V in Values)
    Scores["empty"] = Missed
    return Scores


def Candidates():
    Choices = product([0.25, 0.40, 0.50, 0.55, 0.65], [0.20, 0.30, 0.35, 0.40, 0.45], [0.74, 0.86, 0.98, 1.1])
    Options = [[A, B, C, 0.62, 0.64] for A, B, C in Choices]
    Expanded = product([0.40, 0.50, 0.55, 0.65], [0.35, 0.45, 0.50, 0.60], [0.40, 0.50, 0.60, 0.70])
    Options.extend([A, B, 1.10, 0.62, 0.64, Fifth] for A, B, Fifth in Expanded)
    return Options


def LoadDev(Model, Tag, Mode):
    if Tag == "v5":
        Folder = Results / "instant-dev" / "both-strip-103"
        return {Id: Read(Folder / f"{Id}.json") for Id in Corpus("dev")}
    return Load(PathFor("dev", Model, Tag), Mode)


def Search(Model, Tag, Mode):
    Rows = LoadDev(Model, Tag, Mode)
    Folder = Results / "draft" / f"{Model}-{Tag}-{Mode}"
    Folder.mkdir(exist_ok = True, parents = True)
    Plans = Candidates()
    Table = []
    Config = {"data": Hash(Rows), "candidates": Plans}
    Start = time.monotonic()
    Table.append({"view": "v5", **Check(Rows, Fluent)})
    for N, Props in enumerate(Plans, 1):
        Factory = partial(Draft, *Props)
        Table.append({"view": str(N), **Check(Rows, Factory)})
        if N % 8 == 0:
            Elapsed = time.monotonic() - Start
            print(f"{N}/{len(Plans)}  {N / len(Plans):.1%}   {N / Elapsed:.2f} режима/с   Осталось {Elapsed * (len(Plans) - N) / N:.0f} c", flush = True)
    WriteTable(Folder / "scores.csv", Table)
    Save(Folder / "settings.json", Config)
    return Table


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--model", default = "base")
    Parser.add_argument("--tag", default = "v5")
    Parser.add_argument("--mode", default = "legacy")
    Args = Parser.parse_args()
    Search(Args.model, Args.tag, Args.mode)
