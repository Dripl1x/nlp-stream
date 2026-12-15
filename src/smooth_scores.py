import csv
import hashlib
from statistics import mean, median
import numpy as np

from captions import Format
from commit import Files, Root, Save, References
from instant import Words
from instant_scores import Fixed, Read, Visible
from intervals import Groups, Series, Interval
from preview import Common, Measure, Preview, Summary
from steady import Steady

Results = Root / "results"


def Screen(Row, View):
    Events = []
    Previous = ""
    for Step in Row["steps"]:
        T, Prefix = Step[:2]
        Final = T == Row["length"]
        Line = View.Show(Step, Final)
        if not Prefix.startswith(Previous) or not Line.startswith(Prefix):
            raise ValueError("Изменилось подтверждённое начало")
        Tail = Line[len(Prefix):]
        if len(Tail.split()) > 3 or any(Char.isdigit() for Char in Tail):
            raise ValueError("Некорректный предварительный текст")
        Previous = Prefix
        Events.append((T / 16000, Line))
    if Events[-1][1] != Fixed(Row)[-1][1]:
        raise ValueError("Нарушена фиксация перевода")
    return Events


def Reader(Events):
    Row = Measure(Events)
    Last = []
    Times = []
    Exposure = 0
    for Time, Line in Events:
        Current = Words(Line)
        Shared = Common(Last, Current)
        # Сколько времени были видны слова, которые потом убрали.
        Exposure += sum(Time - T for T in Times[Shared:])
        Times = Times[:Shared] + [Time] * (len(Current) - Shared)
        Last = Current
    Row["exposure"] = Exposure
    Row["stable_mean"] = mean(Times)
    return Row


def Aggregate(Records):
    Totals = Summary(Records)
    for K in ("show3", "stable3", "edits"):
        Totals["p90_" + K] = round(float(np.quantile([R[K] for R in Records if K in R], 0.9)), 4)
    for K in ("exposure", "stable_mean"):
        Totals[K] = round(mean(R[K] for R in Records), 4)
    return Totals


def Study(Base, Split, Selection):
    Ids = Files(Split)
    Original = Base / f"instant-{Split}" / "both-strip-103"
    Output = Base / f"smooth-{Split}"
    Table = []
    Rows = {}
    Modes = Read(Output / "settings.json")["modes"]
    if Split == "test" and Modes != Selection["selected"]:
        raise ValueError("Не совпадают настройки")
    for Name in ["v4", "steady"] + Modes:
        Folder = Original if Name in ["v4", "steady"] else Output / Name
        Stats = Read(Folder / "summary.json")
        Values = []
        for Id in Ids:
            Record = Read(Folder / f"{Id}.json")
            Events = Visible(Record) if Name == "v4" else Screen(Record, Steady())
            Values.append(Reader(Events))
        Rows[Name] = Values
        Metrics = {K: round(Stats[K], 5) for K in ("BLEU", "chrF++", "AL", "LAAL")}
        Table.append({"split": Split, "mode": Name, "n": len(Ids), **Metrics, **Aggregate(Values)})
    return Table, Rows


def Bootstrap(Base, Rows, Selection):
    Ids = Files("test")
    Targets = References("test")
    Ref = [Targets[Id] for Id in Ids]
    Index = Groups(Ids, "test")
    Size = int(max(Index)) + 1
    Generator = np.random.default_rng(42)
    Weights = Generator.multinomial(Size, np.ones(Size) / Size, size = 10000)
    Weights = np.vstack([np.ones(Size), Weights])
    Counts = Weights @ np.bincount(Index)
    Baseline = Series(Base / "instant-test" / "both-strip-103", Ids, Ref, Index, Weights)
    Summary = {}
    for Name in ["steady"] + Selection["selected"]:
        Current = Baseline
        if Name != "steady":
            Current = Series(Base / "smooth-test" / Name, Ids, Ref, Index, Weights)
        Output = Interval(Current - Baseline)
        for K in ("edits", "erased", "exposure", "stable_mean"):
            Diffs = [A[K] - B[K] for A, B in zip(Rows[Name], Rows["v4"])]
            Sums = np.bincount(Index, weights = Diffs)
            Delta = (Weights @ Sums) / Counts
            Output[K] = [float(Delta[0])] + np.quantile(Delta[1:], [0.025, 0.975]).tolist()
        Summary[Name] = Output
    return Summary


def Main():
    Selection = Read(Results / "smooth-choice.json")
    if hashlib.sha256((Root / "steady.py").read_bytes()).hexdigest() != Selection["preview"]:
        raise ValueError("Изменилось правило показа")
    Dev, _ = Study(Results, "dev", Selection)
    Test, Values = Study(Results, "test", Selection)
    with (Results / "smooth.csv").open("w", newline = "", encoding = "utf-8-sig") as File:
        Writer = csv.DictWriter(File, fieldnames = list(Dev[0]))
        Writer.writeheader()
        Writer.writerows(Dev + Test)
    for Row in Test:
        print(Row, flush = True)
    Save(Results / "smooth-bootstrap.json", Bootstrap(Results, Values, Selection))


if __name__ == "__main__":
    Main()
