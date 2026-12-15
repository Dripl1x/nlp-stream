import argparse
import csv
import json

import numpy as np
from sacrebleu.metrics import BLEU

from commit import Data, Files, References, Root, Rate, Tokenizer, Lag, Save
from compare import Check, Models

Results = Root / "results"


def Groups(Ids, Split):
    Metadata = (Data / f"en_us_{Split}.tsv").read_text(encoding = "utf-8").splitlines()
    Mapping = {}
    for Line in Metadata:
        Key, File = Line.split("\t")[:2]
        Mapping[File[:-4]] = Key
    return np.unique([Mapping[Id] for Id in Ids], return_inverse = True)[1]


def Series(Folder, Ids, Ref, Groups, Weights):
    Scorer = BLEU(tokenize = "13a")
    Hypotheses = []
    Delays = []
    for Id, Reference in zip(Ids, Ref):
        Row = json.loads((Folder / f"{Id}.json").read_text(encoding = "utf-8"))
        Times = []
        Parts = []
        for Position, Segment in Row["events"]:
            Parts.append(Segment)
            Times.extend([Position / Rate] * len(Tokenizer.encode(Segment)))
        Hypotheses.append(" ".join(Parts))
        Length = max(len(Times), len(Tokenizer.encode(Reference)))
        Delays.append(Lag(Times, Row["length"] / Rate, Length))
    Statistics = Scorer._extract_corpus_statistics(Hypotheses, [Ref])
    Rows = np.column_stack([Statistics, Delays, np.ones(len(Ids))])
    Sums = np.zeros((Weights.shape[1], Rows.shape[1]))
    np.add.at(Sums, Groups, Rows)
    Totals = Weights @ Sums
    Values = []
    for Row in Totals:
        Score = Scorer._compute_score_from_stats(Row[:10]).score
        Values.append([Score, Row[-2] / Row[-1]])
    Summary = json.loads((Folder / "summary.json").read_text(encoding = "utf-8"))
    Expected = [Summary["BLEU"], Summary["LAAL"]]
    if not np.allclose(Expected, Values[0], atol = 0.000001, rtol = 0):
        raise ValueError(f"Ошибка пересчёта для {Folder.name}")
    return np.array(Values)


def Interval(Values):
    Rows = {}
    for Index, Label in enumerate(["BLEU", "LAAL"]):
        Bounds = np.quantile(Values[1:, Index], [0.025, 0.975])
        Rows[Label] = [float(Values[0, Index]), float(Bounds[0]), float(Bounds[1])]
    return Rows


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("modes", nargs = "+")
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cuda")
    Parser.add_argument("--model", default = "quick")
    Parser.add_argument("--extra", action = "store_true")
    Args = Parser.parse_args()
    Name = "QuickMT"
    Suffix = ""
    if Args.model == "opus":
        Name = "OPUS"
        Suffix = "-opus"
    if Args.extra:
        Suffix = "-final"
    Ids = Files("test")
    Targets = References("test")
    Ref = [Targets[Id] for Id in Ids]
    Index = Groups(Ids, "test")
    Count = int(max(Index)) + 1
    Generator = np.random.default_rng(42)
    Weights = Generator.multinomial(Count, np.ones(Count) / Count, size = 3000)
    Weights = np.vstack([np.ones(Count), Weights])
    with (Results / "comparison.csv").open("r", encoding = "utf-8-sig") as File:
        Table = list(csv.reader(File))
    for Row in Table[2:]:
        Row[0] = "OPUS. " + Row[0]
    Outputs = {"groups": Count, "resamples": len(Weights) - 1, "intervals": {}, "differences": {}}
    Samples = {}
    Base = Results / Models[0][1]
    Samples["OPUS"] = Series(Base, Ids, Ref, Index, Weights)
    for Mode in Args.modes:
        Folder = Results / f"test-{len(Ids)}-{Args.model}-{Args.device}-{Mode}"
        Metrics = Check(Folder, Ids, Ref)
        Table.append([Name + ". " + Mode] + Metrics)
        Samples[Mode] = Series(Folder, Ids, Ref, Index, Weights)
        print(Mode, Metrics)
    for Name, Values in Samples.items():
        Outputs["intervals"][Name] = Interval(Values)
        if Name != Args.modes[0]:
            Delta = Samples[Args.modes[0]] - Values
            Outputs["differences"][Args.modes[0] + " − " + Name] = Interval(Delta)
    Save(Results / f"intervals{Suffix}.json", Outputs)
    with (Results / f"scores{Suffix}.csv").open("w", encoding = "utf-8-sig", newline = "") as Out:
        csv.writer(Out).writerows(Table)
    print(Outputs["differences"])


if __name__ == "__main__":
    Main()
