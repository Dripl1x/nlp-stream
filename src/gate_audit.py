import argparse
import time

import numpy as np
from scipy.stats import rankdata

from corpus import Check, Corpus, Digest, FilesHash, Hash, Read, Results, Root, Save, Traces
from history import Risk
from real_examples import Collect
from replay import Provenance, Reports, Translate, WriteTable
from stability import Predictor

Folder = Results / "stability-speech"


def Metrics(Y, Prob):
    Mask = Y != -1
    Y = Y[Mask].astype(np.float64)
    Prob = Prob[Mask].astype(np.float64)
    Count = int(Y.sum())
    Pairs = Count * (len(Y) - Count)
    Rank = rankdata(Prob)
    Auc = (Rank[Y == 1].sum() - Count * (Count + 1) / 2) / Pairs
    Brier = np.mean((Prob - Y) ** 2)
    Bins = np.minimum((10 * Prob).astype(int), 9)
    Gaps = np.bincount(Bins, weights = Prob - Y, minlength = 10)
    return {"n": len(Y), "positives": Count, "ROC_AUC": float(Auc), "Brier": float(Brier),
            "ECE_10": float(np.abs(Gaps).sum() / len(Y))}


def Predict(Split):
    Plan = Reports / "decision.json"
    if not Plan.is_file() or Split not in Read(Plan)["runs"]:
        raise ValueError("Сначала зафиксируйте план эксперимента")
    Labels = Corpus(Split)
    Original = Traces(Split, Labels)
    Keys = {Key: I for I, Key in enumerate(sorted(set(Record["key"] for Record in Labels.values())))}
    Usable = []
    for Id, Record in Labels.items():
        Record["key"] = Keys[Record["key"]]
        if Original[Id]["trace"][-1][1]:
            Usable.append(Id)
    Path = Folder / Split
    Files = ["gate_audit.py", "real_examples.py", "models/gate-speech/limited.npz", "models/gate-speech/risk.npz"]
    Setup = {"decision": Digest(Plan), "scripts": FilesHash(Files), "base": Provenance("base", ["legacy"]),
             "sources": Hash(Original), "order": Hash(Usable), "batch": 112, "group": 64,
             "audios": len(Labels), "kept": len(Usable)}
    Check(Path, Setup)
    Blocks = [(Path / f"part-{I:04}.npz", Usable[I:I + 64]) for I in range(0, len(Usable), 64)]
    Remaining = [(File, Ids) for File, Ids in Blocks if not File.exists()]
    if not Remaining:
        return
    Teacher = Translate("base")
    Old = Predictor(Root / "models/gate-opus/stability.npz")
    Limited = Risk(Root / "models/gate-speech/limited.npz")
    New = Risk(Root / "models/gate-speech/risk.npz")
    Start = time.monotonic()
    for I, (File, Ids) in enumerate(Remaining, 1):
        X, Y, Groups, Examples = Collect(Ids, Labels, Original, Teacher, 112)
        Previous = Old.Predict(X[:, :23])
        Short = Limited.Predict(X)
        Full = New.Predict(X)
        Temp = File.with_suffix(".writing.npz")
        np.savez_compressed(Temp, labels = Y, groups = Groups, old = Previous, limited = Short, full = Full)
        Temp.replace(File)
        Duration = time.monotonic() - Start
        print(f"{Split}   {I}/{len(Remaining)}  {I / len(Remaining):.1%}   {I / Duration:.2f} блок./с   Осталось {Duration * (len(Remaining) - I) / I:.0f} c", flush = True)


def Report(Split):
    Path = Folder / Split
    Setup = Read(Path / "settings.json")
    if Setup["decision"] != Digest(Reports / "decision.json"):
        raise ValueError("Другой план")
    Values = {Key: [] for Key in ["labels", "groups", "old", "limited", "full"]}
    for I in range(0, Setup["kept"], Setup["group"]):
        with np.load(Path / f"part-{I:04}.npz", allow_pickle = False) as File:
            for Key in Values:
                Values[Key].append(File[Key])
    Arrays = {Key: np.concatenate(Parts) for Key, Parts in Values.items()}
    Targets = Arrays["labels"]
    Rows = []
    for Name in ["old", "limited", "full"]:
        for Index, Label in enumerate(["prefix", "word", "reference"]):
            if Name == "old" and Index != 1:
                continue
            Scores = Arrays[Name] if Name == "old" else Arrays[Name][:, Index]
            Result = Metrics(Targets[:, Index], Scores)
            Rows.append({"split": Split, "model": Name, "label": Label, **Result})
            if Index == 1:
                print(Split, Name, Result["n"], round(Result["ROC_AUC"], 4), round(Result["Brier"], 4))
    return Rows


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--scores", action = "store_true")
    Args = Parser.parse_args()
    Rows = []
    for Split in ["audit", "tatoeba"]:
        if not Args.scores:
            Predict(Split)
        Rows.extend(Report(Split))
    WriteTable(Folder / "comparison.csv", Rows)
    Save(Folder / "comparison.json", Rows)
