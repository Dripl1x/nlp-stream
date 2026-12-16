"""Recompute the FLEURS and MCIF-ST comparisons from the recorded outputs."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU

Data = Path(__file__).resolve().parents[1] / "data"
Rate = 16000
Draws = 10000


def Read(Name):
    with gzip.open(Data / (Name + ".jsonl.gz"), "rt", encoding="utf-8") as File:
        for Line in File:
            yield json.loads(Line)


def Words(Text):
    return re.findall(r"\b\w+\b", Text.casefold())


def Display(Row, Version):
    Record = Row["versions"][Version]
    End = Row["samples"]
    Previous, Stable = [], []
    Edits = 0
    for Time, Line in Record["screen"]:
        Current = Words(Line)
        Shared = 0
        for A, B in zip(Previous, Current):
            if A != B:
                break
            Shared += 1
        Edits += Shared < len(Previous)
        # Replacing a word also resets the stability times of all later words.
        Stable = Stable[:Shared] + [Time] * (len(Current) - Shared)
        Previous = Current
    if Previous != Words(Record["text"]):
        raise ValueError(f'Last screen differs from translation for {Row["id"]}')
    Early = len(Stable) >= 3 and Stable[2] <= 2 * Rate
    return Edits, Early, sum(T < End for T in Stable), len(Stable)


def LAAL(Row, Version):
    Times = Row["versions"][Version]["token_times"]
    End = Row["samples"]
    if not Times:
        return End / Rate
    # Stop at the first token committed after reading the entire source.
    Last = Times.index(End) + 1 if End in Times else len(Times)
    Length = max(len(Times), Row["reference_tokens"])
    Ideal = End * (Last - 1) / (2 * Length)
    return (sum(Times[:Last]) / Last - Ideal) / Rate


def Interval(Name, Changes, Digits):
    Low, High = np.quantile(Changes[1:], [.025, .975])
    print(f"{Name:<29} {Changes[0]:+.{Digits}f}  [{Low:+.{Digits}f}, {High:+.{Digits}f}]")


def Fleurs(Rows):
    # Repeated readings of one sentence stay together in each bootstrap sample.
    Keys, Index = np.unique([R["key"] for R in Rows], return_inverse=True)
    N = len(Keys)
    Random = np.random.default_rng(42)
    Counts = Random.multinomial(N, np.full(N, 1 / N), size=Draws)
    Weights = np.vstack((np.ones(N), Counts))
    Metric = BLEU(tokenize="13a", force=True)
    References = [[R["target"] for R in Rows]]
    Runs = {}
    print(f"FLEURS test, {len(Rows)} recordings, {N} sentences")
    print("       Edits    Three by 2 s    Before end     BLEU    LAAL (s)")
    for Version in ("v5", "v6"):
        Texts = [R["versions"][Version]["text"] for R in Rows]
        # Sum n-gram counts before computing corpus BLEU on each resample.
        Parts = Metric._extract_corpus_statistics(Texts, References)
        Metrics = [Display(R, Version) for R in Rows]
        Edits, Early, Before, Length = np.sum(Metrics, axis=0)
        Groups = np.zeros((N, 2 + len(Parts[0])))
        np.add.at(Groups, Index, np.column_stack((np.ones(len(Rows)), np.array(Metrics)[:, 0], Parts)))
        Totals = Weights @ Groups
        Scores = np.array([Metric._compute_score_from_stats(T[2:].tolist()).score for T in Totals])
        Changes = Totals[:, 1] / Totals[:, 0]
        Runs[Version] = Changes, Scores
        Lag = mean(LAAL(R, Version) for R in Rows)
        print(f"{Version}    {Edits / len(Rows):6.3f}       {Early:3d}/{len(Rows)}"
              f"         {Before / Length:6.2%}    {Scores[0]:6.2f}      {Lag:5.2f}")
    print("\nv6 minus v5 (95% CI)")
    Interval("Edits per recording", Runs["v6"][0] - Runs["v5"][0], 3)
    Interval("BLEU", Runs["v6"][1] - Runs["v5"][1], 3)


def XComet(Entry):
    Weights = (.12, .33, .33)
    Regression = sum(W * min(1., max(0., X)) for W, X in zip(Weights, Entry["regression"], strict=True))
    Minor, Major, Critical = Entry["errors"]
    Penalty = min(25, Minor + 5 * Major + 10 * Critical)
    Score = Regression + .22 * (1 - Penalty / 25)
    if Score != Entry["score"]:
        raise ValueError("Inconsistent XCOMET components")
    return Score


def Compare(Language, Method, Base, Runs):
    Differences = defaultdict(list)
    Changed = 0
    for A, B in zip(Runs[Language, Method], Runs[Language, Base], strict=True):
        First, Second = A["segment"], B["segment"]
        if A["talk"] != B["talk"] or any(First[K] != Second[K] for K in ("index", "reference")):
            raise ValueError("Mismatched MCIF-ST segments")
        Changed += First["prediction"] != Second["prediction"]
        Differences[A["talk"]].append(XComet(A["xcomet"]) - XComet(B["xcomet"]))
    # Resample talks, weighting each segment equally within the selected talks.
    N = len(Differences)
    Sums = np.array([sum(D) for D in Differences.values()])
    Sizes = np.array([len(D) for D in Differences.values()])
    Index = np.random.default_rng(2026).integers(N, size=(Draws, N))
    Sample = Sums[Index].sum(axis=1) / Sizes[Index].sum(axis=1)
    Interval(f"{Language} {Method} - {Base}", np.r_[Sums.sum() / Sizes.sum(), Sample], 4)
    return Changed


def MCIF():
    from omnisteval.data import Instance
    from omnisteval.scoring import YAALScorer

    Runs = defaultdict(list)
    for Row in Read("mcif"):
        Runs[Row["language"], Row["method"]].append(Row)
    Scorer = YAALScorer(is_longform=True)
    print("\nMCIF-ST development set")
    print("                         BLEU    XCOMET-XL    LongYAAL (s)")
    for (Language, Method), Rows in Runs.items():
        Unit = "char" if Language == "zh" else "word"
        Metric = BLEU(tokenize="zh" if Language == "zh" else "13a", force=True)
        Hypotheses, References, Delays = [], [], []
        for Row in Rows:
            Segment = Row["segment"]
            Hypotheses.append(Segment["prediction"])
            References.append(Segment["reference"])
            Item = Instance.from_dict(Segment, latency_unit=Unit)
            Delay = Scorer.compute(Item) if Item.emission_cu else None
            if Delay is not None:
                Delays.append(Delay)
        Score = Metric.corpus_score(Hypotheses, [References]).score
        Quality = mean(XComet(R["xcomet"]) for R in Rows)
        print(f"{Language}  {Method:<17}  {Score:6.2f}       {Quality:.4f}          {mean(Delays) / 1000:.2f}")
    print("\nXCOMET-XL differences (95% CI)")
    for Language, Base in Runs:
        Method = "repetition" if Language == "zh" else "sentence"
        if Base != Method:
            Changed = Compare(Language, Method, Base, Runs)
            if Language == "zh":
                print(f"Chinese segments changed: {Changed}/{len(Runs[Language, Base])}")


def Example(Rows, Id):
    Row = next((R for R in Rows if R["id"] == Id), None)
    if Row is None:
        raise SystemExit(f"Unknown FLEURS recording: {Id}")
    print(Row["source"])
    print(Row["target"])
    Streams = {"GigaAM": Row["transcript"]}
    for Version in ("v5", "v6"):
        Streams[Version] = Row["versions"][Version]["screen"]
    for Name, Events in Streams.items():
        print(f"\n{Name}")
        Previous = ""
        for Time, Text in Events:
            if Text != Previous:
                print(f"{Time / Rate:5.2f}  {Text}")
                Previous = Text


if __name__ == "__main__":
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--example", help="show the sequence of subtitles for a FLEURS recording")
    Args = Parser.parse_args()
    Rows = list(Read("fleurs"))
    if Args.example:
        Example(Rows, Args.example)
    else:
        Fleurs(Rows)
        MCIF()
