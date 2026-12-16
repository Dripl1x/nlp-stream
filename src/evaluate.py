"""Recompute the FLEURS and MCIF-ST comparisons from the recorded outputs."""

import argparse
import csv
import gzip
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

Data = Path(__file__).resolve().parents[1] / "data"
Rate = 16000
Draws = 10000


def Read(Name):
    with gzip.open(Data / (Name + ".jsonl.gz"), "rt", encoding="utf-8") as File:
        for Line in File:
            yield json.loads(Line)


def Words(Text):
    return re.findall(r"\b\w+\b", Text.casefold())


def Common(Previous, Current):
    Shared = 0
    for A, B in zip(Previous, Current):
        if A != B:
            break
        Shared += 1
    return Shared


def Display(Row, Version):
    Record = Row["versions"][Version]
    End = Row["samples"]
    Previous, Stable = [], []
    Edits = 0
    for Time, Line in Record["screen"]:
        Current = Words(Line)
        Shared = Common(Previous, Current)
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


def Bootstrap(Rows, Versions):
    # All readings of one sentence stay together in each paired bootstrap draw.
    Keys, Index = np.unique([R["key"] for R in Rows], return_inverse=True)
    N = len(Keys)
    Random = np.random.default_rng(42)
    Counts = Random.multinomial(N, np.full(N, 1 / N), size=Draws)
    Weights = np.vstack((np.ones(N), Counts))
    Metric = BLEU(tokenize="13a", force=True)
    References = [[R["target"] for R in Rows]]
    Runs = {}
    for Version in Versions:
        Texts = [R["versions"][Version]["text"] for R in Rows]
        # Corpus BLEU is nonlinear. Sum the n-gram counts before scoring each draw.
        Parts = Metric._extract_corpus_statistics(Texts, References)
        Lag = [LAAL(R, Version) for R in Rows]
        Edits = [Display(R, Version)[0] for R in Rows] if Version in ("v5", "v6") else np.zeros(len(Rows))
        Groups = np.zeros((N, 3 + len(Parts[0])))
        np.add.at(Groups, Index, np.column_stack((np.ones(len(Rows)), Lag, Edits, Parts)))
        Totals = Weights @ Groups
        Scores = np.array([Metric._compute_score_from_stats(T[3:].tolist()).score for T in Totals])
        Runs[Version] = {"BLEU": Scores, "LAAL": Totals[:, 1] / Totals[:, 0],
                         "edits": Totals[:, 2] / Totals[:, 0],
                         "empty": sum(not T.strip() for T in Texts),
                         "chrF++": CHRF(word_order=2).corpus_score(Texts, References).score}
    return Runs


def Fleurs(Rows):
    Shared = [R for R in Rows if all(R["versions"][V]["text"].strip() for V in ("v6", "hikari"))]
    Full = Bootstrap(Rows, ("v5", "v6", "regular", "hikari"))
    Loud = [R for R in Rows if R["rms_dbfs"] >= -40]
    print(f'FLEURS test, {len(Rows)} recordings, {len(set(R["key"] for R in Rows))} sentences')
    print("       Edits    Three by 2 s    Before end     BLEU    LAAL (s)")
    for Version in ("v5", "v6"):
        Run = Full[Version]
        _, Early, Before, Length = np.sum([Display(R, Version) for R in Rows], axis=0)
        print(f'{Version}    {Run["edits"][0]:6.3f}       {Early:3d}/{len(Rows)}'
              f'         {Before / Length:6.2%}    {Run["BLEU"][0]:6.2f}      {Run["LAAL"][0]:5.2f}')
    print("\nv6 minus v5 (95% CI)")
    Interval("Edits per recording", Full["v6"]["edits"] - Full["v5"]["edits"], 3)
    Interval("BLEU", Full["v6"]["BLEU"] - Full["v5"]["BLEU"], 3)
    for Label, Sample in (("All", Rows), ("Both nonempty", Shared), ("RMS >= -40 dBFS", Loud)):
        Runs = Full if Sample is Rows else Bootstrap(Sample, ("v6", "hikari"))
        print(f'\n{Label}: {len(Sample)} recordings, {len(set(R["key"] for R in Sample))} sentences')
        print("              Empty     BLEU   chrF++   LAAL (s)")
        for Version, Run in Runs.items():
            if Version == "v5":
                continue
            Name = {"v6": "v6", "regular": "v6, 320 ms", "hikari": "Hikari"}[Version]
            print(f'{Name:<13} {Run["empty"]:5}    {Run["BLEU"][0]:5.2f}   '
                  f'{Run["chrF++"]:6.2f}      {Run["LAAL"][0]:5.2f}')
        for Score in ("BLEU", "LAAL"):
            Interval(f"v6 minus Hikari, {Score}", Runs["v6"][Score] - Runs["hikari"][Score], 3)
    Late = sum(R["versions"]["hikari"]["flush_steps"] > 0 for R in Rows)
    print(f"\nHikari added text during the extra silent blocks on {Late}/{len(Rows)} clips.")
    Levels(Rows)


def Levels(Rows):
    # The observed levels have a gap between -45 and -35 dBFS.
    Readings = defaultdict(lambda: ([], []))
    for Row in Rows:
        Nonempty = bool(Row["versions"]["hikari"]["text"].strip())
        Readings[Row["key"]][Nonempty].append(Row["rms_dbfs"])
    Gaps = [mean(B) - mean(A) for A, B in Readings.values() if A and B]
    print(f"\nLower mean level for empty readings of the same sentence: {sum(G > 0 for G in Gaps)}/{len(Gaps)}")
    Quiet = [R["rms_dbfs"] for R in Rows if R["rms_dbfs"] < -40]
    Loud = [R["rms_dbfs"] for R in Rows if R["rms_dbfs"] >= -40]
    print(f"RMS ranges (dBFS): {min(Quiet):.2f} to {max(Quiet):.2f} and {min(Loud):.2f} to {max(Loud):.2f}")


def Meta(Rows, Directory):
    with zipfile.ZipFile(Directory / "evaluation_data_ids.zip") as Archive:
        Ids = Archive.read("evaluation_data_ids/s2tt_fleurs_ids/test_fleurs_eng-rus.ids").decode().splitlines()
    if Ids != [R["id"] for R in Rows]:
        raise ValueError("Different recordings or order")
    with zipfile.ZipFile(Directory / "seamless_streaming.zip") as Archive:
        Table = csv.DictReader(Archive.read("streaming_metrics/s2tt.csv").decode("utf-8-sig").splitlines())
        Points = sorted((float(R["threshold"]), float(R["bleu13a"]), float(R["LAAL"]))
                        for R in Table if R["src"] == "eng" and R["tgt"] == "rus")
    if len(Points) != 4:
        raise ValueError("Expected four English-to-Russian thresholds")
    print(f"\nMatched {len(Ids)} IDs to SeamlessStreaming, English to Russian")
    print("Threshold    BLEU    LAAL (s)")
    for Threshold, Score, Lag in Points:
        print(f"{Threshold:6.1f}      {Score:5.1f}      {Lag:.2f}")


def Prefixes(Record):
    if "emissions" in Record:
        for Time, Size in Record["emissions"]:
            yield Time, Record["text"][:Size]
    else:
        Text = ""
        for Time, Piece in Record["commits"]:
            Text = (Text + " " + Piece).strip()
            yield Time, Text


def CheckTimes(Rows, Model):
    import sentencepiece as spm

    Tokenizer = spm.SentencePieceProcessor(model_file=str(Model))
    for Row in Rows:
        if len(Tokenizer.encode(Row["target"])) != Row["reference_tokens"]:
            raise ValueError(f'Inconsistent reference length for {Row["id"]}')
        for Version, Record in Row["versions"].items():
            if "token_times" not in Record:
                continue
            Previous, Times, Text = [], [], ""
            for Time, Text in Prefixes(Record):
                # A word fragment may be split differently when the next character arrives.
                Current = Tokenizer.encode(Text)
                Shared = Common(Previous, Current)
                Times = Times[:Shared] + [Time] * (len(Current) - Shared)
                Previous = Current
            if Text != Record["text"] or Times != Record["token_times"]:
                raise ValueError(f'Inconsistent emissions for {Version}, {Row["id"]}')
    print(f"Verified SentencePiece times for {len(Rows)} recordings")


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
    Streams["Hikari"] = list(Prefixes(Row["versions"]["hikari"]))
    for Name, Events in Streams.items():
        print(f"\n{Name}")
        if not Events:
            print("No text emitted.")
        Previous = ""
        for Time, Text in Events:
            if Text != Previous:
                print(f"{Time / Rate:5.2f}  {Text}")
                Previous = Text


if __name__ == "__main__":
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--example", help="show the sequence of subtitles for a FLEURS recording")
    Parser.add_argument("--meta", type=Path, help="directory with the two original Meta archives")
    Parser.add_argument("--tokenizer", type=Path, help="check the token times with the SeamlessM4T tokenizer")
    Parser.add_argument("--fleurs-only", action="store_true", help="skip MCIF-ST")
    Args = Parser.parse_args()
    Rows = list(Read("fleurs"))
    if Args.meta:
        Meta(Rows, Args.meta)
    if Args.tokenizer:
        CheckTimes(Rows, Args.tokenizer)
    if Args.example:
        Example(Rows, Args.example)
    else:
        Fleurs(Rows)
        if not Args.fleurs_only:
            MCIF()
