import csv
import io
import json
import zipfile

import numpy as np
from sacrebleu.metrics import BLEU

from commit import Files, References, Root, Tokenizer, Rate

Results = Root / "results"
Models = [
    ("Основной", "test-636-large-320-6-3-1-3-4-agree"),
    ("Быстрый", "test-636-large-320-5-2-1-3-4-agree"),
    ("После окончания фразы", "test-636-large-320-5-4-1-1-4-offline")
]


def Check(Folder, Ids, Ref, Speech = Results / "speech-test-320"):
    Predictions = []
    Al = []
    Laal = []
    Three = 0
    First = []
    Before = 0
    for Id, Target in zip(Ids, Ref):
        Record = json.loads((Folder / f"{Id}.json").read_text(encoding = "utf-8"))
        Audio = json.loads((Speech / f"{Id}.json").read_text(encoding = "utf-8"))
        End = Record["length"]
        if End != Audio["length"]:
            raise ValueError(Id)
        Positions = set(Moment for Moment, Text in Audio["trace"])
        Parts = []
        Times = []
        Last = 0
        EarlyWords = 0
        for Moment, Segment in Record["events"]:
            if Moment not in Positions or Moment <= Last or Moment > End:
                raise ValueError(Id)
            Last = Moment
            if Moment < End:
                EarlyWords += len(Segment.split())
            Parts.extend(Tokenizer.encode(Segment))
            Times.extend([Moment] * len(Tokenizer.encode(Segment)))
        Hypothesis = " ".join(Value for Moment, Value in Record["events"])
        if Parts != Tokenizer.encode(Hypothesis):
            raise ValueError("Разная токенизация " + Id)
        Predictions.append(Hypothesis)
        if EarlyWords > 0:
            Before += 1
        if EarlyWords >= 3:
            Three += 1
        if len(Times) == 0:
            Times = [End]
        First.append(Times[0] / Rate)
        Count = min(len(Times), int(np.searchsorted(Times, End)) + 1)
        Delay = np.mean(Times[:Count])
        Distance = (Count - 1) * End / 2
        ReferenceLength = len(Tokenizer.encode(Target))
        Al.append((Delay - Distance / ReferenceLength) / Rate)
        Laal.append((Delay - Distance / max(ReferenceLength, len(Times))) / Rate)
    Scorer = BLEU(tokenize = "13a")
    Quality = Scorer.corpus_score(Predictions, [Ref])
    Summary = json.loads((Folder / "summary.json").read_text(encoding = "utf-8"))
    for Key, Value in [("n", len(Ids)), ("AL", np.mean(Al)), ("LAAL", np.mean(Laal)),
                       ("BLEU", Quality.score), ("early", Before), ("first", np.median(First))]:
        if abs(Summary[Key] - Value) > 0.000001:
            raise ValueError(Key)
    print(Folder.name, str(Scorer.get_signature()), flush = True)
    return [len(Ids), round(Quality.score, 3), round(np.mean(Al), 4), round(np.mean(Laal), 4),
            round(np.median(First), 3), Before, Three]


def Main():
    Ids = Files("test")
    Targets = References("test")
    Reference = [Targets[Id] for Id in Ids]
    Output = [["Режим", "Записей", "BLEU 13a", "AL, с", "LAAL, с", "Медиана до первого текста, с",
               "Текст до конца аудио", "Не менее трёх слов до конца аудио"]]
    with zipfile.ZipFile(Root / "data" / "seamless_streaming.zip") as Archive:
        Table = Archive.read("streaming_metrics/s2tt.csv").decode("utf-8")
    for Item in csv.DictReader(io.StringIO(Table)):
        if Item["src"] == "eng" and Item["tgt"] == "rus" and Item["threshold"] == "0.4":
            Output.append(["Meta SeamlessStreaming (0.4)", len(Ids), Item["bleu13a"],
                           Item["AL"], Item["LAAL"], "", "", ""])
    if len(Output) != 2:
        raise ValueError("Нет однозначного результата для EN → RU")
    for Name, Directory in Models:
        Row = Check(Results / Directory, Ids, Reference)
        Output.append([Name] + Row)
        print(Name, Row, flush = True)
    with (Results / "comparison.csv").open("w", encoding = "utf-8-sig", newline = "") as Out:
        csv.writer(Out).writerows(Output)


if __name__ == "__main__":
    Main()
