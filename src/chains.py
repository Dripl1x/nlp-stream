import argparse
import threading
import time

import numpy as np

from cadence import Positions, Signal
from chain_scores import Evaluate, Groups, Name, Scripts, Variants
from corpus import Check, Corpus, Digest, FilesHash, Hash, Read, Results, Save, Traces
from leading import Amount, Replace, SignalFor
from relisten import Positions as Original
from relisten import Transcribe
from replay import Provenance, Reports, Streaming, Translate, Weights
from simul_live import Route, SpeechDetector
from sound import Segments
from stream import Audio, Rate, Speech, torch


def Concatenate(Split, Keys, Pause, Meta):
    Points = []
    Parts = []
    Base = 0
    for Id in Keys:
        Wave = Audio(Signal(Split, Id), threading.Event())
        Start = Meta[Id]["start"]
        End = Start + Meta[Id]["length"]
        if Pause == "native":
            Points.append([Base + Start, Base + End])
            Parts.append(Wave)
            Base += len(Wave)
        else:
            Gap = np.zeros(int(Pause) * 16, dtype = np.float32)
            Parts.extend((Wave[Start:End], Gap))
            Points.append([Base, Base + End - Start])
            Base += End - Start + len(Gap)
    return np.concatenate(Parts), Points


def Slices(X, Modern, Detector, Limits):
    Arrival = 0
    Parts = []
    def Frames():
        nonlocal Arrival
        for I in range(0, len(X), 640):
            Arrival = min(len(X), I + 640)
            yield X[I:Arrival]
    if Modern:
        Source = Route(Frames(), Detector, Limits, False)
    else:
        Source = Segments(Frames(), 160)
    Last = 0
    for Block, Final in Source:
        Parts.append(Block)
        if not Final:
            continue
        Wave = np.concatenate(Parts)
        Start = Arrival - len(Wave)
        if Start < Last or not np.array_equal(X[Start:Arrival], Wave):
            raise ValueError(f"Несовпадение фрагмента {Start}–{Arrival}")
        yield Start, Wave
        Last = Arrival
        Parts = []
    if Parts:
        raise ValueError("Остался незакрытый фрагмент")


def Inspect(Split, Pause, Limit):
    Ids = Groups(Corpus(Split))[:Limit]
    Meta = Traces(Split, [Id for Block in Ids for Id in Block])
    Voice = Read(Results / "context8-choice.json")
    Detector = SpeechDetector()
    for Keys in Ids:
        Wave, Points = Concatenate(Split, Keys, Pause, Meta)
        Old = list(Slices(Wave, False, Detector, Voice["limits"]))
        New = list(Slices(Wave, True, Detector, Voice["limits"]))
        print(Pause, len(Keys), len(Old), len(New), "Длительность", round(len(Wave) / Rate, 2), flush = True)


def Listen(Split, Pause, GroupsOfIds, Folder, Burst, Intro):
    Todo = [(I, Ids) for I, Ids in enumerate(GroupsOfIds) if not (Folder / f"audio-{I:03}.json").exists()]
    if not Todo:
        return
    Voice = Read(Results / "context8-choice.json")
    Detector = SpeechDetector()
    Recognizer = Speech("cuda")
    Recognizer.load().set_language("en")
    Meta = Traces(Split, [Id for I, Ids in Todo for Id in Ids])
    Start = time.monotonic()
    for Done, (Group, Ids) in enumerate(Todo, 1):
        X, Marks = Concatenate(Split, Ids, Pause, Meta)
        Entry = {"ids": Ids, "size": len(X), "marks": Marks}
        Jobs = []
        for Key in ["old", "new"]:
            Entry[Key] = []
            for First, Wave in Slices(X, Key == "new", Detector, Voice["limits"]):
                Size = len(Wave)
                Intervals = Original(Size)
                if Burst and Key == "new":
                    Intervals = Positions(Size)
                Data = torch.from_numpy(Wave)
                Counter = len(Entry[Key])
                for Moment in Intervals:
                    XPart = Data[:Moment]
                    Jobs.append((Moment, Key, Counter, False, XPart))
                    if Key == "new" and Amount(Intro, Moment, Moment == Size):
                        Jobs.append((Moment, Key, Counter, True, SignalFor(XPart, Intro, False)))
                Entry[Key].append({"start": First, "length": Size, "trace": [], "padded": []})
        Jobs.sort(key = lambda X: (len(X[4]), X[0], X[1], X[2]))
        Next = 0
        while Next < len(Jobs):
            Batch = 48
            if Jobs[min(Next + Batch - 1, len(Jobs) - 1)][0] >= 16 * Rate:
                Batch = 16
            Items = Jobs[Next:Next + Batch]
            Sufficient = [Signal for Moment, Key, N, Padded, Signal in Items if Moment >= 512]
            Decoded = []
            if Sufficient:
                Decoded = Transcribe(Recognizer, Sufficient)
            Texts = iter(Decoded)
            for Moment, Key, N, Padded, Signal in Items:
                Text = next(Texts) if Moment >= 512 else ""
                Entry[Key][N]["padded" if Padded else "trace"].append([Moment, Text])
            Next += len(Items)
        Save(Folder / f"audio-{Group:03}.json", Entry)
        Status(Split, Pause, "ASR", Done, len(Todo), Start)


def Status(Split, Pause, Name, Done, Total, Started):
    Elapsed = time.monotonic() - Started
    print(f"{Split} {Pause} {Name}  {Done}/{Total}  {Done / Total:.1%}   {Done / Elapsed:.2f} блок./с   Осталось {Elapsed * (Total - Done) / Done:.0f} c", flush = True)


def ReadGroups(Folder, Config, Index, Variant):
    Source = "old" if Variant == "v5" else "new"
    Rows = {}
    Stop = min(Index + Config["batch"], len(Config["groups"]))
    for N in range(Index, Stop):
        Data = Read(Folder / f"audio-{N:03}.json")
        for Number, Span in enumerate(Data[Source]):
            if Variant == "v6" and Span["padded"]:
                Span = Replace(Span, Config["selected"]["input"], dict(Span["padded"]))
            if Variant == "pause":
                Inputs = dict(Span["trace"])
                Span["trace"] = [[T, Inputs[T]] for T in Original(Span["length"])]
            Rows[f"{N}-{Number}"] = Span
    return Rows


def Caption(Split, Pause, Folder, Choice, Config, Variant):
    Blocks = range(0, len(Config["groups"]), Config["batch"])
    Todo = [(I, Folder / f"{Variant}-{I:03}.json") for I in Blocks]
    Todo = [(I, File) for I, File in Todo if not File.exists()]
    if not Todo:
        return
    Mode = Choice["mode"]
    Translator = Translate(Choice["model"])
    Models = {Mode: Weights(Mode)}
    Start = time.monotonic()
    for Done, (I, File) in enumerate(Todo, 1):
        Rows = ReadGroups(Folder, Config, I, Variant)
        Predictions = Streaming(list(Rows), Rows, Translator, Models)[Mode]
        for Row in Predictions.values():
            Row.pop("steps")
        Save(File, Predictions)
        Status(Split, Pause, Variant, Done, len(Todo), Start)


def Run(Split, Pause, Limit = 0):
    Labels = Corpus(Split)
    Ids = Groups(Labels)
    Folder = Name(Split, Pause)
    Old = {"model": "base", "mode": "legacy"}
    if Limit:
        Choice = {**Old, "input": "pad"}
        Ids = Ids[:Limit]
        Folder = Folder / f"pilot-start-{Limit}"
        Decision = ""
        Burst = True
    else:
        File = Reports / "decision.json"
        Plan = Read(File)
        if [Split, Pause] not in Plan["chains"] or Plan["chains_code"] != FilesHash(Scripts):
            raise ValueError("Не совпадают условия проверки потока")
        Choice = Plan["live"]
        Decision = Digest(File)
        Burst = Choice["mode"].startswith("burst")
        for Key in ["v5", "v6"]:
            Model = Plan["versions"][Split][Key]
            if Provenance(Model["model"], [Model["mode"]]) != Plan["flow_models"][Key]:
                raise ValueError(f"Изменилась модель {Key}")
    Config = {"groups": Ids, "sources": Hash(Labels), "scripts": FilesHash(Scripts), "batch": 4,
              "pause": Pause, "decision": Decision, "burst": Burst, "selected": Choice}
    Check(Folder, Config)
    Listen(Split, Pause, Ids, Folder, Burst, Choice["input"])
    torch.cuda.empty_cache()
    for Variant in Variants:
        Caption(Split, Pause, Folder, Choice if Variant == "v6" else Old, Config, Variant)
    if Limit:
        Evaluate(Split, Pause, Limit)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--inspect", action = "store_true")
    Parser.add_argument("--pilot", action = "store_true")
    Args = Parser.parse_args()
    torch.set_num_threads(1)
    if Args.inspect:
        for Gap in ["native", "400"]:
            Inspect("dev", Gap, 2)
    elif Args.pilot:
        Run("dev", "400", 2)
    else:
        for Part, Gap in Read(Reports / "decision.json")["chains"]:
            Run(Part, Gap)
