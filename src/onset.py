import argparse
import threading
import time
from statistics import mean

from audit_speech import AsrWords
from cadence import Signal
from corpus import Check, Corpus, FilesHash, Hash, Read, Results, Save, Traces
from preview import Common
from relisten import Transcribe
from replay import WriteTable
from stream import Audio, Speech, torch


def Conditions():
    for Ms in [330, 410, 490, 570, 610, 630, 640, 650, 660, 670, 690, 730, 810, 970]:
        yield Ms, 0
    for Ms in [330, 490, 650, 810, 970]:
        for Padding in [20, 80, 160, 320]:
            yield Ms, Padding


def Samples(Wave, Ms, Padding):
    Prefix = Wave[:Ms * 16]
    if len(Prefix) < Ms * 16:
        raise ValueError("Короткая запись")
    if Padding > 0:
        Prefix = torch.nn.functional.pad(Prefix, (0, Padding * 16))
    return Prefix


def Score(Ms, Padding, Ids, Hypotheses, Labels, Original):
    Words = [AsrWords(Hypotheses[Id]) for Id in Ids]
    Match = [Common(AsrWords(Labels[Id]["source"]), X) for Id, X in zip(Ids, Words)]
    Same = [Common(AsrWords(Original[Id]["trace"][-1][1]), X) for Id, X in zip(Ids, Words)]
    Sizes = [len(X) for X in Words]
    Row = {"ms": Ms, "padding": Padding, "n": len(Ids), "words": sum(Sizes),
           "empty": Sizes.count(0), "matched": sum(Match), "stable": sum(Same),
           "exact": sum(A == B and A > 0 for A, B in zip(Sizes, Match))}
    for K in (1, 2, 3):
        Row[f"show{K}"] = sum(N >= K for N in Sizes)
        Row[f"right{K}"] = sum(N >= K for N in Match)
        Row[f"stable{K}"] = sum(N >= K for N in Same)
    Row["net"] = mean(min(3, Right) * 2 - min(3, N) for Right, N in zip(Match, Sizes))
    return Row


def Run(Limit):
    Folder = Results / "onset"
    Labels = Corpus("dev")
    Original = Traces("dev", Labels)
    Ids = [Id for Id, Entry in Original.items() if Entry["length"] >= 15520]
    if Limit:
        Folder = Folder / f"part-{Limit}"
        Ids = Ids[:Limit]
    Check(Folder, {"files": FilesHash(["onset.py", "relisten.py", "stream.py", "models/speech/v4_rnnt.ckpt"]),
                   "conditions": list(map(list, Conditions())), "data": Hash(Original), "ids": Ids, "batch": 48})
    Groups = [(Folder / f"part-{I:04}.json", Ids[I:I + 48]) for I in range(0, len(Ids), 48)]
    Todo = [(Path, Keys) for Path, Keys in Groups if not Path.is_file()]
    if Todo:
        Listener = Speech("cuda")
        Listener.load().set_language("en")
        Start = time.monotonic()
        for I, (Path, Keys) in enumerate(Todo, 1):
            Waves = []
            Content = {}
            for Id in Keys:
                Wave = Audio(Signal("dev", Id), threading.Event())
                Left = Original[Id]["start"]
                Waves.append(torch.from_numpy(Wave[Left:Left + 15520]))
            for Ms, Padding in Conditions():
                Texts = Transcribe(Listener, [Samples(Wave, Ms, Padding) for Wave in Waves])
                Content[f"{Ms}-{Padding}"] = dict(zip(Keys, Texts))
            Save(Path, Content)
            Done = time.monotonic() - Start
            print(f"{I}/{len(Todo)}   {I / len(Todo):.1%}   {I / Done:.2f} блок./с   Осталось {Done * (len(Todo) - I) / I:.0f} c", flush = True)
    Raw = [Read(Path) for Path, Keys in Groups]
    Table = []
    for Ms, Padding in Conditions():
        Hypotheses = {Id: Text for Part in Raw for Id, Text in Part[f"{Ms}-{Padding}"].items()}
        Row = Score(Ms, Padding, Ids, Hypotheses, Labels, Original)
        Table.append(Row)
        print(Ms, Padding, Row["empty"], Row["show1"], Row["right1"], Row["right2"], Row["right3"], round(Row["net"], 4))
    WriteTable(Folder / "scores.csv", Table)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--limit", type = int, default = 0)
    Run(Parser.parse_args().limit)
