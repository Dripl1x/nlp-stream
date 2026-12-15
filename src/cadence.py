import argparse
import threading
import time

from corpus import Check, Corpus, Data, Extra, FilesHash, Hash, Read, Results, Save, Traces
from relisten import Audio, Speech, Transcribe, torch

Half = 2560
Earliest = 7840
Boundary = 41120


def Positions(Length):
    Early = list(range(Earliest, min(Length, Boundary), Half))
    Body = list(range(Boundary, Length, Half * 2))
    return Early + Body + [Length]


def Blocks(Source):
    Position = 0
    for Frame, Final in Source:
        End = Position + len(Frame)
        Cut = 0
        if End > Earliest and Position < Boundary:
            for Point in range(Earliest, min(End, Boundary), Half * 2):
                if Point > Position:
                    YieldTo = Point - Position
                    yield Frame[Cut:YieldTo], False
                    Cut = YieldTo
        yield Frame[Cut:], Final
        Position = End
        if Final:
            Position = 0


def Signal(Split, Id):
    if Split == "tatoeba":
        return Extra / "audio" / f"{Id}.mp3"
    if Split == "audit":
        Split = "train"
    return Data / Split / f"{Id}.wav"


def Extend(Split):
    Ids = list(Corpus(Split))
    Recordings = Traces(Split, Ids)
    Names = ["cadence.py", "relisten.py", "stream.py", "models/speech/v4_rnnt.ckpt"]
    Folder = Results / f"burst-{Split}"
    Config = {"files": FilesHash(Names), "data": Hash(Recordings), "batch": 48, "group": 48,
              "early": Earliest, "boundary": Boundary, "ids": Hash(Ids), "split": Split}
    Check(Folder, Config)
    Total = sum(not (Folder / f"{Id}.json").exists() for Id in Ids)
    if Total == 0:
        return
    Recognizer = Speech("cuda")
    Recognizer.load().set_language("en")
    Started = time.monotonic()
    Done = 0
    for I in range(0, len(Ids), 48):
        Group = Ids[I:I + 48]
        if all((Folder / f"{Id}.json").exists() for Id in Group):
            continue
        Todo = []
        TracesById = {}
        for Id in Group:
            Meta = Recordings[Id]
            X = Audio(Signal(Split, Id), threading.Event())
            Wave = torch.from_numpy(X[Meta["start"]:Meta["start"] + Meta["length"]])
            TracesById[Id] = dict(Meta["trace"])
            for Sample in Positions(len(Wave)):
                if Sample not in TracesById[Id]:
                    Todo.append((Sample, Id, Wave[:Sample]))
        Todo.sort()
        for Start in range(0, len(Todo), 48):
            Batch = Todo[Start:Start + 48]
            Texts = Transcribe(Recognizer, [Wave for Sample, Id, Wave in Batch])
            for (Sample, Id, Wave), Text in zip(Batch, Texts):
                TracesById[Id][Sample] = Text
        for Id in Group:
            Record = Recordings[Id]
            Times = Positions(Record["length"])
            if sorted(TracesById[Id]) != Times:
                raise ValueError("Разные последовательности времени")
            Output = Folder / f"{Id}.json"
            if not Output.exists():
                Record["trace"] = [[T, TracesById[Id][T]] for T in Times]
                Save(Output, Record)
                Done += 1
        Elapsed = time.monotonic() - Started
        print(f"{Split} {Done}/{Total}   {Done / Total:.1%}   {Done / Elapsed:.2f} зап./с   Осталось {Elapsed * (Total - Done) / Done:.0f} c", flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", nargs = "+", choices = ["dev", "test", "audit", "tatoeba"], default = ["dev"])
    Args = Parser.parse_args()
    for Part in Args.split:
        Extend(Part)
