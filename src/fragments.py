import argparse
import time
from statistics import mean

from corpus import Check, FilesHash, Hash, Read, Results, Save
from instant import Words
from preview import Common
from publish import Prepare
from replay import Inputs, Offline, Provenance, Translate, WriteTable
from rerank_speech import Choose

Models = ["base", "full100", "mixed100", "quarter100", "even100", "quarter125"]
Times = [18080, 28320, 38560]
Folder = Results / "fragments-dev"


def Truncated(Audio, Time):
    Part = {}
    for Id, Record in Audio.items():
        if Time >= Record["length"]:
            continue
        Current = dict(Record["trace"])[Time].rstrip(".!?… ")
        Part[Id] = Prepare(Current, False, "vote") if Current else ""
    return Part


def Full(Model, Labels):
    Original = Results / "rerank-dev" / "cpu" / Model
    Rows = {}
    for File in sorted(Original.glob("part-*.json")):
        Rows.update(Read(File))
    if set(Rows) != set(Labels):
        raise ValueError(Model)
    return {Id: Choose(Rows[Id], 0.02, 0.60) for Id in Labels}


def Groups(Parts, Path):
    for Sample in Times:
        Keys = sorted(Parts[Sample], key = lambda Id: len(Parts[Sample][Id]))
        for Start in range(0, len(Keys), 16):
            yield Sample, Keys[Start:Start + 16], Path / f"part-{Sample}-{Start:04}.json"


def Generate(Parts, Name):
    Path = Folder / Name
    Config = {"files": Provenance(Name, ["offline"]), "script": FilesHash(["fragments.py"]),
              "times": Times, "batch": 16, "device": "cpu", "inputs": Hash(Parts)}
    Check(Path, Config)
    Todo = [(T, Keys, F) for T, Keys, F in Groups(Parts, Path) if not F.exists()]
    if not Todo:
        return
    Decoder = Translate(Name, Device = "cpu")
    Total = sum(len(Keys) for T, Keys, F in Todo)
    Begin = time.monotonic()
    N = 0
    for I, (T, Keys, File) in enumerate(Todo, 1):
        Predictions = Offline(Keys, Parts[T], Decoder)
        Save(File, Predictions)
        N += len(Keys)
        if I % 4 == 0 or N == Total:
            Passed = time.monotonic() - Begin
            print(f"{Name}   {N}/{Total}   {N / Total:.1%}   {N / Passed:.2f} зап./с   Осталось {Passed * (Total - N) / N:.0f} c", flush = True)


def Compare(Parts, Name, Labels):
    Path = Folder / Name
    Config = Read(Path / "settings.json")
    if Config["inputs"] != Hash(Parts) or Config["script"] != FilesHash(["fragments.py"]):
        raise ValueError("Другие данные опыта с отрывками")
    Reference = Full(Name, Labels)
    Early = {T: {} for T in Times}
    for T, Keys, File in Groups(Parts, Path):
        Values = Read(File)
        if list(Values) != Keys:
            raise ValueError(File.name)
        Early[T].update(Values)
    Table = []
    for T in Times:
        Fixed = []
        Human = []
        Size = []
        for Id, Prediction in Early[T].items():
            Current = Words(Prediction)
            Fixed.append(Common(Current, Words(Reference[Id])))
            Human.append(Common(Current, Words(Labels[Id]["target"])))
            Size.append(len(Current))
        Row = {"model": Name, "seconds": T / 16000, "n": len(Size), "empty": Size.count(0),
               "prefix": mean(Fixed), "human": mean(Human), "length": mean(Size)}
        for N in (1, 3, 5):
            Row[f"show{N}"] = sum(X >= N for X in Size)
            Row[f"fixed{N}"] = sum(X >= N for X in Fixed)
            Row[f"human{N}"] = sum(X >= N for X in Human)
        Table.append(Row)
        print(Name, Row["seconds"], Row["n"], Row["show3"], Row["fixed3"], Row["human3"], flush = True)
    return Table


def Report(Calculate = False):
    Labels, Audio, English = Inputs("dev", "burst")
    Parts = {Time: Truncated(Audio, Time) for Time in Times}
    Table = []
    for Name in Models:
        if Calculate:
            Generate(Parts, Name)
        Table.extend(Compare(Parts, Name, Labels))
    return Table


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--scores", action = "store_true")
    Args = Parser.parse_args()
    Rows = Report(not Args.scores)
    Save(Folder / "comparison.json", Rows)
    WriteTable(Folder / "comparison.csv", Rows)
