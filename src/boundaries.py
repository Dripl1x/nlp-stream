import argparse
import json
import threading

import numpy as np

from commit import Files, Root, Save
from stream import Audio, Rate
from sound import Segments

Results = Root / "results"


class Frames:
    def __init__(self, Wave):
        self.Wave = Wave
        self.Sent = 0

    def __iter__(self):
        while self.Sent < len(self.Wave):
            Piece = self.Wave[self.Sent:self.Sent + 640]
            self.Sent += len(Piece)
            yield Piece


def Ends(Wave, Adaptive):
    Data = Frames(Wave)
    Points = []
    for Piece, Final in Segments(Data, 160, Adaptive):
        if Final:
            Points.append(Data.Sent)
    return Points


def Compare(Points, Ends):
    Seen = set()
    for Time in Ends:
        for Index, Point in enumerate(Points):
            if Point <= Time <= Point + Rate and Index not in Seen:
                Seen.add(Index)
                break
    return [len(Seen), len(Ends) - len(Seen), len(Points) - len(Seen)]


def Evaluate(Split):
    Ids = Files(Split)
    Probe = [Ids[Index * len(Ids) // 12] for Index in range(12)]
    if Split == "dev":
        Ids = Probe + [Id for Id in Ids if Id not in Probe]
    Summary = {}
    Runs = []
    Random = np.random.default_rng(42)
    for First in range(0, len(Ids), 12):
        Group = Ids[First:First + 12]
        Parts = []
        Points = []
        Total = 0
        for Id in Group:
            Meta = Results / f"speech-{Split}-320" / f"{Id}.json"
            Row = json.loads(Meta.read_text(encoding = "utf-8"))
            File = Root / "data" / "fleurs" / Split / f"{Id}.wav"
            Wave = Audio(File, threading.Event())
            Start = Row["start"]
            Part = Wave[Start:Start + Row["length"]]
            Parts.extend([Part, np.zeros(Rate, dtype = np.float32)])
            Total += len(Part)
            Points.append(Total)
            Total += Rate
        Signal = np.concatenate(Parts)
        Noise = Random.normal(0, 0.0002, size = len(Signal)).astype(np.float32)
        Example = {"ids": Group, "ends": Points}
        for Condition, Wave in [("clean", Signal), ("noise", Signal + Noise)]:
            for Mode, Adaptive in [("fixed", False), ("adaptive", True)]:
                Key = f"{Condition}-{Mode}"
                Detected = Ends(Wave, Adaptive)
                Example[Key] = Detected
                Result = Compare(Points, Detected)
                if First == 0:
                    print(Key, Result, flush = True)
                Summary.setdefault(Key, [0, 0, 0])
                for Index, Count in enumerate(Result):
                    Summary[Key][Index] += Count
        Runs.append(Example)
    print(Summary, flush = True)
    Save(Results / f"boundaries-{Split}.json", {"columns": ["correct", "extra", "missed"],
                                               "summary": Summary, "groups": Runs})


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Evaluate(Parser.parse_args().split)
