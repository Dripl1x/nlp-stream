import argparse
import threading
import time

import numpy as np

from corpus import Check, Corpus, Data, Digest, FilesHash, Hash, Input, Read, Results, Save
from stream import Audio
from turns import Rate


def Signals(Split, Ids):
    Parts = []
    Raw = []
    Native = []
    Total = 0
    for Id in Ids:
        File = Data / Split / f"{Id}.wav"
        Row = Read(Input(Split) / f"{Id}.json")
        X = Audio(File, threading.Event())
        Start = Row["start"]
        End = Start + Row["length"]
        Parts.append(X[Start:End])
        Raw.append(X)
        Native.append([Total + Start, Total + End])
        Total += len(X)
    yield "native", np.concatenate(Raw), Native
    for Ms in [1000, 560, 400]:
        Silence = np.zeros(16 * Ms, dtype = np.float32)
        Signal = []
        Points = []
        Size = 0
        for Part in Parts:
            Signal.extend([Part, Silence])
            Points.append([Size, Size + len(Part)])
            Size += len(Part) + len(Silence)
        yield str(Ms), np.concatenate(Signal), Points


def Energy(X):
    End = len(X) // 640 * 640
    Data = X[:End].reshape(-1, 640)
    Trace = np.sqrt(np.mean(Data * Data, axis = 1))
    if End < len(X):
        Trace = np.append(Trace, np.sqrt(np.mean(X[End:] ** 2)))
    return Trace.tolist()


def Collect(Split):
    Ids = list(Corpus(Split))
    if Split == "dev":
        Probe = [Ids[I * len(Ids) // 12] for I in range(12)]
        Ids = Probe + [Id for Id in Ids if Id not in Probe]
    Config = {"files": FilesHash(["turn_data.py", "stream.py"]), "rate": Rate, "ids": Hash(Ids),
              "split": Split, "recordings": Digest(Data / f"en_us_{Split}.tar.gz")}
    Target = Results / f"energy-{Split}"
    Check(Target, Config)
    Random = np.random.default_rng(42)
    Start = time.monotonic()
    for I in range(0, len(Ids), 12):
        Group = Ids[I:I + 12]
        Output = Target / f"group-{I:04}.json"
        if Output.exists():
            Random.bit_generator.state = Read(Output)["random"]
            continue
        Rows = {}
        for Name, Wave, Points in Signals(Split, Group):
            Rows[Name] = {"marks": Points, "size": len(Wave), "values": Energy(Wave)}
            if Name != "native":
                Generator = Random
                if Name != "1000":
                    Generator = np.random.default_rng(42 + I * 10000 + int(Name))
                Noise = Generator.normal(0, 0.0002, size = len(Wave)).astype(np.float32)
                Rows[Name + "-noise"] = {"marks": Points, "size": len(Wave), "values": Energy(Wave + Noise)}
        State = Random.bit_generator.state
        Save(Output, {"ids": Group, "rows": Rows, "random": State})
        Done = I + len(Group)
        Elapsed = time.monotonic() - Start
        print(f"{Done}/{len(Ids)}   {Done / len(Ids):.1%}   {Done / Elapsed:.1f} зап./с   Осталось {Elapsed * (len(Ids) - Done) / Done:.0f} c", flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Collect(Parser.parse_args().split)
