import argparse
import threading
import time
from statistics import median

import numpy as np

from cadence import Positions, Signal
from corpus import Corpus, FilesHash, Read, Results, Save, Traces
from graph_speech import Greedy
from relisten import Transcribe
from stream import Audio, Rate, Speech, torch


def Average(Times):
    return {"n": len(Times), "mean": np.mean(Times).item(), "median": median(Times),
            "p95": np.quantile(Times, 0.95).item(), "total": sum(Times)}


def Measure(Fn, Times):
    torch.cuda.synchronize()
    Start = time.perf_counter()
    Output = Fn()
    torch.cuda.synchronize()
    Times.append(time.perf_counter() - Start)
    return Output


@torch.inference_mode()
def Check(Count, Partials, Bundle):
    Recognizer = Speech("cuda")
    Recognizer.load().set_language("en")
    Graph = Greedy(Recognizer, Bundle = Bundle)
    Blank = torch.zeros(Rate)
    Transcribe(Recognizer, [Blank])
    Started = time.perf_counter()
    Graph.Speech(Blank)
    Startup = time.perf_counter() - Started
    Ids = list(Corpus("dev"))[:Count]
    Meta = Traces("dev", Ids)
    Picked = {Ids[I * len(Ids) // Partials] for I in range(Partials)}
    Encoder = []
    Usual = []
    Fast = []
    Different = []
    Full = 0
    Total = 0
    Samples = []
    for Id in Ids:
        Length = Meta[Id]["length"]
        Sequence = [Length]
        if Id in Picked:
            Sequence = Positions(Length)
        Samples.append((Id, Sequence))
    Total = sum(len(Cuts) for Id, Cuts in Samples)
    Start = time.monotonic()
    N = 0
    for Index, (Id, Cuts) in enumerate(Samples, 1):
        Offset = Meta[Id]["start"]
        X = torch.from_numpy(Audio(Signal("dev", Id), threading.Event()))
        for Length in Cuts:
            N += 1
            Wave = X[Offset:Offset + Length]
            Encoded, CountFrames = Measure(lambda: Graph.Encode(Wave), Encoder)
            def Regular():
                return Graph.Decode.decode(Graph.Head, Encoded, CountFrames)[0][1]
            def Captured():
                return Graph.Tokens(Encoded, CountFrames)
            if N % 2:
                A = Measure(Regular, Usual)
                B = Measure(Captured, Fast)
            else:
                B = Measure(Captured, Fast)
                A = Measure(Regular, Usual)
            if A != B:
                Different.append([Id, Length, A, B])
                if len(Different) < 3:
                    print("Расхождение", Id, Length, A, B, flush = True)
            if Length == Meta[Id]["length"]:
                Full += 1
        if Index % 20 == 0 or Index == len(Ids):
            Cost = time.monotonic() - Start
            print(f"{N}/{Total}   {N / Total:.1%}   {N / Cost:.2f} выз./с   Осталось {Cost * (Total - N) / N:.0f} c   Отличий {len(Different)}", flush = True)
    Report = {"encoder": Average(Encoder), "usual": Average(Usual), "graph": Average(Fast),
              "mismatches": len(Different), "examples": Different[:5], "bundle": Bundle, "full": Full,
              "total": N, "startup": Startup, "speedup_decoder": sum(Usual) / sum(Fast),
              "speedup_asr": (sum(Encoder) + sum(Usual)) / (sum(Encoder) + sum(Fast)),
              "sources": FilesHash(["graph_speech.py", "check_graph.py", "relisten.py", "stream.py"])}
    print("Токены", N, len(Different), flush = True)
    print("Ускорение декодера", Report["speedup_decoder"], "распознавания", Report["speedup_asr"], flush = True)
    print("Среднее время", Report["encoder"]["mean"], Report["usual"]["mean"], Report["graph"]["mean"])
    if len(Ids) == len(Corpus("dev")):
        Save(Results / f"graph-{Bundle}-{Partials}.json", Report)
    return Report


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--count", type = int, default = 394)
    Parser.add_argument("--part", type = int, default = 24)
    Parser.add_argument("--bundle", type = int, default = 8)
    Args = Parser.parse_args()
    Check(Args.count, Args.part, Args.bundle)
