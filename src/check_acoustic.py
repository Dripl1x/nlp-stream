import argparse
import threading
import time

from acoustic_graph import Captured
from cadence import Positions, Signal
from check_graph import Average, Measure
from corpus import Corpus, FilesHash, Results, Save, Traces
from graph_speech import Greedy
from relisten import Transcribe
from stream import Audio, Rate, Speech, torch


@torch.inference_mode()
def Check(Count, Shapes):
    Recognizer = Speech("cuda")
    Recognizer.load().set_language("en")
    Transcribe(Recognizer, [torch.zeros(Rate)])
    Fast = Captured(Recognizer)
    Started = time.perf_counter()
    Free = torch.cuda.mem_get_info()[0]
    Allocated = torch.cuda.memory_allocated()
    Fast.Warm(True, Shapes)
    Cost = time.perf_counter() - Started
    Extra = torch.cuda.memory_allocated() - Allocated
    Used = Free - torch.cuda.mem_get_info()[0]
    print("Размеров", len(Fast.Audio), "Прогрев, с", round(Cost, 3), "Память, МБ", round(Extra / 1e6), round(Used / 1e6), flush = True)
    Ids = list(Corpus("dev"))
    Chosen = [Ids[I * len(Ids) // Count] for I in range(Count)]
    Inputs = Traces("dev", Chosen)
    Mode = []
    Errors = []
    Unusual = []
    Regular = []
    Graph = []
    Calls = 0
    Start = time.monotonic()
    for Index, Id in enumerate(Chosen, 1):
        Cut = Inputs[Id]["start"]
        Size = Inputs[Id]["length"]
        SignalData = torch.from_numpy(Audio(Signal("dev", Id), threading.Event()))
        for T in Positions(Size):
            if T not in Fast.Audio:
                continue
            Wave = SignalData[Cut:Cut + T]
            Calls += 1
            if Calls % 2:
                A, N = Measure(lambda: Greedy.Encode(Fast, Wave), Regular)
                B, M = Measure(lambda: Fast.Encode(Wave), Graph)
            else:
                B, M = Measure(lambda: Fast.Encode(Wave), Graph)
                A, N = Measure(lambda: Greedy.Encode(Fast, Wave), Regular)
            if not torch.equal(N, M) or A.shape != B.shape:
                raise ValueError(f"Другая длина {Id} {T}")
            if not torch.equal(A, B):
                Error = (A - B).abs().max().item()
                Errors.append(Error)
                if Fast.Tokens(A, N) != Fast.Tokens(B, M):
                    Unusual.append([Id, T, Error])
            Mode.append(T)
        if Index % 4 == 0 or Index == Count:
            Past = time.monotonic() - Start
            print(f"{Index}/{Count}   {Index / Count:.1%}   {Calls / Past:.2f} выз./с   Осталось {Past * (Count - Index) / Index:.0f} c   Отличий {len(Errors)}   Текст {len(Unusual)}", flush = True)
    Record = {"count": Count, "calls": Calls, "samples": sorted(set(Mode)), "warm": Cost,
              "bytes": Extra, "device": Used, "unequal": len(Errors), "token_changes": len(Unusual),
              "examples": Unusual[:5], "max_error": max(Errors, default = 0), "eager": Average(Regular),
              "graph": Average(Graph), "speedup": sum(Regular) / sum(Graph),
              "files": FilesHash(["acoustic_graph.py", "graph_speech.py", "check_acoustic.py", "check_graph.py", "stream.py"])}
    print("Ускорение энкодера", Record["speedup"], "Среднее время", Record["eager"]["mean"], Record["graph"]["mean"])
    if Count >= 24 and len(Record["samples"]) == Shapes:
        Save(Results / f"acoustic-{Shapes}-{Count}.json", Record)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--count", type = int, default = 32)
    Parser.add_argument("--shapes", type = int, default = 33)
    Args = Parser.parse_args()
    Check(Args.count, Args.shapes)
