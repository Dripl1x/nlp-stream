import argparse
import gc
import time

import numpy as np

from continuous import Recording
from corpus import Check, FilesHash, Read, Results, Save
from replay import Provenance, WriteTable
from simul_live import LiveConfig, Simultaneous
from timing_scores import Average, Review
from sound import Segments
from steady_live import SteadyLive
from stream import Rate, torch


class Clock:
    def __init__(self, Wave):
        self.Wave = Wave
        self.Ready = 0
        self.Cost = 0
        self.Start = None
        self.Queue = []
        self.Arrival = 0

    def Tick(self):
        Now = time.perf_counter()
        if self.Start != None:
            Elapsed = Now - self.Start
            self.Ready += Elapsed
            self.Cost += Elapsed
        self.Start = Now
        return self.Ready

    def Frames(self):
        for Frame in self.Wave.Frames():
            self.Tick()
            self.Arrival = self.Wave.Arrived / Rate
            self.Queue.append(max(0, self.Ready - self.Arrival))
            self.Ready = max(self.Ready, self.Arrival)
            yield Frame


def Simulation(Source, Session, Modern):
    Timer = Clock(Source)
    Session.Reset()
    if Modern:
        Batches = Session.Stream(Timer.Frames())
    else:
        Batches = Segments(Timer.Frames(), 160)
    Fixed = ""
    Last = ""
    History = []
    Locked = []
    Events = []
    Packets = 0
    Costs = []
    T0 = time.monotonic()
    for Frame, Final in Batches:
        Packets += 1
        Before = Timer.Tick()
        English, Text, Size, End = Session.Read(Frame, Final)
        Done = Timer.Tick()
        Costs.append(Done - Before)
        if not Session.Confirmed.startswith(Fixed) or not Text.startswith(Session.Confirmed):
            raise ValueError("Изменилось зафиксированное начало")
        Draft = Text[len(Session.Confirmed):]
        if len(Draft.split()) > 3 or any(C.isdigit() for C in Draft):
            raise ValueError("Слишком длинная подсказка или неподтверждённое число")
        if Session.Confirmed != Fixed:
            Fixed = Session.Confirmed
            Locked.append([Done, Fixed])
        if Text != Last:
            Last = Text
            Events.append([Done, Text])
        if End:
            if Draft:
                raise ValueError("Осталась предварительная часть")
            History.append({"detected": Timer.Arrival, "available": Done, "english": English,
                            "final": Text, "events": Events, "fixed": Locked})
            Session.Reset()
            Fixed = ""
            Last = ""
            Events = []
            Locked = []
            Elapsed = time.monotonic() - T0
            Count = len(History)
            Total = len(Source.Sentences)
            print(f"{Count}/{Total}   {Count / Total:.1%}   {Count / Elapsed:.2f} зап./с   Осталось {Elapsed * max(0, Total - Count) / Count:.0f} c", flush = True)
    Timer.Tick()
    Duration = len(Source.Wave) / Rate
    Data = {"duration": Duration, "compute": Timer.Cost, "rtf": Timer.Cost / Duration,
            "queue_max": max(Timer.Queue), "queue_p95": float(np.quantile(Timer.Queue, 0.95)),
            "blocks": Packets, "block_p95": float(np.quantile(Costs, 0.95)), "utterances": len(History)}
    return {"runtime": Data, "rows": History, "sentences": Source.Sentences}


def Compare(Settings, Count, Label):
    Folder = Results / "latency" / Label
    Scripts = ["realtime_eval.py", "timing_scores.py", "simul_live.py", "graph_speech.py", "acoustic_graph.py",
               "levels.py", "prebuffer.py", "results/start-choice.json", "ending.py", "results/end-choice.json", "leading.py", "context_turn.py", "gain.py", "draft.py", "continuous.py",
               "sound.py", "instant_live.py", "steady_live.py", "fluent.py", "preview.py", "speech_turns.py",
               "results/context8-choice.json", "models/speech/v4_rnnt.ckpt"]
    Inputs = {"code": FilesHash(Scripts), "new": Provenance(Settings["model"], [Settings["mode"]]),
              "old": Provenance("base", ["legacy"]), "settings": Settings}
    Check(Folder, Inputs)
    Table = []
    for I in range(Count):
        Names = ["v5", "v6"]
        if I % 2:
            Names.reverse()
        for Name in Names:
            Path = Folder / f"{Name}-{I + 1}.json"
            if Path.is_file():
                Trial = Read(Path)
            else:
                print(Name, I + 1, flush = True)
                Raw = Recording()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                Free = torch.cuda.mem_get_info()[0]
                Begin = time.perf_counter()
                if Name == "v5":
                    Session = SteadyLive()
                else:
                    Session = Simultaneous(Settings)
                torch.cuda.synchronize()
                Startup = time.perf_counter() - Begin
                Processor = time.process_time()
                Trial = Simulation(Raw, Session, Name == "v6")
                torch.cuda.synchronize()
                Runtime = Trial["runtime"]
                Runtime["cpu_seconds"] = time.process_time() - Processor
                Runtime["cpu_per_second"] = Runtime["cpu_seconds"] / Runtime["duration"]
                Runtime["torch_peak_mib"] = torch.cuda.max_memory_allocated() / (2 ** 20)
                Runtime["torch_reserved_mib"] = torch.cuda.max_memory_reserved() / (2 ** 20)
                Runtime["gpu_change_mib"] = (Free - torch.cuda.mem_get_info()[0]) / (2 ** 20)
                Trial["runtime"]["startup"] = Startup
                Trial["runtime"]["captured"] = 0
                Trial["runtime"]["shapes"] = 0
                if Name == "v6" and Session.Fast != None:
                    Trial["runtime"]["captured"] = 1
                    Trial["runtime"]["shapes"] = len(Session.Fast.Audio)
                Session = None
                gc.collect()
                torch.cuda.empty_cache()
            Metrics = Review(Trial)
            if "summary" not in Trial:
                Trial["summary"] = Metrics
                Save(Path, Trial)
            Table.append({"name": Name, "run": I + 1, **Metrics})
            print(" ".join(f"{K} {V:.4f}" for K, V in Metrics.items() if K in ("show1", "show3", "stable3", "finish", "queue_max", "edits", "rtf")), flush = True)
    WriteTable(Folder / "detail.csv", Table)
    ResultsTable = Average(Table)
    Save(Folder / "summary.json", ResultsTable)
    WriteTable(Folder / "comparison.csv", ResultsTable)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--count", type = int, default = 3)
    Parser.add_argument("--candidate")
    Args = Parser.parse_args()
    if Args.candidate:
        Settings = Read(Results / "replay" / f"{Args.candidate}.json")
        Compare(Settings, Args.count, Args.candidate)
    else:
        Compare(LiveConfig(), Args.count, "selected")
