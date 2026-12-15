import argparse
import json
import statistics
import threading
import time

import numpy as np

from commit import Files, Root, Save
from revision_live import Subtitles
from sound import Segments
from stream import Audio, Rate

Results = Root / "results"


class Recording:
    def __init__(self):
        Ids = Files("dev")
        self.Arrived = 0
        self.Sentences = []
        Parts = []
        Pause = np.zeros(Rate, dtype = np.float32)
        Size = 0
        for Index in range(12):
            Id = Ids[Index * len(Ids) // 12]
            Meta = Results / "speech-dev-320" / f"{Id}.json"
            Row = json.loads(Meta.read_text(encoding = "utf-8"))
            File = Root / "data" / "fleurs" / "dev" / f"{Id}.wav"
            Wave = Audio(File, threading.Event())
            Start = Row["start"]
            Part = Wave[Start:Start + Row["length"]]
            self.Sentences.append((Id, Size / Rate, (Size + len(Part)) / Rate))
            Parts.extend([Part, Pause])
            Size += len(Part) + len(Pause)
        self.Wave = np.concatenate(Parts)

    def Frames(self):
        for Start in range(0, len(self.Wave), 640):
            Frame = self.Wave[Start:Start + 640]
            self.Arrived += len(Frame)
            yield Frame


def Run(Session):
    Input = Recording()
    Last = ""
    Ready = 0
    Cost = 0
    Count = 0
    Early = 0
    Rows = []
    Events = []
    Queue = []
    Started = time.monotonic()
    Session.Reset()
    for Frame, Final in Segments(Input.Frames(), 160):
        Arrival = Input.Arrived / Rate
        Queue.append(max(0, Ready - Arrival))
        Begin = time.perf_counter()
        Text, Line, Size, LastBlock = Session.Read(Frame, Final)
        Elapsed = time.perf_counter() - Begin
        Cost += Elapsed
        Ready = max(Arrival, Ready) + Elapsed
        if not Line.startswith(Last):
            raise ValueError("Изменение выданного текста")
        if Last != Line:
            Events.append([Ready, Line])
        Last = Line
        if Final:
            if Count == len(Input.Sentences) or not Events:
                raise ValueError("Лишняя или пустая реплика")
            Id, Start, End = Input.Sentences[Count]
            if Arrival < End or Arrival > End + 1:
                raise ValueError(f"Граница не совпала для {Id}")
            Early += int(Events[0][0] < End)
            Rows.append({"id": Id, "start": Start, "end": End, "detected": Arrival,
                         "first": Events[0][0] - Start, "finish": Ready - End, "events": Events})
            Count += 1
            Last = ""
            Events = []
            Session.Reset()
            Runtime = time.monotonic() - Started
            print(f"{Count}/12   {100 * Count / 12:.1f}%   {Count / Runtime:.2f} зап./с   Осталось {Runtime * (12 - Count) / Count:.0f} с", flush = True)
    if Count != len(Input.Sentences):
        raise ValueError(f"Выделено фраз {Count} из {len(Input.Sentences)}")
    Summary = {"duration": len(Input.Wave) / Rate, "count": Count, "early": Early, "compute": Cost,
               "first": statistics.median(Row["first"] for Row in Rows),
               "finish": statistics.median(Row["finish"] for Row in Rows),
               "max_queue": max(Queue), "blocks": len(Queue)}
    print(Summary, flush = True)
    return {"summary": Summary, "rows": Rows}


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--beam", type = int, choices = [0, 4, 8], default = 4)
    Parser.add_argument("--mode", choices = ["primary", "fast", "quality", "consensus"], default = "primary")
    Args = Parser.parse_args()
    Session = Subtitles(Args.beam, Args.mode)
    File = Results / f"continuous-{Args.beam}-{Session.Mode}.json"
    if File.exists():
        print(json.loads(File.read_text(encoding = "utf-8"))["summary"])
    else:
        Save(File, Run(Session))
