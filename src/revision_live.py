import argparse
import json
import statistics
import threading
import time

from stream import Audio, Packets, Rate, Root, Speech, torch
from captions import Format
from commit import Files, Save
from publish import Predictor, ModelWeights, Quick
from relisten import Transcribe
from retranslate import Repeated

Results = Root / "results"


class Subtitles:
    def __init__(self, Beam = 0, Key = "primary"):
        if not torch.cuda.is_available():
            raise RuntimeError("Выберите режим для CPU. Для повторного распознавания нужна CUDA.")
        Folder = Results / "revision-dev-cuda"
        if Beam:
            Folder = Results / f"consensus-dev-{Beam}"
        Options = json.loads((Folder / "choice.json").read_text(encoding = "utf-8"))
        self.Mode = Options[Key]
        self.Speech = Speech("cuda")
        self.Speech.load().set_language("en")
        self.Model = Predictor(ModelWeights("opus"))
        if Beam:
            from consensus import Decoder, Policy
            self.Policy = Policy
            self.Translation = Decoder(Beam)
        else:
            self.Policy = Repeated
            self.Translation = Quick(Device = "cuda", Name = "large")
        self.Translation.Batch([("This is an example.", "")])
        Transcribe(self.Speech, [torch.zeros(Rate)])
        self.Reset()

    def Reset(self):
        self.Parts = []
        self.Size = 0
        self.State = self.Policy(self.Mode, self.Model)

    def Read(self, Packet, Final):
        self.Parts.append(torch.from_numpy(Packet))
        self.Size += len(Packet)
        Text = ""
        if self.Size >= 10400 or Final:
            Wave = torch.cat(self.Parts)
            if len(Wave) >= 512:
                Text = Transcribe(self.Speech, [Wave])[0]
        if self.State.Read(self.Size, Text, Final):
            Pair = (self.State.Source, self.State.Prefix)
            Answer = self.Translation.Batch([Pair], Final)[0]
            self.State.Commit(self.Size, Answer, Final)
        return Text, Format(self.State.Prefix), self.Size / Rate, Final

    def Lines(self, Blocks, Stop):
        self.Reset()
        for Packet, Final in Blocks:
            if Stop.is_set():
                return
            yield self.Read(Packet, Final)
            if Final:
                self.Reset()


def Replay(Id, Session):
    Input = Results / "relisten-dev-cuda" / f"{Id}.json"
    Row = json.loads(Input.read_text(encoding = "utf-8"))
    Samples = Audio(Root / "data" / "fleurs" / "dev" / f"{Id}.wav", threading.Event())
    Start = Row["start"]
    Wave = Samples[Start:Start + Row["length"]]
    Session.Reset()
    Previous = ""
    Arrivals = []
    Elapsed = 0
    End = 0
    Count = 0
    Changes = 0
    Saved = dict(Row["trace"])
    for Block, Final in Packets(Wave, 160):
        Begin = time.perf_counter()
        Text, Current, Time, Last = Session.Read(Block, Final)
        Cost = time.perf_counter() - Begin
        Elapsed += Cost
        End = max(End, Time) + Cost
        if Saved.get(Session.Size, "") != Text:
            Changes += 1
        if not Current.startswith(Previous):
            raise ValueError(f"{Previous} → {Current}")
        if Current != Previous:
            Arrivals.append([Time, End, Current])
        Previous = Current
        Count += 1
    Duration = len(Wave) / Rate
    return {"id": Id, "duration": Duration, "compute": Elapsed, "first": Arrivals[0][1],
            "finish": End - Duration, "packets": Count, "asr_differences": Changes,
            "early": Arrivals[0][1] < Duration, "arrivals": Arrivals}


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--count", type = int, default = 12)
    Parser.add_argument("--beam", type = int, choices = [0, 4, 8], default = 0)
    Parser.add_argument("--mode", choices = ["primary", "fast", "quality", "consensus"], default = "primary")
    Args = Parser.parse_args()
    Session = Subtitles(Args.beam, Args.mode)
    Name = "revision"
    if Args.beam:
        Name = f"consensus-{Args.beam}"
    Folder = Results / f"timing-{Name}-{Session.Mode}-{Args.count}"
    Folder.mkdir(exist_ok = True)
    Ids = Files("dev")
    Rows = []
    Start = time.monotonic()
    for Index in range(Args.count):
        Id = Ids[Index * len(Ids) // Args.count]
        File = Folder / f"{Id}.json"
        if not File.exists():
            Save(File, Replay(Id, Session))
        Rows.append(json.loads(File.read_text(encoding = "utf-8")))
        Done = Index + 1
        Elapsed = time.monotonic() - Start
        Left = Elapsed * (Args.count - Done) / Done
        print(f"{Done}/{Args.count}   {100 * Done / Args.count:.1f}%   {Done / Elapsed:.2f} зап./с   Осталось {Left:.0f} с", flush = True)
    Summary = {}
    for Key in ["first", "finish"]:
        Summary[Key] = statistics.median(Row[Key] for Row in Rows)
    for Key in ["duration", "compute", "packets", "asr_differences", "early"]:
        Summary[Key] = sum(Row[Key] for Row in Rows)
    Summary["RTF"] = Summary["compute"] / Summary["duration"]
    Save(Folder / "summary.json", Summary)
    print(Summary)


if __name__ == "__main__":
    Main()
