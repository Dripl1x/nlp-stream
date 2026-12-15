import time

import numpy as np

from cadence import Boundary, Earliest, Half
from captions import Format
from corpus import Read, Results
from draft import Draft
from fluent import Fluent
from prebuffer import History
from leading import SignalFor
from relisten import Transcribe
from speech_policy import State, Translate, Weights
from stream import Packet, Rate, Speech, torch
from ending import Ending


class Buffer:
    def __init__(self, Burst):
        self.Burst = Burst
        self.Reset()

    def Reset(self):
        self.Wave = np.empty(0, dtype = np.float32)
        self.Sent = 0
        self.Next = 2 * Packet + 160
        if self.Burst:
            self.Next = Earliest

    def Add(self, Frame, Final):
        self.Wave = np.concatenate((self.Wave, Frame))
        while self.Sent + len(self.Wave) > self.Next:
            Size = self.Next - self.Sent
            Part = self.Wave[:Size]
            self.Wave = self.Wave[Size:]
            self.Sent = self.Next
            if self.Burst and self.Sent < Boundary:
                self.Next += Half
            else:
                self.Next += Packet
            yield Part, False
        if Final and len(self.Wave):
            Last = self.Wave
            self.Reset()
            yield Last, True


def SpeechDetector():
    from levels import Detector
    Opening = Read(Results / "start-choice.json")
    Model = Detector(Opening["level"])
    Model.HistoryFrames = Opening["frames"]
    Model.EndSettings = Read(Results / "end-choice.json")["parameters"]
    return Model


def Route(Frames, Detector, Limits, Burst):
    Detector.Reset()
    Decide = Ending(Limits, *Detector.EndSettings)
    Pack = Buffer(Burst)
    Before = History(Detector.HistoryFrames)
    for Frame in Frames:
        Level = float(np.sqrt(np.mean(Frame * Frame)))
        Action = Decide.Tick(Detector.Read(Frame), Level, len(Frame))
        if Action == "wait":
            Before.Wait(Level, Frame)
            continue
        yield from Pack.Add(Before.Begin(Frame), Action == "end")
    yield from Pack.Add(np.empty(0, dtype = np.float32), True)


def FileStream(Samples, Stop, Burst):
    Start = time.perf_counter()
    Count = 0
    for Frame, Final in Buffer(Burst).Add(Samples, True):
        Count += len(Frame)
        if Stop.wait(max(0, Start + Count / Rate - time.perf_counter())):
            return
        yield Frame, Final


def LiveConfig():
    return Read(Results / "replay" / "decision.json")["live"]


def View(Settings):
    if Settings["draft"] == "fluent":
        return Fluent()
    return Draft(*Settings["draft"])


class Simultaneous:
    def __init__(self, Settings = None):
        if not torch.cuda.is_available():
            raise RuntimeError("Выберите режим перевода на CPU")
        if Settings == None:
            Settings = LiveConfig()
        self.Settings = Settings
        self.Burst = Settings["mode"].startswith("burst")
        self.Boundaries = Read(Results / "context8-choice.json")
        self.Detector = SpeechDetector()
        self.Model = Weights(Settings["mode"])
        self.Translator = Translate(Settings["model"])
        self.Recognizer = Speech("cuda")
        self.Recognizer.load().set_language("en")
        self.Warm()
        self.Reset()

    def Warm(self):
        Silence = torch.zeros(Rate)
        Expected = Transcribe(self.Recognizer, [Silence])[0]
        self.Fast = None
        try:
            from acoustic_graph import Captured
            Fast = Captured(self.Recognizer)
            Fast.Warm(self.Burst, 33)
            if Fast.Speech(Silence) == Expected:
                self.Fast = Fast
        except (RuntimeError, ValueError, AttributeError):
            self.Fast = None
        self.Translator.Batch([("This is an example.", "")])
        if self.Translator.Rule:
            self.Translator.Batch([("This is an example.", "")], True)
        for I in range(8):
            self.Detector.Read(np.zeros(640, dtype = np.float32))
        self.Detector.Reset()

    def Stream(self, Frames):
        return Route(Frames, self.Detector, self.Boundaries["limits"], self.Burst)

    def Reset(self):
        self.Parts = []
        self.Size = 0
        self.State = State(self.Settings["mode"], self.Model)
        self.View = View(self.Settings)
        self.Confirmed = ""
        self.Latest = ""

    def Read(self, Packet, Final):
        self.Parts.append(torch.from_numpy(Packet))
        self.Size += len(Packet)
        Text = ""
        if self.Size >= 512:
            Wave = SignalFor(torch.cat(self.Parts), self.Settings.get("input", ""), Final)
            if self.Fast == None:
                Text = Transcribe(self.Recognizer, [Wave])[0]
            else:
                Text = self.Fast.Speech(Wave)
        if self.State.Read(self.Size, Text, Final):
            Pair = self.State.Source, self.State.Prefix
            Answer = self.Translator.Batch([Pair], Final)[0]
            self.State.Commit(self.Size, Answer, Final)
            self.Confirmed = Format(self.State.Prefix)
            self.Latest = self.View.Show(self.State.Steps[-1], Final)
        if Final:
            self.Latest = self.Confirmed
        return Text, self.Latest, self.Size / Rate, Final

    def Lines(self, Blocks, Stop):
        for Packet, Final in Blocks:
            if Stop.is_set():
                return
            yield self.Read(Packet, Final)
            if Final:
                self.Reset()
