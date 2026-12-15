import numpy as np

from stream import torch, Rate
from silero_vad import load_silero_vad

Step = 512
Packet = 5120


def Scale(X, Peak):
    Energy = np.sqrt(np.mean(X * X, axis = 1))
    Peak = np.maximum(0.985 * Peak, Energy)
    Gain = np.minimum(50.0, 0.075 / np.maximum(0.0005, Peak))
    return X * Gain[:, None], Peak


class Voice:
    def __init__(self):
        self.Model = load_silero_vad()
        self.Reset()

    def Reset(self):
        self.Model.reset_states()
        self.Tail = np.empty(0, dtype = np.float32)
        self.Peak = np.zeros(1, dtype = np.float32)
        self.Score = 0

    @torch.inference_mode()
    def Read(self, Frame):
        X = np.concatenate((self.Tail, Frame))
        Count = len(X) // Step
        for I in range(Count):
            Part = X[I * Step:(I + 1) * Step].reshape(1, Step)
            Wave, self.Peak = Scale(Part, self.Peak)
            self.Score = float(self.Model(torch.from_numpy(Wave), Rate).item())
        self.Tail = X[Count * Step:]
        return self.Score


class Split:
    def __init__(self, Setting):
        self.Start, self.End, Gap = Setting[:3]
        self.Gap = round(Gap * Rate / 1000)
        self.Short = self.Gap
        self.Clean = 0
        if len(Setting) > 3:
            self.Short = round(Setting[3] * Rate / 1000)
            self.Clean = Setting[4]
        self.Quiet = 0
        self.Low = 0
        self.Length = 0

    def Tick(self, Probability, Energy, Size):
        if self.Length == 0 and Probability < self.Start:
            return "wait"
        self.Length += Size
        if Probability < self.End:
            self.Quiet += Size
        else:
            self.Quiet = 0
        if Energy < self.Clean:
            self.Low += Size
        else:
            self.Low = 0
        Finish = self.Quiet >= self.Gap
        if self.Low >= self.Short and self.Quiet >= 1280:
            Finish = True
        if self.Length >= 18 * Rate and self.Quiet >= 0.32 * Rate:
            Finish = True
        if self.Length >= 28 * Rate:
            Finish = True
        if Finish:
            self.Length = 0
            self.Quiet = 0
            self.Low = 0
            return "end"
        return "read"


def Segments(Frames, Setting, VoiceModel = None, Offset = 160):
    if VoiceModel == None:
        VoiceModel = Voice()
    VoiceModel.Reset()
    Rule = Split(Setting)
    Size = Packet + Offset
    Buffer = np.empty(0, dtype = np.float32)
    Before = np.empty(0, dtype = np.float32)
    for Frame in Frames:
        Energy = float(np.sqrt(np.mean(Frame * Frame)))
        Probability = VoiceModel.Read(Frame)
        Action = Rule.Tick(Probability, Energy, len(Frame))
        if Action == "wait":
            Before = np.concatenate((Before, Frame))[-4480:]
            continue
        if len(Before):
            Buffer = np.concatenate((Before, Frame))
            Before = np.empty(0, dtype = np.float32)
        else:
            Buffer = np.concatenate((Buffer, Frame))
        while len(Buffer) > Size:
            yield Buffer[:Size], False
            Buffer = Buffer[Size:]
            Size = Packet
        if Action == "end":
            yield Buffer, True
            Size = Packet + Offset
            Buffer = np.empty(0, dtype = np.float32)
    if len(Buffer) > 0:
        yield Buffer, True
