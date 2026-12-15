import numpy as np

Rate = 16000
Hop = 5120
Original = (720, 10000, 200, 20000)


class Pause:
    def __init__(self, Limits):
        self.Gap, self.Long, self.Late, self.Stop = [Value * 16 for Value in Limits]
        self.Length = 0
        self.Silence = 0
        self.Peak = 0
        self.Noise = 0
        self.Recent = []
        self.Before = 0
        self.Ready = False

    def Tick(self, Energy, Size):
        self.Peak = max(Energy, 0.96 * self.Peak)
        self.Recent = self.Recent[-5:] + [Energy]
        if not self.Ready and len(self.Recent) == 6:
            if max(self.Recent) < 0.0007 and max(self.Recent) <= 1.15 * min(self.Recent):
                self.Noise = sum(self.Recent) / 6
                self.Ready = True
        Threshold = min(0.0007, max(0.00006, 0.04 * self.Peak, 1.14 * self.Noise))
        if self.Length == 0:
            Start = 0.0007
            if self.Before >= Rate // 10:
                Start = min(0.0007, max(0.00015, 2.5 * self.Noise))
            if Energy < Start:
                self.Noise = 0.75 * self.Noise + 0.25 * Energy
                if self.Before >= Rate // 10:
                    self.Ready = True
                self.Before = min(Rate // 5, self.Before + Size)
                return "wait"
            self.Length = self.Before
            self.Before = 0
        self.Length += Size
        if Energy < Threshold:
            self.Silence += Size
        else:
            self.Silence = 0
            self.Noise = min(self.Noise, Energy)
        End = self.Silence >= self.Gap
        if self.Length >= self.Long and self.Silence >= self.Late:
            End = True
        if self.Length >= self.Stop:
            End = True
        if End:
            self.Length = 0
            self.Silence = 0
            self.Peak = 0
            self.Noise = Energy
            self.Ready = True
            return "end"
        return "read"


def Segments(Frames, Limits, Offset = 160):
    State = Pause(Limits)
    Size = Hop + Offset
    Buffer = np.empty(0, dtype = np.float32)
    Before = np.empty(0, dtype = np.float32)
    for Frame in Frames:
        Energy = float(np.sqrt(np.mean(Frame * Frame)))
        Decision = State.Tick(Energy, len(Frame))
        if Decision == "wait":
            Before = np.concatenate((Before, Frame))[-Rate // 5:]
            continue
        if len(Before):
            Buffer = np.concatenate((Before, Frame))
            Before = np.empty(0, dtype = np.float32)
        else:
            Buffer = np.concatenate((Buffer, Frame))
        while len(Buffer) > Size:
            yield Buffer[:Size], False
            Buffer = Buffer[Size:]
            Size = Hop
        if Decision == "end":
            yield Buffer, True
            Size = Hop + Offset
            Buffer = np.empty(0, dtype = np.float32)
    if len(Buffer) > 0:
        yield Buffer, True
