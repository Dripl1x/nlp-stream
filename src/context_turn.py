from collections import deque
from statistics import median


class Adaptive:
    def __init__(self, Setting):
        Fast, Gap, Tolerance, Width, Limit, Late, MaxNoise, Minimum = Setting
        self.Fast = Fast // 40
        self.Gap = Gap * 16
        self.Minimum = Minimum * 16
        self.Relative = Tolerance
        self.Width = Width
        self.Limit = Limit
        self.Late = Late * 16
        self.Energy = deque(maxlen = self.Fast)
        self.Background = deque(maxlen = 12)
        self.MaxNoise = MaxNoise
        self.Floor = None
        self.Stable = False
        self.Reset()

    def Reset(self):
        self.Energy.clear()
        self.Probabilities = deque(maxlen = self.Fast)
        self.Peak = 0
        self.Length = 0
        self.Quiet = 0
        self.Silence = 0
        self.Still = 0
        self.Recent = deque(maxlen = self.Width)
        self.Low = 0

    def Tick(self, Probability, Level, Size):
        if self.Length == 0:
            Noise = sum(self.Background) / len(self.Background) if self.Background else None
            if Probability < 0.5 or (Noise != None and Level <= 1.4 * Noise and Probability < 0.88):
                self.Background.append(Level)
                return "wait"
            self.Floor = median(self.Background) if len(self.Background) >= self.Fast else None
            self.Stable = self.Floor != None and max(self.Background) <= 1.18 * min(self.Background) + 0.00001
        self.Length += Size
        self.Energy.append(Level)
        self.Probabilities.append(Probability)
        self.Peak = max(self.Peak * 0.985, Level)
        if Probability < 0.4:
            self.Quiet += Size
        else:
            self.Quiet = 0
        if Probability < self.Limit:
            self.Silence += Size
        else:
            self.Silence = 0
        self.Recent.append(Level)
        End = self.Quiet >= self.Late
        if Level <= min(0.0007, max(0.00006, 0.045 * self.Peak)):
            self.Low += Size
        else:
            self.Low = 0
        if self.Quiet >= 4800 and self.Low >= 12800:
            End = True
        if Level < 0.000002:
            self.Still += Size
        else:
            self.Still = 0
        if self.Still >= self.Minimum and self.Quiet >= 1920 and self.Peak > 0.0001:
            End = True
        if self.Quiet >= 1920 and len(self.Energy) == self.Fast:
            Largest = max(self.Energy)
            Smallest = min(self.Energy)
            Steady = Largest <= self.Relative * Smallest + 0.00001
            Known = self.Stable and 0.82 * self.Floor <= Smallest and Largest <= 1.2 * self.Floor
            VeryLow = Largest < 0.001 and Largest < self.Peak * 0.30
            Certain = self.Quiet >= 4480 and Steady and Largest < 0.001
            Soft = sum(self.Probabilities) < 0.33 * self.Fast
            if Certain or (Known and VeryLow and Soft and Steady):
                End = True
        if self.Silence >= self.Gap and len(self.Recent) == self.Width:
            Largest = max(self.Recent)
            Smallest = min(self.Recent)
            Background = Largest < 0.4 * self.Peak and Largest <= 4 * Smallest + 0.00001
            NearFloor = self.Floor != None and self.Floor > 0.00001 and Largest <= self.MaxNoise * self.Floor
            Comparable = self.Floor != None and self.Floor <= self.MaxNoise * median(self.Recent)
            if Background and NearFloor and Comparable:
                End = True
        if self.Length >= 18 * 16000 and self.Quiet >= 5760:
            End = True
        if self.Length >= 28 * 16000:
            End = True
        if End:
            self.Background.clear()
            self.Background.extend(self.Energy)
            self.Reset()
            return "end"
        return "read"
