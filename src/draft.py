from instant import Words
from preview import BeforeNumber, Common
from stability import Marks


class Draft:
    def __init__(self, First, Third, Late, Change = 0.62, Hold = 0.64, Fifth = None):
        self.First = First
        self.Third = Third
        self.Late = Late
        self.Fifth = Fifth
        self.Change = Change
        self.Hold = round(Hold * 16000)
        self.Text = ""
        self.Since = 0
        self.Previous = []
        self.Reached = False

    def Show(self, Step, Final):
        Time, Fixed, Full, Scores = Step
        if Final:
            self.Text = Fixed
            return Fixed
        Suffix = Full[len(Fixed):]
        Parts = Suffix.split()
        Scores = Scores[-len(Parts):]
        Parts = BeforeNumber(Parts)[:3]
        Size = len(Words(Fixed))
        Tokens = Words(Full)
        Same = Common(Tokens, self.Previous)
        self.Previous = Tokens
        Old = Words(self.Text)
        End = 0
        for I, (Part, Score) in enumerate(zip(Parts, Scores)):
            Position = Size + I
            Limit = self.Late
            if Position == 0:
                Limit = self.First
                if Time > 10400:
                    Limit = min(Limit, self.Third)
            elif Position < 3:
                Limit = self.Third
                if Time <= 10400:
                    Limit = max(Limit, 0.68)
            elif Position < 5:
                Limit = min(self.Late, max(0.76, self.Late - 0.08))
                if self.Fifth != None:
                    Limit = min(self.Fifth, self.Late)
            if Position < Same:
                Limit -= 0.09
            if self.Fifth != None and 0 < Position < 3 and Time >= 18080:
                Limit = min(Limit, 0.44 if Time < 20640 else 0.33)
            if Score < Limit:
                break
            End += 1
        Extra = " ".join(Parts[:End]).rstrip(Marks)
        Current = Fixed
        if Extra:
            if Suffix.startswith(" "):
                Current += " "
            Current += Extra
        if self.Text.startswith(Fixed) and not Current.startswith(self.Text):
            New = Words(Current)
            Shared = Common(Old, New)
            if Shared < len(Old):
                Pos = max(0, Shared - Size)
                Strong = Pos < len(Scores) and Scores[Pos] >= self.Change
                Grows = len(New) > len(Old)
                Repeated = Same > Shared
                Expired = Time - self.Since >= self.Hold
                if self.Reached and not Repeated and not Strong:
                    return self.Text
                if not Grows and not Repeated and not Expired:
                    return self.Text
                if Grows and not (Repeated or Strong or Expired or len(New) >= 3):
                    return self.Text
                if len(New) < len(Old) and not Repeated:
                    return self.Text
        if Current != self.Text:
            self.Text = Current
            self.Since = Time
            if len(Words(Current)) >= 3:
                self.Reached = True
        return self.Text
