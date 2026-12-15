from instant import Words
from preview import BeforeNumber, Common


class Steady:
    def __init__(self, Threshold = 0.9, First = 0.22, Change = "repeat", Horizon = 3):
        self.Threshold = Threshold
        self.First = First
        self.Change = Change
        self.Horizon = Horizon
        self.Text = ""
        self.Previous = []
        self.Since = 0

    def Show(self, Step, Final):
        Moment, Fixed, Full, Scores = Step
        if Final:
            self.Text = Fixed
            return Fixed
        Suffix = Full[len(Fixed):]
        Parts = Suffix.split()
        Scores = Scores[-len(Parts):] if Parts else []
        Parts = BeforeNumber(Parts)[:3]
        Size = len(Words(Fixed))
        Tokens = Words(Full)
        Repeat = Common(self.Previous, Tokens)
        self.Previous = Tokens
        Old = Words(self.Text)
        End = 0
        for I, (Part, Score) in enumerate(zip(Parts, Scores)):
            Position = Size + I
            Limit = self.Threshold
            if Position < self.Horizon:
                Limit = self.First if Position == 0 else self.First + 0.12
            elif Position < 5:
                Limit = min(0.78, Limit)
            if I + 1 == len(Scores) and Position > 0:
                Limit = max(Limit, 0.45)
            if Moment <= 10400 and I > 0:
                Limit = max(Limit, 0.68)
            if Position < Repeat:
                Limit -= 0.15
            if Score < Limit:
                break
            End += 1
        Join = " " if Suffix.startswith(" ") else ""
        Extra = " ".join(Parts[:End]).rstrip(".,!?:;…—- ")
        Current = Fixed + Join + Extra if Extra else Fixed
        New = Words(Current)
        if self.Text.startswith(Fixed) and not Current.startswith(self.Text):
            # Сокращение гипотезы само по себе не повод прерывать чтение.
            Shared = Common(Old, New)
            Repeated = Repeat > Shared and len(New) >= len(Old)
            Grows = len(New) > len(Old)
            if self.Change == "bounded" and not (Repeated or (Grows and Moment - self.Since >= 15360)):
                return self.Text
            if self.Change == "repeat" and not Repeated:
                return self.Text
        if Current != self.Text:
            self.Text = Current
            self.Since = Moment
        return self.Text
