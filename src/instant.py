import re

from captions import Format
from consensus import Policy


def Words(Text):
    return re.findall(r"\b\w+\b", Text.casefold())


class Early(Policy):
    def __init__(self, Setting, Model):
        super().__init__(Setting, Model)
        self.Next = 10400

    def Read(self, Moment, Source, Final):
        if not Final and Source and len(Source.split()) == 1 and not self.Prefix:
            Candidate = Source.rstrip(".!?… ")
            if len(Candidate) >= 3 and Candidate.lower() not in ("the", "and", "but") and Candidate != self.Source:
                self.Source = Candidate
                return True
        return super().Read(Moment, Source, Final)


class Instant:
    def __init__(self, Setting, Model):
        self.Fixed = Policy(Setting, Model)
        self.Source = ""
        self.Prefix = ""
        self.Events = self.Fixed.Events
        self.Steps = []
        self.Extra = ""
        self.Provisional = False
        self.Screen = ""

    def Read(self, Moment, Source, Final):
        self.Provisional = not self.Fixed.Read(Moment, Source, Final)
        self.Prefix = self.Fixed.Prefix
        if not self.Provisional:
            self.Source = self.Fixed.Source
            self.Extra = ""
            return True
        # До первого обычного запроса можно перевести даже одно слово.
        Text = Source.rstrip(".!?… ")
        if Final or self.Fixed.Source or not Text or self.Extra == Text:
            return False
        if Text.casefold() in ("the", "a", "an") or not Words(Text):
            return False
        self.Extra = Text
        self.Source = Text
        return True

    def Commit(self, Moment, Answer, Final):
        Options, Features = Answer.Pick(self.Fixed.Method)
        Old = self.Prefix
        if not self.Provisional:
            self.Fixed.Commit(Moment, Answer, Final)
        self.Prefix = self.Fixed.Prefix
        Fixed = Format(self.Prefix)
        if Final:
            self.Screen = Fixed
            self.Steps.append([Moment, Fixed, Fixed, []])
            return
        Tail = Options[0]
        Scores = []
        if Features:
            Scores = [round(float(P), 4) for P in self.Fixed.Model.Predict(Features)]
        Text = Format((Old + " " + " ".join(Tail)).strip()).rstrip(".!?… ")
        if not Text.startswith(Fixed):
            Text = Fixed
        self.Steps.append([Moment, Fixed, Text, Scores])
        self.Screen = Text
