from statistics import median, mean

from instant import Words


def Common(A, B):
    for Index, (X, Y) in enumerate(zip(A, B)):
        if X != Y:
            return Index
    return min(len(A), len(B))


def BeforeNumber(Tail):
    for Index, Word in enumerate(Tail):
        if any(Char.isdigit() for Char in Word):
            return Tail[:Index]
    return Tail


class Preview:
    def __init__(self, Threshold = 0.74, MaxWords = 3, Hold = 0.96):
        self.Threshold = Threshold
        self.MaxWords = MaxWords
        self.Hold = round(Hold * 16000)
        self.Text = ""
        self.Since = 0

    def Show(self, Step, Final):
        Moment, Fixed, Full, Scores = Step
        if Final:
            self.Text = Fixed
            return Fixed
        if not Fixed and Scores and Scores[0] < 0.18:
            return self.Text
        Suffix = Full[len(Fixed):]
        Tail = Suffix.split()
        Scores = Scores[-len(Tail):] if Tail else []
        # В начале фразы сразу выводим до трёх слов. Дальше проверяем
        # каждое новое слово и ограничиваем длину изменяемого конца.
        Limit = 0
        Required = max(0, 3 - len(Words(Fixed)))
        for Index, Score in enumerate(Scores[:self.MaxWords]):
            if Index >= Required and Score < self.Threshold:
                break
            if Index > 0 and Index == len(Scores) - 1 and Score < 0.42:
                break
            if Moment <= 10400 and Index >= 1 and Score < 0.68:
                break
            Limit += 1
        Join = " " if Suffix.startswith(" ") else ""
        Extra = " ".join(BeforeNumber(Tail[:Limit])).rstrip(".,!?:;…—- ")
        Current = Fixed + Join + Extra if Extra else Fixed
        if self.Text.startswith(Fixed) and not Current.startswith(self.Text):
            if len(Words(Current)) <= len(Words(self.Text)) and Moment - self.Since < self.Hold:
                return self.Text
        if self.Text != Current:
            self.Text = Current
            self.Since = Moment
        return Current


def Measure(Events):
    Previous = []
    Times = []
    First = {}
    Erased = 0
    Changes = 0
    Stamps = []
    for T, Text in Events:
        Current = Words(Text)
        if Previous == Current:
            continue
        Size = Common(Previous, Current)
        Erased += len(Previous) - Size
        Changes += int(Size < len(Previous))
        Times = Times[:Size] + [T] * (len(Current) - Size)
        Previous = Current
        Stamps.append(T)
        for K in (1, 3, 5):
            if len(Current) >= K and K not in First:
                First[K] = T
    Row = {"erased": Erased, "edits": Changes, "length": len(Times), "updates": len(Stamps)}
    for K in (1, 3, 5):
        if len(Times) >= K:
            Row[f"show{K}"] = First[K]
            Row[f"stable{K}"] = Times[K - 1]
    if Times:
        Row["stable_end"] = Times[-1]
    return Row


def Summary(Records):
    Totals = {}
    for K in (1, 3, 5):
        for Key in (f"show{K}", f"stable{K}"):
            Data = [R[Key] for R in Records if Key in R]
            Totals[Key] = round(median(Data), 4) if Data else None
        Totals[f"n{K}"] = len(Data)
    for Key in ("erased", "edits", "updates"):
        Totals[Key] = round(mean(R[Key] for R in Records), 4)
    Totals["erasure"] = round(sum(R["erased"] for R in Records) / max(1, sum(R["length"] for R in Records)), 4)
    Totals["changed"] = sum(R["edits"] > 0 for R in Records)
    return Totals
