import csv
import json
from statistics import median

from captions import Format
from commit import Files, Root
from preview import Measure, Summary, Preview

Results = Root / "results"


def Read(Path):
    return json.loads(Path.read_text(encoding = "utf-8"))


def Fixed(Row):
    Seen = []
    Events = []
    for Moment, Text in Row["events"]:
        Seen.append(Text)
        Events.append((Moment / 16000, Format(" ".join(Seen))))
    return Events


def Visible(Row):
    Screen = Preview()
    Last = ""
    Output = []
    for Step in Row["steps"]:
        T, Prefix, Full, Scores = Step
        Final = T == Row["length"]
        Line = Screen.Show(Step, Final)
        if not Prefix.startswith(Last) or not Line.startswith(Prefix):
            raise ValueError("Изменение подтверждённого начала")
        if any(Char.isdigit() for Char in Line[len(Prefix):]):
            raise ValueError("Цифра в предварительном тексте")
        if len(Line[len(Prefix):].split()) > 3 or (Final and Line != Prefix):
            raise ValueError("Ошибка предварительного текста")
        Last = Prefix
        Output.append((T / 16000, Line))
    if Output[-1][1] != Fixed(Row)[-1][1]:
        raise ValueError("Разные итоговые переводы")
    return Output


def Table(Split):
    Ids = Files(Split)
    Folder = Results / f"instant-{Split}"
    Config = Read(Folder / "settings.json")
    Base = Results / f"consensus-{Split}-8" / "both-strip-103"
    Groups = [("v3", Base, False)]
    for Mode in Config["modes"]:
        Groups.append((Mode, Folder / Mode, False))
        if Mode == "both-strip-103":
            Groups.append(("preview", Folder / Mode, True))
    for Name, Path, Draft in Groups:
        Scores = Read(Path / "summary.json")
        Records = []
        Last = []
        for Id in Ids:
            Row = Read(Path / f"{Id}.json")
            Events = Visible(Row) if Draft else Fixed(Row)
            Value = Measure(Events)
            Records.append(Value)
            Last.append(Value["stable_end"] - Row["length"] / 16000)
        SummaryRow = Summary(Records)
        yield {"split": Split, "mode": Name, "n": len(Ids), "final_BLEU": round(Scores["BLEU"], 4),
               "confirmed_LAAL": round(Scores["LAAL"], 4), **SummaryRow, "last_word": round(median(Last), 4)}


if __name__ == "__main__":
    Rows = list(Table("dev")) + list(Table("test"))
    with (Results / "instant-words.csv").open("w", newline = "", encoding = "utf-8-sig") as File:
        Out = csv.DictWriter(File, fieldnames = list(Rows[0]))
        Out.writeheader()
        Out.writerows(Rows)
    for Row in Rows:
        print(Row)
