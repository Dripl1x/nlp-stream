import csv
import io
import math
import zipfile
from bisect import bisect_right
from functools import lru_cache

from audit_speech import Factory
from corpus import Read, Root
from quality import Events
from replay import Load, PathFor, Reports, WriteTable
from smooth_scores import Reader

Ink = "#192937"
Muted = "#516476"
Grid = "#DCE4E9"
Border = "#A2B1BD"
Colors = {"v5": "#3356A2", "v6": "#007961", "Meta": "#76523A", "local": "#515F72", "wait": "#515F72"}
Scale = 2


def Number(X, Places = 2):
    return f"{X:.{Places}f}".replace(".", ",")


@lru_cache(maxsize = None)
def Font(Size, Bold):
    from PIL import ImageFont
    Names = ["segoeuib.ttf", "DejaVuSans-Bold.ttf"] if Bold else ["segoeui.ttf", "DejaVuSans.ttf"]
    for Name in Names:
        try:
            return ImageFont.truetype(Name, Scale * Size)
        except OSError:
            continue
    raise ValueError("Для построения графиков нужен Segoe UI или DejaVu Sans")


def GetData():
    Scores = Read(Reports / "comparison.json")
    Plan = Read(Reports / "decision.json")
    Ids = None
    Times = {}
    Points = {}
    for Name in ("v5", "v6"):
        Choice = Plan["versions"]["test"][Name]
        Rows = Load(PathFor("test", Choice["model"], Choice["tag"]), Choice["mode"])
        if Ids == None:
            Ids = list(Rows)
        if list(Rows) != Ids:
            raise ValueError("Разные подмножества теста")
        Show = Factory(Choice["draft"])
        Stable = []
        for Row in Rows.values():
            History = Events(Row, Show())
            Details = Reader(History)
            if "stable3" in Details:
                Stable.append(Details["stable3"])
        Stable.sort()
        Data = next(R for R in Scores if R["split"] == "test" and R["version"] == Name)
        if Data["within_2"] != bisect_right(Stable, 2.0) or Data["n"] != len(Ids) or Data["n3"] != len(Stable):
            raise ValueError("Разные результаты показа")
        Times[Name] = Stable
        Points[Name] = Data["LAAL"], Data["BLEU"]
    for Name in ("local", "wait"):
        Score = next(R for R in Scores if R["split"] == "test" and R["version"] == Name)
        if Score["n"] != len(Ids) or Name == "wait" and not Score["mode"].endswith("-5"):
            raise ValueError("Другие условия сравнения")
        Points[Name] = Score["LAAL"], Score["BLEU"]
    with zipfile.ZipFile(Root / "data" / "seamless_streaming.zip") as Archive:
        Table = Archive.read("streaming_metrics/s2tt.csv").decode("utf-8-sig")
    Label = next(R for R in csv.DictReader(io.StringIO(Table)) if R["src"] == "eng" and R["tgt"] == "rus" and float(R["threshold"]) == 0.4)
    Points["Meta"] = float(Label["LAAL"]), float(Label["bleu13a"])
    Thresholds = sorted(set([0, 1, 1.5, 2, 3, 4] + Times["v5"] + Times["v6"]))
    Curve = [{"seconds": T, "n": len(Ids), "v5": bisect_right(Times["v5"], T),
              "v6": bisect_right(Times["v6"], T)} for T in Thresholds]
    return Curve, Points


def Plot(Curve, Points):
    from PIL import Image, ImageDraw
    Width, Height = 1620, 866
    Surface = Image.new("RGB", (Width * Scale, Height * Scale), "white")
    Pen = ImageDraw.Draw(Surface)

    def Line(X, Y, U, V, Color = Grid, Size = 1):
        Pen.line([round(X * Scale), round(Y * Scale), round(U * Scale), round(V * Scale)],
                 fill = Color, width = round(Size * Scale))

    def Label(X, Y, Text, Size, Color = Ink, Anchor = "lm", Bold = False, Outline = 0):
        Pen.text((round(X * Scale), round(Y * Scale)), Text, font = Font(Size, Bold), fill = Color,
                 anchor = Anchor, stroke_width = Scale * Outline, stroke_fill = "white")

    def Mark(X, Y, Color, Radius = 9):
        Box = tuple(round(V * Scale) for V in (X - Radius, Y - Radius, X + Radius, Y + Radius))
        Pen.ellipse(Box, Color, "white", width = 2 * Scale)

    Count = Curve[0]["n"]
    Label(54, 60, "Синхронный перевод с английского на русский", 42, Bold = True)
    Label(54, 115, f"FLEURS, {Count} записей. Время отсчитывается от начала речи без учёта вычислений.", 25, Muted)
    Line(54, 159, Width - 54, 159, Border)
    Label(54, 212, "Качество и задержка", 30, Bold = True)
    Label(853, 212, "Когда перестают меняться первые три слова", 28, Bold = True)
    Label(54, 260, "Чем левее и выше точка, тем лучше.", 22, Muted)
    Check = next(R for R in Curve if R["seconds"] == 2)
    Label(853, 260, "Через 2 с", 22, Muted)
    for K, X in [("v5", 1005), ("v6", 1275)]:
        Line(X, 262, X + 35, 262, Colors[K], 5)
        Label(X + 48, 260, K + "   " + Number(100 * Check[K] / Count, 1) + " %", 23, Colors[K], Bold = True)
    Top = 348
    Bottom = 690
    One, Two = 115, 755
    Three, Four = 940, 1550
    Label(One, 310, "BLEU", 21, Muted)
    Label(Three, 310, "Доля записей, %", 21, Muted)
    X0 = min(1.2, math.floor((min(X for X, Y in Points.values()) - 0.06) * 5) / 5)
    X1 = max(2.0, math.ceil((max(X for X, Y in Points.values()) + 0.02) * 5) / 5)
    Y0 = math.floor(min(Y for X, Y in Points.values()) - 0.5)
    Y1 = math.ceil(max(Y for X, Y in Points.values()) + 0.65)
    def Lag(T):
        return One + (Two - One) * (T - X0) / (X1 - X0)
    def Quality(B):
        return Bottom - (Bottom - Top) * (B - Y0) / (Y1 - Y0)
    def Seconds(T):
        return Three + (Four - Three) * T / 4
    def Percent(P):
        return Bottom - (Bottom - Top) * P / 100
    for B in range(Y0, Y1 + 1):
        Line(One, Quality(B), Two, Quality(B))
        Label(One - 20, Quality(B), str(B), 21, Muted, "rm")
    for I in range(round(5 * X0), round(5 * X1) + 1):
        X = Lag(I / 5)
        Line(X, Top, X, Bottom)
        Label(X, Bottom + 31, Number(I / 5, 1), 21, Muted, "mm")
    Labels = {"v5": ("v5", -50, 37, "rm"), "v6": ("v6", -63, -32, "rm"),
              "Meta": ("SeamlessStreaming", 7, -61, "rm"),
              "local": ("Local Agreement", -21, -64, "lm"), "wait": ("wait-5", 0, 35, "mm")}
    for Name, (Title, Dx, Dy, Align) in Labels.items():
        X, Y = Points[Name]
        PX, PY = Lag(X), Quality(Y)
        if Name in ("v5", "v6"):
            Line(PX, PY, PX + Dx + 8, PY + Dy + 9, Colors[Name], 1.6)
        elif Dy < 0:
            Line(PX, PY, PX, PY + Dy + 41, Colors[Name], 1.6)
        else:
            Line(PX, PY, PX, PY + Dy - 16, Colors[Name], 1.6)
        Value = Number(Y, 1 if Name == "Meta" else 2) + " BLEU, " + Number(X) + " с"
        Label(PX + Dx, PY + Dy, Title, 23, Colors[Name], Align, True, 2)
        Label(PX + Dx, PY + Dy + 26, Value, 20, Ink, Align, False, 2)
    for Name, (X, Y) in Points.items():
        Mark(Lag(X), Quality(Y), Colors[Name], 9)
    for P in range(0, 101, 20):
        Line(Three, Percent(P), Four, Percent(P))
        Label(Three - 20, Percent(P), str(P), 21, Muted, "rm")
    for T in range(5):
        Line(Seconds(T), Top, Seconds(T), Bottom)
        Label(Seconds(T), Bottom + 31, str(T), 21, Muted, "mm")
    for Y in range(Top, Bottom, 16):
        Line(Seconds(2), Y, Seconds(2), min(Y + 8, Bottom), Border, 2)
    for Name in ["v5", "v6"]:
        Path = []
        Last = 0
        for Row in Curve:
            if Row["seconds"] > 4:
                break
            X = Seconds(Row["seconds"])
            Y = Percent(Row[Name] * 100 / Count)
            Path.extend([(X, Percent(Last)), (X, Y)])
            Last = Row[Name] * 100 / Count
        Pen.line([(round(X * Scale), round(Y * Scale)) for X, Y in Path], fill = Colors[Name],
                 width = 4 * Scale, joint = "curve")
    for Name in ["v5", "v6"]:
        Mark(Seconds(2), Percent(100 * Check[Name] / Count), Colors[Name])
    Label((One + Two) / 2, 766, "Задержка подтверждённого текста LAAL, с", 22, Ink, "mm")
    Label((Three + Four) / 2, 766, "Время от начала речи, с", 22, Ink, "mm")
    Line(54, 801, Width - 54, 801)
    Label(54, 832, "Результат SeamlessStreaming взят из таблицы Meta при пороге 0,4. Остальные значения получены в этом эксперименте.", 20, Muted)
    return Surface.resize((Width, Height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    Curve, Points = GetData()
    ImageData = Plot(Curve, Points)
    WriteTable(Reports / "curve.csv", Curve)
    from PIL.PngImagePlugin import PngInfo
    Info = PngInfo()
    Info.add_itxt("Author", "Казарин Евгений")
    Info.add_itxt("Title", "Синхронный перевод с английского на русский. FLEURS")
    ImageData.save(Reports / "quality.png", pnginfo = Info)
    print("Точек на графике", len(Curve), flush = True)
