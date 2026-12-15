import ctypes
import io
import queue
import threading
import time
import tkinter as tk
import wave
import winsound
from pathlib import Path
from tkinter import font

Root = Path(__file__).resolve().parent
Demo = "5260885647261312884.wav"
Accelerated = {"ranked": "consensus", "short": "fast", "primary": "primary"}
Ink = "#f4f6fb"
Muted = "#a9b5c8"
Base = "#10151e"
Panel = "#192231"
Green = "#88ecc7"
Surface = "#28364a"


def Play(Samples, Rate):
    Buffer = io.BytesIO()
    with wave.open(Buffer, "wb") as File:
        File.setnchannels(1)
        File.setsampwidth(2)
        File.setframerate(Rate)
        File.writeframes((Samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    winsound.PlaySound(Buffer.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)


class Worker:
    def __init__(self):
        self.Messages = queue.Queue()
        self.Stop = threading.Event()
        self.Speech = None
        self.Translator = None
        self.Live = None

    def Run(self, Kind, Mode):
        try:
            self.Messages.put(("status", "Загрузка моделей…"))
            import stream
            from sound import SystemFrames, Segments
            UseGpu = Mode in Accelerated or Mode in ("revision", "instant", "steady", "speech")
            if not UseGpu and self.Speech == None:
                self.Speech = stream.Speech()
                Engine = self.Speech.load()
                Engine.set_language("en")
                Engine.word_timestamps = False
                Engine.set_future_context_ms(320)
            Offset = 0
            if UseGpu:
                from revision_live import Subtitles
                if Mode == "speech":
                    from simul_live import Simultaneous as SpeechCaptions
                    Session = SpeechCaptions()
                elif Mode == "steady":
                    from steady_live import SteadyLive
                    Session = SteadyLive()
                elif Mode == "instant":
                    from instant_live import LivePreview
                    Session = LivePreview()
                elif Mode == "revision":
                    Session = Subtitles()
                else:
                    Session = Subtitles(8, Accelerated[Mode])
                from live_prefix import Prepare
                Prepare(Session.Translator if Mode == "speech" else Session.Translation)
                Offset = 160
            elif Mode in ["learned", "fast", "quality"]:
                from captions import Live, Simultaneous
                if self.Live == None:
                    self.Live = Live()
                Translate = Simultaneous
                Model = self.Live
                Offset = 160
            else:
                if self.Translator == None:
                    self.Translator = stream.Translation()
                    self.Translator.Run("This is an example.")
                Translate = stream.TranslateStream
                Model = self.Translator
            if self.Stop.is_set():
                return
            if Kind == "demo":
                Samples = stream.Audio(Root / "data" / "fleurs" / "dev" / Demo, self.Stop)
                self.Messages.put(("status", "Пример из FLEURS"))
                threading.Thread(target = Play, args = (Samples, stream.Rate), daemon = True).start()
                if Mode == "speech":
                    from simul_live import FileStream
                    Blocks = FileStream(Samples, self.Stop, Session.Burst)
                else:
                    Blocks = stream.FileStream(Samples, self.Stop, Offset)
            else:
                self.Messages.put(("status", "Слушаю звук системы"))
                Frames = SystemFrames(self.Stop)
                if Mode == "speech":
                    Blocks = Session.Stream(Frames)
                else:
                    Blocks = Segments(Frames, Offset)
            Start = time.perf_counter()
            if UseGpu:
                Lines = Session.Lines(Blocks, self.Stop)
            else:
                Lines = Translate(self.Speech, Model, Blocks, self.Stop, Mode)
            for Source, Caption, Seconds, Final in Lines:
                if self.Stop.is_set():
                    break
                if Source or (Mode in ("instant", "steady", "speech") and Caption):
                    if Mode in ("instant", "steady", "speech") and Caption != Session.Confirmed:
                        Caption = Caption.rstrip("… ") + "…"
                    self.Messages.put(("line", Source, Caption, time.perf_counter() - Start, Final))
        except Exception as Error:
            self.Speech = None
            if not self.Stop.is_set():
                self.Messages.put(("error", str(Error)))
        finally:
            self.Messages.put(("done",))


class Window:
    def __init__(self, App):
        self.App = App
        self.Worker = Worker()
        self.State = "idle"
        self.Kind = ""
        self.Overlay = None
        self.Last = 0
        self.Final = False
        self.Modes = {"ranked": "Согласование перевода", "speech": "Синхронно",
                      "steady": "Синхронно v5",
                      "instant": "Синхронно v4",
                      "short": "Малая задержка",
                      "primary": "Без переоценки", "revision": "Повторное распознавание",
                      "learned": "Без исправлений", "fast": "Быстрый перевод",
                      "quality": "Больше контекста"}
        Earlier = Root / "models" / "translation"
        if all((Earlier / Part).is_file() for Part in ("model.bin", "source.spm", "target.spm", "config.json", "shared_vocabulary.json")):
            self.Modes["adaptive"] = "Предварительный текст"
            self.Modes["fixed"] = "Обновление каждые 2 с"
        self.Mode = "ranked"
        App.title("Переводчик  ·  EN → RU")
        App.configure(bg = Base)
        Scale = max(1.0, App.winfo_fpixels("1i") / 96)
        App.minsize(int(648 * Scale), int(438 * Scale))
        App.geometry(f"{int(780 * Scale)}x{int(470 * Scale)}")
        App.protocol("WM_DELETE_WINDOW", self.Close)
        Head = tk.Frame(App, bg = Base)
        Head.pack(fill = "x", padx = 24, pady = (20, 12))
        self.Label(Head, "EN   →   RU", 12, Green, Base, "bold").pack(side = "left")
        self.Status = self.Label(Head, "Готов к запуску", 11, Muted, Base)
        self.Status.pack(side = "right")
        Bar = tk.Frame(App, bg = Base)
        Bar.pack(side = "bottom", fill = "x", padx = 24, pady = (12, 22))
        self.Live = self.Button(Bar, "Звук системы", self.StartLive, Green, Base)
        self.Live.pack(side = "left")
        self.Sample = self.Button(Bar, "Послушать пример", self.StartDemo)
        self.Sample.pack(side = "left", padx = 9)
        self.Pin = self.Button(Bar, "Поверх окон  ↗", self.ShowOverlay)
        self.Pin.pack(side = "right")
        Options = tk.Frame(App, bg = Base)
        Options.pack(side = "bottom", fill = "x", padx = 24, pady = (11, 0))
        self.Switch = self.Button(Options, self.Modes[self.Mode], self.Toggle, Base, Green)
        self.Switch.configure(padx = 0, pady = 3)
        self.Switch.pack(side = "left")
        self.Timer = self.Label(Options, f"Локально   ·   {self.Device()}", 10, Muted, Base)
        self.Timer.pack(side = "right")
        Body = tk.Frame(App, bg = Panel)
        Body.pack(fill = "both", expand = True, padx = 24)
        self.Label(Body, "АНГЛИЙСКИЙ", 9, Muted, Panel, "bold").pack(anchor = "w", padx = 21, pady = (18, 4))
        self.Source = self.Label(Body, "Ожидание речи", 13, Muted, Panel)
        self.Source.pack(fill = "x", padx = 21, pady = (0, 12))
        tk.Frame(Body, height = 1, bg = Surface).pack(fill = "x", padx = 21)
        self.Label(Body, "РУССКИЙ", 9, Green, Panel, "bold").pack(anchor = "w", padx = 21, pady = (14, 4))
        self.Caption = self.Label(Body, "Включите видео на английском и нажмите «Звук системы».", 18, Ink, Panel, "bold")
        self.Caption.pack(fill = "both", expand = True, padx = 21, pady = (0, 14))
        self.Original = self.Source.cget("text")
        self.Translation = self.Caption.cget("text")
        Body.bind("<Configure>", self.Resize)
        self.App.after(40, self.Poll)

    def Label(self, Parent, Text, Size, Color, Background, Weight = "normal"):
        return tk.Label(Parent, text = Text, fg = Color, bg = Background,
                        font = ("Segoe UI", Size, Weight), anchor = "nw",
                        justify = "left", wraplength = 670, borderwidth = 0)

    def Button(self, Parent, Text, Action, Color = Surface, Foreground = Ink):
        return tk.Button(Parent, text = Text, command = Action, font = ("Segoe UI", 11, "bold"),
                         bg = Color, fg = Foreground, activebackground = "#b5f7df",
                         activeforeground = Base, disabledforeground = "#728199",
                         relief = "flat", bd = 0, padx = 15, pady = 10, cursor = "hand2")

    def Resize(self, Event):
        self.Source.configure(wraplength = max(220, Event.width - 46))
        self.Caption.configure(wraplength = max(220, Event.width - 46))
        self.Render(self.Original, self.Translation)

    def Device(self):
        if self.Mode in Accelerated or self.Mode in ("revision", "instant", "steady", "speech"):
            return "GPU"
        return "CPU"

    def Toggle(self):
        Order = list(self.Modes)
        Index = (Order.index(self.Mode) + 1) % len(Order)
        self.Mode = Order[Index]
        self.Switch.configure(text = self.Modes[self.Mode])
        self.Timer.configure(text = self.ModeHint())

    def ModeHint(self):
        if self.Mode in ("instant", "steady", "speech"):
            return "…  до трёх последних слов могут измениться"
        return f"Локально   ·   {self.Device()}"

    def StartDemo(self):
        self.Begin("demo")

    def StartLive(self):
        if self.State == "running":
            self.Worker.Stop.set()
            self.Status.configure(text = "Остановка…")
            self.Live.configure(state = "disabled")
            if self.Kind == "demo":
                winsound.PlaySound(None, 0)
            return
        self.Begin("live")

    def Begin(self, Kind):
        self.State = "running"
        self.Kind = Kind
        self.Worker.Stop.clear()
        self.Final = False
        self.Last = 0
        self.Live.configure(text = "Остановить", bg = "#ffa799")
        self.Sample.configure(state = "disabled")
        self.Switch.configure(state = "disabled")
        self.Render("Ожидание речи", "…")
        self.Status.configure(fg = Green)
        self.Timer.configure(text = self.ModeHint())
        threading.Thread(target = self.Worker.Run, args = (Kind, self.Mode), daemon = True).start()

    def Fit(self, Label, Text, Lines):
        Width = max(260, int(float(Label.cget("wraplength"))) - 4)
        Style = font.Font(font = Label.cget("font"))
        Groups = [""]
        for Word in Text.split():
            New = (Groups[-1] + " " + Word).strip()
            if Groups[-1] and Style.measure(New) > Width:
                Groups.append(Word)
            else:
                Groups[-1] = New
        Label.configure(text = "\n".join(Groups[-Lines:]))

    def Render(self, Original, Translation):
        self.Original = Original
        self.Translation = Translation
        self.Fit(self.Source, Original, 2)
        self.Fit(self.Caption, Translation, 3)
        if self.Overlay != None:
            self.Fit(self.TopText, Translation, 3)

    def Poll(self):
        while not self.Worker.Messages.empty():
            Message = self.Worker.Messages.get()
            Tag = Message[0]
            if Tag == "status":
                self.Status.configure(text = Message[1])
            if Tag == "line":
                self.Last = time.monotonic()
                self.Final = Message[4]
                Text = Message[2]
                if not Text:
                    Text = "…"
                self.Render(Message[1], Text)
                Info = f"{Message[3]:.1f} с    ·    {self.Device()}"
                if self.Mode in ("instant", "steady", "speech") and Text.endswith("…") and not self.Final:
                    Info = "Перевод уточняется    ·    GPU"
                self.Timer.configure(text = Info)
            if Tag == "error":
                self.Render("Не удалось запустить перевод", Message[1])
                self.State = "error"
            if Tag == "done":
                Name = "Готово"
                if self.State == "error":
                    Name = "Ошибка"
                if self.Worker.Stop.is_set():
                    Name = "Остановлено"
                self.Status.configure(text = Name, fg = Muted)
                self.State = "idle"
                self.Live.configure(state = "normal", text = "Звук системы", bg = Green)
                self.Sample.configure(state = "normal")
                self.Switch.configure(state = "normal")
        if self.State == "running" and self.Kind == "live" and self.Final:
            if time.monotonic() - self.Last > 5:
                self.Render("Ожидание речи", "…")
                self.Final = False
        self.App.after(16 if self.Mode in ("instant", "steady", "speech") and self.State == "running" else 50, self.Poll)

    def ShowOverlay(self):
        if self.Overlay != None:
            self.HideOverlay()
            return
        Layer = tk.Toplevel(self.App)
        self.Overlay = Layer
        Layer.overrideredirect(True)
        Layer.attributes("-topmost", True)
        Layer.attributes("-alpha", 0.94)
        Layer.configure(bg = Base)
        Width = min(1050, int(self.App.winfo_screenwidth() * 0.76))
        Left = (self.App.winfo_screenwidth() - Width) // 2
        Bottom = int(self.App.winfo_screenheight() * 0.78)
        Close = self.Button(Layer, "×", self.HideOverlay, Base, Muted)
        Close.pack(side = "right", anchor = "n")
        self.TopText = self.Label(Layer, "", 19, Ink, Base, "bold")
        Style = font.Font(font = self.TopText.cget("font"))
        Height = 3 * Style.metrics("linespace") + 32
        Bottom = min(Bottom, self.App.winfo_screenheight() - Height - 65)
        Layer.geometry(f"{Width}x{Height}+{Left}+{Bottom}")
        self.TopText.configure(wraplength = Width - Close.winfo_reqwidth() - 42,
                               justify = "center", cursor = "fleur", anchor = "center")
        self.TopText.pack(fill = "both", expand = True, padx = 17, pady = 10)
        self.TopText.bind("<ButtonPress-1>", self.DragStart)
        self.TopText.bind("<B1-Motion>", self.Drag)
        self.Pin.configure(text = "Скрыть субтитры")
        self.Fit(self.TopText, self.Translation, 3)

    def DragStart(self, Event):
        self.X = Event.x_root - self.Overlay.winfo_x()
        self.Y = Event.y_root - self.Overlay.winfo_y()

    def Drag(self, Event):
        Left = max(0, Event.x_root - self.X)
        Top = max(0, Event.y_root - self.Y)
        self.Overlay.geometry(f"+{Left}+{Top}")

    def HideOverlay(self):
        self.Overlay.destroy()
        self.Overlay = None
        self.Pin.configure(text = "Поверх окон  ↗")

    def Close(self):
        self.Worker.Stop.set()
        if self.State == "running" and self.Kind == "demo":
            winsound.PlaySound(None, 0)
        self.App.destroy()


if __name__ == "__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    App = tk.Tk()
    Window(App)
    App.mainloop()
