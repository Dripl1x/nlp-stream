import argparse
import time

import numpy as np

from corpus import Check, FilesHash, Read, Results, Save
from speech_data import Restore
from speech_turns import Step, Rate, Voice, torch, load_silero_vad

Options = ["moderate", "fast", "quiet", "fall"]


def Scale(X, Peak, Modes):
    Level = np.sqrt(np.mean(X * X, axis = 1))
    Release = np.full_like(Level, 0.985)
    Release[Modes == "moderate"] = 0.94
    Release[Modes == "fast"] = 0.80
    Release[(Modes == "quiet") & (Level < 0.12 * Peak)] = 0.80
    Release[(Modes == "fall") & (Level < 0.035 * Peak)] = 0.65
    Peak = np.maximum(Release * Peak, Level)
    Gain = np.minimum(50.0, 0.075 / np.maximum(0.0005, Peak))
    return X * Gain[:, None], Peak


class Detector(Voice):
    def __init__(self, Setting):
        self.Modes = np.array([Setting])
        super().__init__()

    @torch.inference_mode()
    def Read(self, Frame):
        X = np.concatenate((self.Tail, Frame))
        Count = len(X) // Step
        for I in range(Count):
            Part = X[I * Step:(I + 1) * Step].reshape(1, Step)
            Wave, self.Peak = Scale(Part, self.Peak, self.Modes)
            self.Score = float(self.Model(torch.from_numpy(Wave * 6), Rate).item())
        self.Tail = X[Count * Step:]
        return self.Score


@torch.inference_mode()
def Scores(Model, Signals, Settings):
    Width = (max(map(len, Signals)) + Step - 1) // Step
    N = len(Signals)
    Input = np.zeros((N, Width * Step), dtype = np.float32)
    for I, Wave in enumerate(Signals):
        Input[I, :len(Wave)] = Wave
    Modes = np.repeat(Settings, N)
    Peak = np.zeros(len(Modes), dtype = np.float32)
    P = np.zeros((len(Modes), Width + 1), dtype = np.float32)
    Model.reset_states()
    for I in range(Width):
        Part = Input[:, I * Step:(I + 1) * Step]
        Batch = np.tile(Part, (len(Settings), 1))
        Wave, Peak = Scale(Batch, Peak, Modes)
        P[:, I + 1] = Model(torch.from_numpy(Wave * 6), Rate).flatten().numpy()
    Series = []
    for I, Wave in enumerate(Signals):
        Samples = np.arange(640, len(Wave), 640).tolist() + [len(Wave)]
        Positions = np.array(Samples) // Step
        Series.append({Mode: P[I + J * N, Positions].tolist() for J, Mode in enumerate(Settings)})
    return Series


def Collect(Split, Settings):
    torch.set_num_threads(1)
    Folder = Results / f"energy-{Split}"
    Target = Results / f"levels-{Split}"
    Sources = FilesHash(["speech_turns.py", "speech_data.py", "turn_data.py", "levels.py"])
    Check(Target, {"inputs": Read(Folder / "settings.json"), "files": Sources, "modes": Settings})
    Files = sorted(Folder.glob("group-*.json"))
    Info = [Read(F) for F in Files]
    Model = load_silero_vad()
    Start = time.monotonic()
    Width = 8
    for First in range(0, len(Info), Width):
        Last = min(First + Width, len(Info))
        if all((Target / File.name).exists() for File in Files[First:Last]):
            continue
        Rows = []
        Values = [{} for I in range(First, Last)]
        for I in range(First, Last):
            Info[I]["split"] = Split
            State = Info[I - 1]["random"] if I else None
            Rows.append(Restore(I * 12, Info[I], State))
        for Name in Rows[0]:
            Series = Scores(Model, [Row[Name] for Row in Rows], Settings)
            for I, Group in enumerate(Series):
                Values[I][Name] = Group
            if First == 0 and Name == "400":
                Wave = Rows[0][Name]
                for Mode in Settings:
                    Single = Detector(Mode)
                    Online = [Single.Read(Wave[K:K + 640]) for K in range(0, len(Wave), 640)]
                    Difference = max(abs(A - B) for A, B in zip(Online, Series[0][Mode], strict = True))
                    if Difference > 0.002:
                        raise ValueError(f"{Mode}, расхождение {Difference}")
                    print(Mode, "Сверка с обработкой по одному блоку", round(Difference, 7), flush = True)
            Fraction = (First + (Last - First) * len(Values[0]) / len(Rows[0])) / len(Info)
            Elapsed = time.monotonic() - Start
            print(f"{Split} {First + 1}–{Last}/{len(Info)}  {Name}  {Fraction:.1%}   Осталось {Elapsed * (1 - Fraction) / Fraction:.0f} c", flush = True)
        for File, Entry in zip(Files[First:Last], Values):
            if not (Target / File.name).exists():
                Save(Target / File.name, Entry)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Args = Parser.parse_args()
    Settings = Options
    if Args.split == "test":
        Settings = [Read(Results / "start-choice.json")["level"]]
        if Settings == ["original"]:
            print("Использованы сохранённые оценки")
            raise SystemExit(0)
    Collect(Args.split, Settings)
