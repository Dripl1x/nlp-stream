import argparse
import time

import numpy as np

from corpus import Check, FilesHash, Read, Results, Save
from speech_turns import Scale, Step, Voice, load_silero_vad, torch, Rate
from turn_data import Energy, Signals


@torch.inference_mode()
def Scores(Detector, Signals):
    Width = (max(map(len, Signals)) + Step - 1) // Step
    N = len(Signals)
    Input = np.zeros((N, Width * Step), dtype = np.float32)
    for I, Wave in enumerate(Signals):
        Input[I, :len(Wave)] = Wave
    Peak = np.zeros(N, dtype = np.float32)
    P = np.zeros((N, Width + 1), dtype = np.float32)
    Detector.reset_states()
    for I in range(Width):
        Batch = Input[:, I * Step:(I + 1) * Step]
        Batch, Peak = Scale(Batch, Peak)
        P[:, I + 1] = Detector(torch.from_numpy(Batch), Rate).flatten().numpy()
    Series = []
    for I, Wave in enumerate(Signals):
        Samples = np.arange(640, len(Wave), 640).tolist() + [len(Wave)]
        Series.append(P[I, np.array(Samples) // Step].tolist())
    return Series


def Restore(I, Info, Seed):
    Waves = {}
    Random = np.random.default_rng(42)
    if Seed:
        Random.bit_generator.state = Seed
    for Name, X, Marks in Signals(Info["split"], Info["ids"]):
        Waves[Name] = X
        if Name != "native":
            Source = Random
            if Name != "1000":
                Source = np.random.default_rng(42 + I * 10000 + int(Name))
            Noise = Source.normal(0, 0.0002, size = len(X)).astype(np.float32)
            Waves[Name + "-noise"] = X + Noise
    for Key in Waves:
        if Energy(Waves[Key]) != Info["rows"][Key]["values"]:
            raise ValueError(f"Другая запись {I} {Key}")
    return Waves


def Collect(Split):
    torch.set_num_threads(1)
    Folder = Results / f"energy-{Split}"
    Target = Results / f"voice-{Split}"
    Sources = FilesHash(["speech_turns.py", "speech_data.py", "turn_data.py"])
    Check(Target, {"inputs": Read(Folder / "settings.json"), "files": Sources})
    Files = sorted(Folder.glob("group-*.json"))
    Info = [Read(F) for F in Files]
    Vad = load_silero_vad()
    Test = Voice()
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
            State = None
            if I:
                State = Info[I - 1]["random"]
            Rows.append(Restore(I * 12, Info[I], State))
        for Name in Rows[0]:
            Waves = [Row[Name] for Row in Rows]
            Series = Scores(Vad, Waves)
            if First == 0 and Name in ("native", "560-noise"):
                Test.Reset()
                Stepwise = [Test.Read(Waves[0][K:K + 640]) for K in range(0, len(Waves[0]), 640)]
                Diff = np.max(np.abs(np.array(Stepwise) - Series[0]))
                print(Name, "Расхождение на первом потоке", Diff, flush = True)
                if Diff > 0.002:
                    raise ValueError("Разные значения вероятности речи")
            for Row, Trace in zip(Values, Series):
                Row[Name] = Trace
        for File, Row in zip(Files[First:Last], Values):
            Save(Target / File.name, Row)
        Time = time.monotonic() - Start
        print(f"{Last}/{len(Info)}   {Last / len(Info):.1%}   {Last / Time:.2f} потока/с   Осталось {Time * (len(Info) - Last) / Last:.0f} c", flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Collect(Parser.parse_args().split)
