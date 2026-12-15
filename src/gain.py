import argparse
import time

from corpus import Check, FilesHash, Read, Results, Save
from speech_data import Restore, Scores
from speech_turns import Voice, load_silero_vad, torch


class Boost:
    def __init__(self, Model, Gain):
        self.Model = Model
        self.Gain = Gain

    def reset_states(self):
        self.Model.reset_states()

    def __call__(self, Wave, Rate):
        return self.Model(Wave * self.Gain, Rate)


def Listener(Gain):
    Reader = Voice()
    if Gain != 1:
        Reader.Model = Boost(Reader.Model, Gain)
    return Reader


def Collect(Split, Gain):
    torch.set_num_threads(1)
    Folder = Results / f"energy-{Split}"
    Target = Results / f"voice{Gain}-{Split}"
    Sources = FilesHash(["speech_turns.py", "speech_data.py", "turn_data.py", "gain.py"])
    Check(Target, {"inputs": Read(Folder / "settings.json"), "files": Sources, "gain": Gain})
    Files = sorted(Folder.glob("group-*.json"))
    Info = [Read(F) for F in Files]
    Vad = Boost(load_silero_vad(), Gain)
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
            Series = Scores(Vad, [Row[Name] for Row in Rows])
            for Row, Trace in zip(Values, Series):
                Row[Name] = Trace
        for File, Row in zip(Files[First:Last], Values):
            Save(Target / File.name, Row)
        Time = time.monotonic() - Start
        print(f"{Last}/{len(Info)}   {Last / len(Info):.1%}   {Last / Time:.2f} потока/с   Осталось {Time * (len(Info) - Last) / Last:.0f} c", flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--gain", type = int, default = 6)
    Args = Parser.parse_args()
    Collect(Args.split, Args.gain)
