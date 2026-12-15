import argparse
import threading
import time

from corpus import Check, Corpus, Digest, FilesHash, Hash, Read, Results, Save, Traces

Padding = {"pad": {7840: 5120, 10400: 2560}, "second": {10400: 2560}}


def Amount(Name, Size, Final):
    if Final:
        return 0
    return Padding.get(Name, {}).get(Size, 0)


def SignalFor(Wave, Name, Final):
    Extra = Amount(Name, len(Wave), Final)
    if Extra == 0:
        return Wave
    import torch
    return torch.nn.functional.pad(Wave, (0, Extra))


def Replace(Record, Name, First):
    Trace = []
    for T, Text in Record["trace"]:
        if Amount(Name, T, T == Record["length"]):
            Text = First[T]
        Trace.append([T, Text])
    return {**Record, "trace": Trace}


def Development(Labels):
    Settings = Results / "onset"
    Captions = {Time: {} for Time in Padding["pad"]}
    for Path in sorted(Settings.glob("part-*.json")):
        Data = Read(Path)
        for T, Extra in Padding["pad"].items():
            Captions[T].update(Data[f"{T // 16}-{Extra // 16}"])
    return {Id: {T: Values[Id] for T, Values in Captions.items()} for Id in Labels}


def Recognize(Split, Keys, Audio, Name, Listener):
    from cadence import Signal
    from relisten import Transcribe
    from stream import Audio as Waveform, Speech, torch
    if Listener == None:
        Listener = Speech("cuda")
        Listener.load().set_language("en")
    Output = {Id: {} for Id in Keys}
    Work = []
    for Id in Keys:
        Record = Audio[Id]
        Times = [T for T in Padding[Name] if T < Record["length"]]
        if not Times:
            continue
        X = Waveform(Signal(Split, Id), threading.Event())
        Start = Record["start"]
        for T in Times:
            Prefix = torch.from_numpy(X[Start:Start + T])
            if len(Prefix) != T:
                raise ValueError("Неполная запись")
            Work.append((Id, T, SignalFor(Prefix, Name, False)))
    for Start in range(0, len(Work), 48):
        Group = Work[Start:Start + 48]
        Texts = Transcribe(Listener, [Wave for Id, T, Wave in Group])
        for (Id, T, Wave), Text in zip(Group, Texts):
            Output[Id][T] = Text
    return Output, Listener


def Generate(Split, Name, Decision):
    if Split != "dev":
        Version = Read(Decision)["versions"][Split]["v6"]
        if Version["input"] != Name:
            raise ValueError("Нет такого режима в плане")
    Labels = Corpus(Split)
    Folder = Results / f"{Name}-{Split}"
    Audio = {Id: Read(Results / f"burst-{Split}" / f"{Id}.json") for Id in Labels}
    Source = Traces(Split, Labels)
    for Id, Record in Source.items():
        Available = dict(Audio[Id]["trace"])
        if any(Available[T] != Text for T, Text in Record["trace"]):
            raise ValueError("Изменился исходный текст")
    Scripts = ["leading.py", "onset.py", "cadence.py", "relisten.py", "stream.py", "models/speech/v4_rnnt.ckpt"]
    Inputs = {"files": FilesHash(Scripts), "source": Hash(Audio), "padding": Name, "split": Split, "batch": 48}
    if Split != "dev":
        Inputs["decision"] = Digest(Decision)
    Check(Folder, Inputs)
    Keys = [Id for Id in Labels if not (Folder / f"{Id}.json").exists()]
    if not Keys:
        return
    Listener = None
    Began = time.monotonic()
    Saved = Development(Labels) if Split == "dev" else None
    for Start in range(0, len(Keys), 48):
        Group = Keys[Start:Start + 48]
        First = Saved
        if Split != "dev":
            First, Listener = Recognize(Split, Group, Audio, Name, Listener)
        for Id in Group:
            Result = Replace(Audio[Id], Name, First[Id])
            Save(Folder / f"{Id}.json", Result)
        Done = Start + len(Group)
        Elapsed = time.monotonic() - Began
        print(f"{Split} {Name} {Done}/{len(Keys)}   {Done / len(Keys):.1%}   {Done / Elapsed:.2f} зап./с   Осталось {Elapsed * (len(Keys) - Done) / Done:.0f} c", flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--plan", action = "store_true")
    Args = Parser.parse_args()
    if Args.plan:
        Decision = Results / "replay" / "decision.json"
        Name = Read(Decision)["live"]["input"]
        if Name in Padding:
            for Split in ["test", "audit", "tatoeba"]:
                Generate(Split, Name, Decision)
    else:
        for Key in Padding:
            Generate("dev", Key, None)
