import argparse
import hashlib
import json
import re
import threading
import time
from pathlib import Path

from stream import Audio, Rate, Root, Speech, torch
from commit import Files, Save

Results = Root / "results"
Hop = 5120
Offset = 160


def Positions(Length):
    return list(range(2 * Hop + Offset, Length, Hop)) + [Length]


@torch.inference_mode()
def Transcribe(Recognizer, Waves):
    Model = Recognizer.load().model
    Device = Model._device
    Batch = torch.nn.utils.rnn.pad_sequence(Waves, batch_first = True).to(Device)
    Lengths = torch.tensor([len(Wave) for Wave in Waves], device = Device)
    Encoded, Count = Model(Batch, Lengths, language = "en")
    Data = Model.decodings["e2e"].decode(Model.heads["e2e"], Encoded.float(), Count)
    return [Text.strip() for Text, Tokens, Frames in Data]


def Digest(File):
    with File.open("rb") as Data:
        return hashlib.file_digest(Data, "sha256").hexdigest()


def Words(Text):
    return re.findall(r"[a-z0-9]+", Text.lower())


def Errors(Source, Target):
    Row = list(range(len(Source) + 1))
    for Word in Target:
        New = [Row[0] + 1]
        for Index, Other in enumerate(Source):
            New.append(min(New[-1] + 1, Row[Index + 1] + 1, Row[Index] + int(Word != Other)))
        Row = New
    return Row[-1]


def Review(Split, Folder, Ids):
    Metadata = Root / "data" / "fleurs" / f"en_us_{Split}.tsv"
    Texts = {}
    for Line in Metadata.read_text(encoding = "utf-8").splitlines():
        Key, File, English = Line.split("\t")[:3]
        Texts[File[:-4]] = Words(English)
    Total = 0
    Base = 0
    New = 0
    for Id in Ids:
        Old = Results / f"speech-{Split}-320" / f"{Id}.json"
        Current = Folder / f"{Id}.json"
        Before = json.loads(Old.read_text(encoding = "utf-8"))["trace"][-1][1]
        After = json.loads(Current.read_text(encoding = "utf-8"))["trace"][-1][1]
        Total += len(Texts[Id])
        Base += Errors(Texts[Id], Words(Before))
        New += Errors(Texts[Id], Words(After))
    Scores = {"words": Total, "errors_stream": Base, "errors_relisten": New}
    print(Scores, flush = True)
    Save(Folder / "wer.json", Scores)


def Run(Args):
    Split = Args.split
    Input = Results / f"speech-{Split}-320"
    Folder = Results / f"relisten-{Split}-{Args.device}"
    Folder.mkdir(exist_ok = True, parents = True)
    Ids = Files(Split)
    if Args.count:
        Ids = Ids[:Args.count]
    Settings = {"model": Digest(Root / "models" / "speech" / "v4_rnnt.ckpt"), "device": Args.device,
                "hop": Hop, "offset": Offset, "batch": Args.batch, "group": Args.group,
                "split": Split, "source": Digest(Path(__file__))}
    Config = Folder / "settings.json"
    if Config.exists() and json.loads(Config.read_text(encoding = "utf-8")) != Settings:
        raise ValueError("Разные настройки")
    Save(Config, Settings)
    Recognizer = Speech(Args.device)
    Engine = Recognizer.load()
    Engine.set_language("en")
    if not Engine.model.encoder.dual_mode:
        raise ValueError("Ожидался энкодер с полным контекстом")
    Start = time.monotonic()
    Done = 0
    Left = sum(not (Folder / f"{Id}.json").exists() for Id in Ids)
    for First in range(0, len(Ids), Args.group):
        Rows = {}
        Packets = []
        for Id in Ids[First:First + Args.group]:
            Meta = json.loads((Input / f"{Id}.json").read_text(encoding = "utf-8"))
            Output = Folder / f"{Id}.json"
            if Output.exists():
                Old = json.loads(Output.read_text(encoding = "utf-8"))
                if Old["length"] != Meta["length"] or Old["start"] != Meta["start"]:
                    raise ValueError(Id)
                continue
            Signal = Audio(Root / "data" / "fleurs" / Split / f"{Id}.wav", threading.Event())
            Begin = Meta["start"]
            Wave = torch.from_numpy(Signal[Begin:Begin + Meta["length"]])
            Rows[Id] = {"start": Begin, "length": len(Wave), "trace": []}
            for End in Positions(len(Wave)):
                Packets.append((End, Id, Wave[:End]))
        Packets.sort()
        for Index in range(0, len(Packets), Args.batch):
            Batch = Packets[Index:Index + Args.batch]
            Texts = Transcribe(Recognizer, [Wave for End, Id, Wave in Batch])
            for (End, Id, Wave), Text in zip(Batch, Texts):
                Rows[Id]["trace"].append([End, Text])
        for Id, Row in Rows.items():
            Save(Folder / f"{Id}.json", Row)
        if Rows:
            Done += len(Rows)
            Elapsed = time.monotonic() - Start
            print(f"{Done}/{Left}  {100 * Done / Left:.1f}%  {Done / Elapsed:.2f} зап./с  Осталось {Elapsed * (Left - Done) / Done:.0f} с", flush = True)
    if not Args.count:
        Review(Split, Folder, Ids)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cuda")
    Parser.add_argument("--count", type = int)
    Parser.add_argument("--batch", type = int, default = 48)
    Parser.add_argument("--group", type = int, default = 48)
    Run(Parser.parse_args())
