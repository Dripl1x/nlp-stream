import argparse
import json
import threading
import time
from pathlib import Path

from recognize import Bounds, Progress, load_silero_vad
from relisten import Audio, Digest, Hop, Offset, Positions, Results, Root, Save, Speech, Transcribe, torch
from resources import Extract, Fetch, Folder

Revision = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
Url = f"https://huggingface.co/datasets/google/fleurs/resolve/{Revision}/data/"
Hashes = {"en_us_train.tar.gz": "5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5",
          "ru_ru_train.tsv": "a18a051553daba44130d323ff8c7387dcde64ce855ade317c53209c0922885dc",
          "en_us_train.tsv": "3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852"}


def Download():
    for Name, Address in zip(Hashes, ["en_us/audio/train.tar.gz", "ru_ru/train.tsv", "en_us/train.tsv"]):
        Fetch("data/fleurs/" + Name, Url + Address, Hashes[Name])
    Extract("train")


def Read(File):
    return json.loads(File.read_text(encoding = "utf-8"))


def Settings(Out, Config):
    Out.mkdir(exist_ok = True, parents = True)
    File = Out / "settings.json"
    if File.exists():
        if Read(File) != Config:
            raise ValueError(f"Изменились условия расчёта в {Out}")
        return
    Save(File, Config)


def ReadWave(File, Cache, Vad):
    X = torch.from_numpy(Audio(File, threading.Event()))
    Id = File.stem
    if Id not in Cache:
        Begin, End = Bounds(X, Vad)
        Cache[Id] = [Begin, End, len(X)]
    Begin, End, Size = Cache[Id]
    if Size != len(X) or not 0 <= Begin < End <= Size:
        raise ValueError(f"Другая запись {Id}")
    return Begin, X[Begin:End]


def Timings(Output, Config):
    Location = Root / "data" / "bounds" / Output.name
    Settings(Location, Config)
    File = Location / "speech.json"
    if File.exists():
        return File, Read(File)
    return File, {}


def Recognize(Source, Ids, Output, Names, Group = 48, Batch = 48, Suffix = ".wav", OnlyTimes = False):
    Files = [Path(__file__), Root / "relisten.py", Root / "stream.py", Root / "recognize.py",
             Root / "models" / "speech" / "v4_rnnt.ckpt"]
    Config = {"files": {Path.name: Digest(Path) for Path in Files}, "inputs": Names, "device": "cuda",
              "hop": Hop, "offset": Offset, "batch": Batch, "group": Group, "count": len(Ids), "extension": Suffix}
    Settings(Output, Config)
    Left = sum(not (Output / f"{Id}.json").exists() for Id in Ids)
    if not Left:
        return
    Vad = load_silero_vad()
    FileTimes, Cache = Timings(Output, Config)
    if OnlyTimes:
        torch.set_num_threads(1)
        Todo = [Id for Id in Ids if Id not in Cache and not (Output / f"{Id}.json").exists()]
        Start = time.monotonic()
        for Index, Id in enumerate(Todo, 1):
            ReadWave(Source / f"{Id}{Suffix}", Cache, Vad)
            if Index % 48 == 0 or Index == len(Todo):
                Save(FileTimes, Cache)
                Progress(Index, len(Todo), Start)
        return
    Recognizer = Speech("cuda")
    Engine = Recognizer.load()
    Engine.set_language("en")
    if not Engine.model.encoder.dual_mode:
        raise ValueError("Ожидался энкодер с полным контекстом")
    torch.set_num_threads(2)
    print("Записей", Left, flush = True)
    Started = time.monotonic()
    Done = 0
    for First in range(0, len(Ids), Group):
        Keys = Ids[First:First + Group]
        if all((Output / f"{Id}.json").is_file() for Id in Keys):
            continue
        Rows = {}
        Packets = []
        for Id in Keys:
            Begin, Wave = ReadWave(Source / f"{Id}{Suffix}", Cache, Vad)
            Rows[Id] = {"start": Begin, "length": len(Wave), "trace": []}
            for Position in Positions(len(Wave)):
                Packets.append((Position, Id, Wave[:Position]))
        Save(FileTimes, Cache)
        Packets.sort()
        for Index in range(0, len(Packets), Batch):
            Block = Packets[Index:Index + Batch]
            Texts = Transcribe(Recognizer, [Wave for Position, Id, Wave in Block])
            for (Position, Id, Wave), Text in zip(Block, Texts):
                Rows[Id]["trace"].append([Position, Text])
        for Id, Row in Rows.items():
            File = Output / f"{Id}.json"
            if not File.exists():
                Save(File, Row)
                Done += 1
        Progress(Done, Left, Started)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--download", action = "store_true")
    Parser.add_argument("--bounds", action = "store_true")
    Args = Parser.parse_args()
    if Args.download:
        Download()
    for File, Hash in Hashes.items():
        if Digest(Folder / File) != Hash:
            raise ValueError(File)
    Entries = (Folder / "en_us_train.tsv").read_text(encoding = "utf-8").splitlines()
    Ids = [Line.split("\t")[1][:-4] for Line in Entries]
    Recognize(Folder / "train", Ids, Results / "relisten-train-cuda", Hashes, OnlyTimes = Args.bounds)
