import hashlib
import json
import random
import re

from commit import Data, Files, Root, Save
from resources import Digest

Results = Root / "results"
Extra = Root / "data" / "external"
Rate = 16000


def Read(File):
    return json.loads(File.read_text(encoding = "utf-8"))


def Hash(Record):
    Text = json.dumps(Record, sort_keys = True, ensure_ascii = False).encode("utf-8")
    return hashlib.sha256(Text).hexdigest()


def Check(Folder, Config):
    Folder.mkdir(exist_ok = True, parents = True)
    File = Folder / "settings.json"
    if File.exists():
        if Read(File) != Config:
            raise ValueError(f"Другие параметры в {Folder}")
        return
    Save(File, Config)


def Normal(Text):
    return re.sub(r"\W+", "", Text.casefold())


def Rows(Split):
    Lines = (Data / f"en_us_{Split}.tsv").read_text(encoding = "utf-8").splitlines()
    English = {}
    Russian = {}
    for Line in Lines:
        Key, Name, Text = Line.split("\t")[:3]
        English[Name[:-4]] = Key, Text.strip()
    for Line in (Data / f"ru_ru_{Split}.tsv").read_text(encoding = "utf-8").splitlines():
        Key, Name, Text = Line.split("\t")[:3]
        Russian[Key] = Text
    return English, Russian


def Corpus(Split):
    if Split == "tatoeba":
        return Read(Extra / "sample.json")
    Part = Split
    if Split in ("fit", "audit"):
        Part = "train"
    English, Russian = Rows(Part)
    if Part == "train":
        Keys = sorted(set(Key for Key, Text in English.values()))
        random.Random(42).shuffle(Keys)
        Border = len(Keys) * 4 // 5
        Group = set(Keys[:Border])
        if Split == "audit":
            Group = set(Keys[Border:])
        Ids = [Id for Id, (Key, Text) in English.items() if Key in Group]
    else:
        Ids = Files(Split)
    Labels = {}
    for Id in Ids:
        Key, Source = English[Id]
        if Key in Russian:
            Labels[Id] = {"key": Key, "source": Source, "target": Russian[Key]}
        elif Split == "fit":
            Labels[Id] = {"key": Key, "source": Source, "target": ""}
    return Labels


def Audit():
    Seen = set()
    Ids = set()
    Keys = set()
    for Split in ["fit", "audit", "dev", "test", "tatoeba"]:
        Labels = Corpus(Split)
        Texts = {Normal(Row["source"]) for Row in Labels.values()}
        Numbers = {Row["key"] for Row in Labels.values()}
        if Seen.intersection(Texts) or Ids.intersection(Labels) or Keys.intersection(Numbers):
            raise ValueError(f"Повтор примера в {Split}")
        print(Split, len(Labels), len(Texts), len(Numbers), sum(bool(Row["target"]) for Row in Labels.values()))
        Seen.update(Texts)
        Ids.update(Labels)
        Keys.update(Numbers)


def Input(Split):
    if Split in ("fit", "audit"):
        Split = "train"
    return Results / f"relisten-{Split}-cuda"


def Traces(Split, Labels):
    Original = Input(Split)
    return {Id: Read(Original / f"{Id}.json") for Id in Labels}


def FilesHash(Names):
    return {Name: Digest(Root / Name) for Name in Names}


if __name__ == "__main__":
    Audit()
