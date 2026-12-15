import argparse
import bz2
import csv
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import requests

from corpus import Audit, Digest, Extra, Hash, Normal, Read, Results, Rows, Save

Tatoeba = "https://downloads.tatoeba.org/"
Archive = Tatoeba + "audio/tatoeba_audio_eng.zip"
Ted = "https://huggingface.co/datasets/enimai/MuST-C-ru/resolve/53997f64314d8360a2b2d23b7445ba47d4c66b9a/test.csv"
Blocks = {
    "head.bin": (0, 140000000, "abc5e89ac53f6b2d9253a35f920c14f630eb7d515f037fd138894279ac63a5be"),
    "tail.bin": (4079400000, 1050086, "6e50ffb804756c4cbe2c64e3b1235caf310415501b52c67e9c633f7a97664422"),
    "meta.bin": (4080450086, 3679433, "88299522f97066ccfbe193863deda76ec548c76d39a86310862e0f815f2e46b2"),
    "index.bin": (4084129519, 32342463, "abf95771e9feffc6b1574b304c0d28cb8e205ff73b354a156abca29c06cb6abb")
}
Tables = {
    "eng_sentences_detailed": "e6e5569bfd078aed816ad7670333e4241b59373014a39783a347d232e7b4d7f3",
    "rus_sentences_detailed": "181b90d39926bc991fb90c8cb616e09fb6f8d0157e5190d653752af0e59515e2",
    "eng-rus_links": "35c94900e7b2f01fae4a8d9dac9e6a7f5e85ad61f78df9a4150f34468fe84dee"
}
TedHash = "bcd6f670e7707dc8e1e9dc8f87bb7f37563abc81ef38d368af1f73aff102668f"
Manifest = Extra / "sample.json"


class Parts(io.RawIOBase):
    def __init__(self):
        self.Position = 0

    def tell(self):
        return self.Position

    def seekable(self):
        return True

    def seek(self, Offset, Whence = 0):
        if Whence == 1:
            Offset += self.Position
        if Whence == 2:
            Offset += 4116471982
        if Offset < 0:
            raise OSError("Неверное смещение в архиве")
        self.Position = Offset
        return Offset

    def read(self, Size = -1):
        if Size < 0:
            Size = 4116471982 - self.Position
        Data = bytearray()
        for Name, (Start, Length, Expected) in Blocks.items():
            Offset = self.Position - Start
            if 0 <= Offset < Length and Size > 0:
                Count = min(Length - Offset, Size)
                with (Extra / Name).open("rb") as File:
                    File.seek(Offset)
                    Data.extend(File.read(Count))
                Size -= Count
                self.Position += Count
        if Size > 0 and self.Position < 4116471982:
            raise OSError("Нужная запись вне выбранных частей архива")
        return bytes(Data)


def Get(Name, Url, Expected, Headers = None):
    File = Extra / Name
    if not File.exists():
        Temp = Extra / (Name + ".part")
        with requests.get(Url, headers = Headers, stream = True, timeout = 90) as Response:
            Response.raise_for_status()
            if Headers and Response.status_code != 206:
                raise ValueError("Сервер не поддерживает чтение части архива")
            with Temp.open("wb") as Output:
                for Part in Response.iter_content(2 ** 20):
                    Output.write(Part)
        if Digest(Temp) != Expected:
            raise ValueError(Name)
        Temp.replace(File)
    if Digest(File) != Expected:
        raise ValueError(Name)


def Table(Name):
    File = Extra / (Name + ".tsv.bz2")
    if Digest(File) != Tables[Name]:
        raise ValueError("Для отбора нужны выгрузки Tatoeba от 12.12.2026")
    with bz2.open(File, "rt", encoding = "utf-8") as Source:
        for Line in Source:
            yield Line.rstrip("\n").split("\t")


def Select(Stream):
    Seen = set()
    for Split in ["train", "dev", "test"]:
        English, Russian = Rows(Split)
        Seen.update(Normal(Text) for Key, Text in English.values())
    Available = set()
    for Item in Stream.infolist():
        if not Item.filename.endswith(".mp3"):
            continue
        if Item.header_offset + Item.compress_size + 512 <= Blocks["head.bin"][1]:
            Available.add(Path(Item.filename).stem)
        if Item.header_offset >= Blocks["tail.bin"][0]:
            Available.add(Path(Item.filename).stem)
    Text = Stream.read("tatoeba_audio_eng/sentences_with_audio.csv").decode("utf-8")
    Source = {}
    for Line in Text.splitlines()[1:]:
        Id, Speaker, Sentence = Line.split("\t", 2)
        if Id in Available and 6 <= len(Sentence.split()) <= 32 and Normal(Sentence) not in Seen:
            Source[Id] = (Speaker, Sentence)
    Targets = {}
    for En, Ru in Table("eng-rus_links"):
        if En in Source:
            Targets.setdefault(En, []).append(Ru)
    Authors = {}
    for Row in Table("eng_sentences_detailed"):
        Id = Row[0]
        if Id in Targets and Row[2] == Source[Id][1]:
            Authors[Id] = Row[3]
    Required = set()
    for Id in Authors:
        Required.update(Targets[Id])
    Russian = {}
    for Row in Table("rus_sentences_detailed"):
        if Row[0] in Required and re.search("[А-Яа-яЁё]", Row[2]):
            Russian[Row[0]] = Row[2], Row[3]
    Candidates = []
    for Id in Authors:
        Person, En = Source[Id]
        if Person == "CK" and len(En.split()) < 8:
            continue
        Candidates.append((Person == "CK", Hash(["tatoeba-2026", Id]), Id))
    Out = {}
    for Frequent, Order, Id in sorted(Candidates):
        Person, En = Source[Id]
        if Normal(En) in Seen:
            continue
        Answers = []
        for Number in sorted(set(Targets[Id]), key = int):
            if Number in Russian:
                Ru, Writer = Russian[Number]
                Answers.append({"id": Number, "text": Ru, "author": Writer})
        if not Answers:
            continue
        Out[Id] = {"key": "en-" + Id, "source": En, "author": Authors[Id], "speaker": Person,
                   "target": Answers[0]["text"], "references": Answers}
        Seen.add(Normal(En))
        if len(Out) == 512:
            break
    if len(Out) != 512:
        raise ValueError(len(Out))
    return Out


def Prepare():
    Extra.mkdir(exist_ok = True, parents = True)
    for Name, (Start, Size, Expected) in Blocks.items():
        Get(Name, Archive, Expected, {"Range": f"bytes={Start}-{Start + Size - 1}"})
    Target = Extra / "audio"
    Target.mkdir(exist_ok = True)
    with zipfile.ZipFile(Parts()) as Stream:
        if not Manifest.exists():
            Save(Manifest, Select(Stream))
        Labels = Read(Manifest)
        for Id, Row in Labels.items():
            Audio = Stream.read(f"tatoeba_audio_eng/audio/{Row['speaker']}/{Id}.mp3")
            File = Target / f"{Id}.mp3"
            if File.is_file() and File.read_bytes() != Audio:
                raise ValueError(Id)
            if not File.exists():
                File.write_bytes(Audio)
        for Name in ["LICENSE.txt", "README.txt"]:
            File = Extra / Name
            if not File.is_file():
                File.write_bytes(Stream.read(f"tatoeba_audio_eng/{Name}"))
    print(Hash(Labels), Counter(Row["speaker"] for Row in Labels.values()))
    print("Число русских переводов", sum(len(Row["references"]) for Row in Labels.values()))
    Audit()


def TedRows():
    Get("ted.csv", Ted, TedHash)
    Seen = set()
    for Split in ["train", "dev", "test"]:
        English, Russian = Rows(Split)
        Seen.update(Normal(Text) for Key, Text in English.values())
    with (Extra / "ted.csv").open("r", encoding = "utf-8-sig", newline = "") as File:
        return [Line for Line in csv.DictReader(File) if Line["en"] and Line["ru"] and Normal(Line["en"]) not in Seen]


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--recognize", action = "store_true")
    Args = Parser.parse_args()
    Prepare()
    print("MuST-C", len(TedRows()), flush = True)
    if Args.recognize:
        from asr_corpus import Recognize
        Recognize(Extra / "audio", list(Read(Manifest)), Results / "relisten-tatoeba-cuda",
                  {"manifest": Digest(Manifest), "archive": Hash(Blocks)}, Suffix = ".mp3")
