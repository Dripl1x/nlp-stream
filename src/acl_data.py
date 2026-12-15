import argparse
import hashlib
import html
import io
import json
import wave
import re
import struct
import time
import zipfile
import zlib

import requests

from resources import Digest, Root

Url = "https://aclanthology.org/attachments/2023.iwslt-1.2.dataset.zip"
Size = 948169976
Offset = 947879867
Directory = "52dc36ad8f3589513e8bad94856d5cf6a2fe6a91b206b24e5e09f54c58d7b238"
Checks = {"ru": "1f475fba060ae48635fdd394ef32482af3e2bfafad4779a65c216c6473d35ca2",
          "en": "f6888a6c3308450404e6f81294bd24d4fe02a9f43a851e5c8ac22dadda65a590"}
Folder = Root / "data" / "acl6060"
Base = "2/acl_6060/eval/"
Ids = ["2022.acl-long." + Number for Number in ("410", "468", "567", "597", "111")]


TermHashes = {"ru": "ca3fad769c67753175bbdb6e9e964fa5abad15f0699d1ec2ce322a62051ae845",
              "en": "a67ebd5e3330af7ef167534584c2dbb7853b3a3762840bb99a8efd7fad87c98e"}


def Terms(Language):
    Path = Folder / f"terms-{Language}.txt"
    if Digest(Path) != TermHashes[Language]:
        raise ValueError(Path)
    Lines = Path.read_bytes().decode("utf-8-sig").splitlines()
    if len(Lines) != 416:
        raise ValueError(len(Lines))
    Output = {}
    for Name, Records in Transcripts(Language).items():
        Values = []
        for I, Text in Records:
            Line = Lines[I - 1]
            Marked = re.findall(r"(\w*)\[([^\[\]]+)\](\w*)", Line)
            Values.extend(Left + Term + Right for Left, Term, Right in Marked)
        Output[Name] = Values
    return Output


def Range(Session, Left, Right):
    Headers = {"Range": f"bytes={Left}-{Right}", "Accept-Encoding": "identity"}
    for I in range(5):
        try:
            with Session.get(Url, headers = Headers, stream = True, timeout = (9, 40)) as Reply:
                Reply.raise_for_status()
                if Reply.status_code != 206 or Reply.headers.get("Content-Range") != f"bytes {Left}-{Right}/{Size}":
                    raise ValueError("Для загрузки требуется поддержка Range")
                Data = Reply.content
                if len(Data) == Right - Left + 1:
                    return Data
        except requests.RequestException:
            if I == 4:
                raise
            time.sleep(I + 1)
    raise ValueError("Неполная загрузка")


def Catalog(Session):
    Path = Folder / "directory.dat"
    if not Path.exists():
        Data = Range(Session, Offset, Size - 1)
        if hashlib.sha256(Data).hexdigest() != Directory:
            raise ValueError("Изменился архив ACL")
        with Path.open("xb") as File:
            File.write(Data)
    if Digest(Path) != Directory:
        raise ValueError("Контрольная сумма оглавления")
    with zipfile.ZipFile(io.BytesIO(Path.read_bytes())) as Archive:
        return {Item.filename: Item for Item in Archive.infolist() if Item.filename.startswith(Base)}


def Extract(Item, Data, Left):
    Start = Offset + Item.header_offset - Left
    Tag, Version, Flags, Method, T, D, Crc, Length, Raw, A, B = struct.unpack_from("<4s5H3L2H", Data, Start)
    if Tag != b"PK\x03\x04" or Method != zipfile.ZIP_DEFLATED or Method != Item.compress_type or Flags & 1:
        raise ValueError(Item.filename)
    if Data[Start + 30:Start + 30 + A].decode("utf-8") != Item.filename:
        raise ValueError("Неверное имя записи")
    First = Start + 30 + A + B
    Content = zlib.decompress(Data[First:First + Item.compress_size], -15)
    Verify(Item, Content)
    return Content


def Verify(Item, Content):
    if zlib.crc32(Content) != Item.CRC or len(Content) != Item.file_size:
        raise ValueError(f"Контрольная сумма {Item.filename}")


def Download(Session, Item, Path):
    if Path.is_file():
        Verify(Item, Path.read_bytes())
        return
    Left = Offset + Item.header_offset
    End = Left + Item.compress_size + 512
    Chunk = 4194304
    Pieces = []
    for I in range(Left, End, Chunk):
        Pieces.append(Range(Session, I, min(End, I + Chunk) - 1))
    Data = Extract(Item, b"".join(Pieces), Left)
    with Path.open("xb") as File:
        File.write(Data)


def Transcripts(Language):
    Path = Folder / (Language + ".xml")
    if Digest(Path) != Checks[Language]:
        raise ValueError(Path)
    Document = Path.read_text(encoding = "utf-8-sig")
    Talks = {}
    for Name, Block in re.findall(r'<doc docid="([^"]+)"[^>]*>(.*?)</doc>', Document, re.S):
        Lines = re.findall(r'<seg id="(\d+)">(.*?)</seg>', Block, re.S)
        Talks[Name] = [(int(I), html.unescape(Text).strip()) for I, Text in Lines]
    if list(Talks) != Ids or sum(map(len, Talks.values())) != 416:
        raise ValueError("Разметка ACL")
    return Talks


def References():
    English = Transcripts("en")
    Russian = Transcripts("ru")
    for Name in Ids:
        if [I for I, Text in English[Name]] != [I for I, Text in Russian[Name]]:
            raise ValueError(Name)
    return English, Russian


def Prepare(Audio = False):
    Folder.mkdir(exist_ok = True, parents = True)
    with requests.Session() as Session:
        Items = Catalog(Session)
        for Lang in Checks:
            Name = Base + f"text/xml/ACL.6060.eval.en-xx.{Lang}.xml"
            Download(Session, Items[Name], Folder / f"{Lang}.xml")
            TermsFile = Base + f"text/tagged_terminology/ACL.6060.eval.tagged.en-xx.{Lang}.txt"
            Download(Session, Items[TermsFile], Folder / f"terms-{Lang}.txt")
            Terms(Lang)
        English, Russian = References()
        if not Audio:
            return
        Start = time.monotonic()
        for I, Name in enumerate(Ids, 1):
            Download(Session, Items[Base + "full_wavs/" + Name + ".wav"], Folder / (Name + ".wav"))
            Duration = time.monotonic() - Start
            print(f"{I}/5   {I / 5:.1%}   {I / Duration:.2f} зап./с   Осталось {Duration * (5 - I) / I:.0f} c", flush = True)


def Samples(Reader):
    if (Reader.getnchannels(), Reader.getframerate(), Reader.getsampwidth()) != (1, 16000, 2):
        raise ValueError("Ожидался монофонический звук с частотой 16 кГц")
    return Reader.readframes(Reader.getnframes())


def Mark(File, Key, Voice, Short):
    First = Voice.find(Short)
    if First < 0 or First % 2 or Voice.find(Short, First + 1) >= 0:
        raise ValueError(f"{File}, {Key}, позиция фрагмента {First}")
    return [Key, First // 2, (First + len(Short)) // 2, hashlib.sha256(Short).hexdigest()]


def Markers():
    Path = Folder / "segments.json"
    if Path.exists():
        VerifyAudio()
        return
    English, Russian = References()
    Marks = {}
    with requests.Session() as Session:
        Items = Catalog(Session)
        Gold = {I: Items[Base + f"segmented_wavs/gold/sent_{I}.wav"] for I in range(1, 417)}
        Left = min(Offset + Item.header_offset for Item in Gold.values())
        Last = max(Offset + Item.header_offset + Item.compress_size + 512 for Item in Gold.values())
        Step = 4194304
        Parts = []
        Start = time.monotonic()
        for I in range(Left, Last, Step):
            Parts.append(Range(Session, I, min(Last, I + Step) - 1))
            Seconds = time.monotonic() - Start
            Bytes = sum(map(len, Parts))
            Total = Last - Left
            print(f"{Bytes}/{Total}   {Bytes / Total:.1%}   {Bytes / Seconds / 1e6:.2f} МБ/с   Осталось {Seconds * (Total - Bytes) / Bytes:.0f} c", flush = True)
        Raw = b"".join(Parts)
        for Name in Ids:
            Record = Folder / (Name + ".wav")
            with wave.open(str(Record), "rb") as Reader:
                Voice = Samples(Reader)
            Segments = []
            for I, Text in English[Name]:
                Data = Extract(Gold[I], Raw, Left)
                with wave.open(io.BytesIO(Data), "rb") as Reader:
                    Short = Samples(Reader)
                Segments.append(Mark(Name, I, Voice, Short))
            Marks[Name] = {"size": len(Voice) // 2, "audio": Digest(Record), "segments": Segments}
    with Path.open("x", encoding = "utf-8") as Output:
        json.dump(Marks, Output, indent = 2)
    VerifyAudio()


def VerifyAudio():
    English, Russian = References()
    Marks = json.loads((Folder / "segments.json").read_text(encoding = "utf-8"))
    for Name in Ids:
        Record = Folder / (Name + ".wav")
        if Digest(Record) != Marks[Name]["audio"]:
            raise ValueError(Name)
        with wave.open(str(Record), "rb") as Reader:
            Voice = Samples(Reader)
        if len(Voice) != 2 * Marks[Name]["size"]:
            raise ValueError(Name)
        Segments = Marks[Name]["segments"]
        if [I for I, Text in English[Name]] != [Row[0] for Row in Segments]:
            raise ValueError(Name)
        for I, Begin, End, Code in Segments:
            if hashlib.sha256(Voice[2 * Begin:2 * End]).hexdigest() != Code:
                raise ValueError(f"{Name}, {I}")
        print(Name, len(Segments), round(len(Voice) / 32000, 3), flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--audio", action = "store_true")
    Parser.add_argument("--marks", action = "store_true")
    Args = Parser.parse_args()
    Prepare(Args.audio or Args.marks)
    if Args.marks:
        Markers()
    English, Russian = References()
    for Name in Ids:
        print(Name, len(English[Name]), English[Name][0][0], English[Name][-1][0])
