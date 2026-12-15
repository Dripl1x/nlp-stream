import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

import requests

Root = Path(__file__).resolve().parent
Folder = Root / "data" / "fleurs"
Quick = "https://huggingface.co/quickmt/quickmt-en-ru/resolve/c1d88c45631270d507ec1a5bf6da1a0813f85cc1/"
Giga = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/"
Google = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/"
Meta = "https://dl.fbaipublicfiles.com/seamless/metrics/"
Target = Root / "resources.json"


def Locations():
    Pairs = {
        "models/latency.model": "https://huggingface.co/facebook/seamless-m4t-large/resolve/main/tokenizer.model",
        "data/evaluation_data_ids.zip": Meta + "evaluation_data_ids.zip",
        "data/seamless_streaming.zip": Meta + "streaming/seamless_streaming.zip"
    }
    for Name in ["model.bin", "config.json", "source_vocabulary.json", "target_vocabulary.json",
                 "src.spm.model", "tgt.spm.model"]:
        Pairs["models/quick/" + Name] = Quick + Name
    Helsinki = "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-zle/resolve/main/"
    for Name in ["model.safetensors", "config.json", "source.spm", "target.spm", "vocab.json",
                 "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
        Pairs["models/zle/" + Name] = Helsinki + Name
    for Name in ["v4_rnnt.ckpt", "v4_rnnt_e2e_tokenizer.model", "v4_rnnt_raw_tokenizer.model"]:
        Pairs["models/speech/" + Name] = Giga + Name
    for Split in ["dev", "test"]:
        Pairs[f"data/fleurs/en_us_{Split}.tar.gz"] = Google + f"en_us/audio/{Split}.tar.gz"
        for Language in ["en_us", "ru_ru"]:
            Pairs[f"data/fleurs/{Language}_{Split}.tsv"] = Google + f"{Language}/{Split}.tsv"
    Pairs["data/fleurs/en_us_train.tsv"] = Google + "en_us/train.tsv"
    return Pairs


def Digest(File):
    with File.open("rb") as Input:
        return hashlib.file_digest(Input, "sha256").hexdigest()


def Fetch(Name, Url, Hash):
    File = Root / Name
    if File.exists():
        if Digest(File) != Hash:
            raise ValueError(f"Контрольная сумма не совпала для {Name}")
        return
    File.parent.mkdir(exist_ok = True, parents = True)
    Temp = File.with_name(File.name + ".part")
    with requests.get(Url, stream = True, timeout = 90) as Response:
        Response.raise_for_status()
        with Temp.open("wb") as Output:
            for Piece in Response.iter_content(1024 * 1024):
                Output.write(Piece)
    if Digest(Temp) != Hash:
        raise ValueError(f"Контрольная сумма не совпала для {Name}")
    Temp.replace(File)


def Extract(Split):
    ListFile = Folder / f"en_us_{Split}.tsv"
    Names = {Line.split("\t")[1] for Line in ListFile.read_text(encoding = "utf-8").splitlines()}
    Audio = Folder / Split
    Audio.mkdir(exist_ok = True)
    Todo = Names.difference(File.name for File in Audio.glob("*.wav"))
    if Todo:
        with tarfile.open(Folder / f"en_us_{Split}.tar.gz", "r:gz") as Archive:
            for Entry in Archive:
                Name = Path(Entry.name).name
                if Entry.isfile() and Name in Todo:
                    File = Audio / Name
                    Temp = File.with_suffix(".part")
                    with Archive.extractfile(Entry) as Source, Temp.open("wb") as Output:
                        shutil.copyfileobj(Source, Output)
                    Temp.replace(File)
                    Todo.remove(Name)
    if Todo:
        raise ValueError(f"Отсутствуют записи, всего {len(Todo)}")
    print(Split, len(Names))


def Convert():
    Folder = Root / "models" / "large"
    if (Folder / "model.bin").exists():
        return
    os.environ["HF_HOME"] = str(Root / ".cache" / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    import transformers
    import ctranslate2
    Source = Root / "models" / "zle"
    Converter = ctranslate2.converters.TransformersConverter(str(Source), copy_files = ["source.spm", "target.spm"])
    Converter.convert(str(Folder), quantization = "int8")


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--check", action = "store_true")
    Subset = Parser.add_mutually_exclusive_group()
    Subset.add_argument("--scores", action = "store_true", help = "Файлы для проверки метрик")
    Subset.add_argument("--translation", action = "store_true", help = "Перевод по готовым расшифровкам FLEURS")
    Args = Parser.parse_args()
    Hashes = json.loads(Target.read_text(encoding = "utf-8"))
    Pairs = Locations()
    if Args.scores or Args.translation:
        Pairs = {Name: Link for Name, Link in Pairs.items()
                 if Name.endswith((".tsv", ".zip", "latency.model")) or
                 Args.translation and (Name == "models/quick/src.spm.model" or Name.startswith("models/zle/"))}
    for Index, (Name, Url) in enumerate(Pairs.items()):
        if Args.check and not (Root / Name).exists():
            raise FileNotFoundError(Name)
        Fetch(Name, Url, Hashes[Name])
        print(f"{Index + 1}/{len(Pairs)}   {Name}", flush = True)
    if Args.scores or Args.translation:
        return
    if not Args.check:
        Convert()
    for Split in ["dev", "test"]:
        if Args.check:
            Rows = (Folder / f"en_us_{Split}.tsv").read_text(encoding = "utf-8").splitlines()
            for Row in Rows:
                if not (Folder / Split / Row.split("\t")[1]).is_file():
                    raise FileNotFoundError(Row.split("\t")[1])
        else:
            Extract(Split)


if __name__ == "__main__":
    Main()
