import json
import os

from resources import Root, Digest


def Convert():
    Folder = Root / "models" / "precise"
    Source = Root / "models" / "zle"
    if (Folder / "model.bin").is_file() and (Folder / "source.spm").is_file() and (Folder / "target.spm").is_file():
        return
    Hashes = json.loads((Root / "resources.json").read_text(encoding = "utf-8"))
    for Name, Value in Hashes.items():
        if Name.startswith("models/zle/") and Digest(Root / Name) != Value:
            raise ValueError(f"Контрольная сумма не совпала для {Name}")
    os.environ["HF_HOME"] = str(Root / ".cache" / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    import transformers
    import ctranslate2
    Converter = ctranslate2.converters.TransformersConverter(str(Source), copy_files = ["source.spm", "target.spm"])
    Converter.convert(str(Folder), quantization = "float16")


if __name__ == "__main__":
    Convert()
