import argparse
import os

from corpus import Digest, FilesHash, Hash, Read, Root, Save
from merge_adapter import Data, Folder, Variants

Fractions = {"quarter100": [0.75, 0.25], "even100": [0.50, 0.50], "quarter125": [0.9375, 0.3125]}


def Combine(Name):
    os.environ["HF_HOME"] = str(Root / ".cache" / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch
    from adapt import CheckBase, Merge, Source
    import transformers
    import ctranslate2

    torch.set_num_threads(2)
    Base = CheckBase()
    Summary = Read(Folder / "summary.json")
    Seeds = Summary["config"]["seeds"]
    Weights = dict(zip(["full", "mixed"], Fractions[Name]))
    Adapters = [(Mode, I, Folder / f"{Mode}-{Seed}.pt")
                for Mode in Weights for I, Seed in enumerate(Seeds)]
    Sources = FilesHash(["adapt.py", "merge_adapter.py", "combine.py"])
    Config = {"base": Base, "files": Sources, "weights": Weights,
              "adapters": {File.name: Digest(File) for Mode, I, File in Adapters}}
    Output = Data(Name)
    if Name == "base" or Output.parent != Variants or not Name.isalnum():
        raise ValueError(Name)
    Record = Output / "adapter.json"
    if Record.exists():
        Meta = Read(Record)
        if Meta["settings"] != Config or Digest(Output / "model.bin") != Meta["weights"]:
            raise ValueError(f"Другие веса в {Output}")
        return
    if Output.exists():
        raise ValueError("Каталог уже занят")
    Variants.mkdir(exist_ok = True, parents = True)
    Temp = Variants / (Name + "-" + Hash(Config)[:12] + ".partial")

    class Export(ctranslate2.converters.TransformersConverter):
        def load_model(self, model_class, model_name_or_path, **kwargs):
            Model = super().load_model(model_class, model_name_or_path, **kwargs).float()
            for Mode, Index, File in Adapters:
                State = torch.load(File, map_location = "cpu", weights_only = True)
                if State["base"] != Base or State["mode"] != Mode or State["seed"] != Seeds[Index]:
                    raise ValueError("Неподходящий адаптер")
                if State["epoch"] != Summary[Mode]["epochs"][Index]:
                    raise ValueError("Другая эпоха")
                Merge(Model, State["weights"], State["scale"] * Weights[Mode] / len(Seeds))
            return Model

    Converter = Export(str(Source), copy_files = ["source.spm", "target.spm"])
    Converter.convert(str(Temp), quantization = "float16", force = True)
    for File in ("config.json", "source.spm", "target.spm", "shared_vocabulary.json"):
        if Digest(Temp / File) != Digest(Data("base") / File):
            raise ValueError(f"Изменилась токенизация, {File}")
    Save(Temp / "adapter.json", {"settings": Config, "weights": Digest(Temp / "model.bin")})
    Temp.rename(Output)
    print(Name, Read(Record)["weights"], flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--models", nargs = "+", choices = list(Fractions), default = list(Fractions))
    for Name in Parser.parse_args().models:
        Combine(Name)
