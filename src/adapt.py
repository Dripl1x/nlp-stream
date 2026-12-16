"""Train low-rank updates or export the supplied OPUS-MT checkpoints."""

import argparse
import gzip
import hashlib
import json
import math
import random
from pathlib import Path

import sentencepiece
import torch
from torch import nn

from stability import Read, Root

Adapters = Root / "training" / "prefix"
Parts = ["q_proj", "v_proj", "out_proj"]
Files = {
    "model.safetensors": "e68caa9a233c177a3489257b69c18cece6da97767ab2581918ce3fc3c3899416",
    "config.json": "962d235879c9def4cfdf140be81436d4fb9da25271dd69079df2c90b459f1332",
    "source.spm": "3612abfe04bf08344ba91115f0e15e228a7a15a621ea856bfd548097dbaeb43c",
    "target.spm": "22940e744b3a9fd166a04880938fb61f7dfa8ba4b5d2d3f6371a6c4ba8f3b019",
    "vocab.json": "41dbdff4a0b5a6ab125715c3342c5ce6516e93ffd49608813240403f036c5efb",
}


def Digest(File):
    with File.open("rb") as Stream:
        return hashlib.file_digest(Stream, "sha256").hexdigest()


def BaseModel():
    from huggingface_hub import snapshot_download
    Names = [*Files, "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]
    return Path(snapshot_download("Helsinki-NLP/opus-mt-tc-big-en-zle", allow_patterns=Names))


def CheckBase(Source):
    for Name, Expected in Files.items():
        if Digest(Source / Name) != Expected:
            raise ValueError(f"Unexpected OPUS-MT file: {Name}")
    return Files["model.safetensors"]


class Vocabulary:
    def __init__(self, Source):
        self.Vocab = Read(Source / "vocab.json")
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Source / "source.spm"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Source / "target.spm"))
        self.Pad = self.Vocab["<pad>"]
        self.End = self.Vocab["</s>"]
        self.Unknown = self.Vocab["<unk>"]
        self.Language = self.Vocab[">>rus<<"]

    def Encode(self, Text, Target, Partial = False):
        X = [self.Language]
        X.extend(self.Vocab.get(Piece, self.Unknown) for Piece in self.Source.encode(Text, out_type = str))
        X.append(self.End)
        Y = [self.Vocab.get(Piece, self.Unknown) for Piece in self.Target.encode(Target, out_type = str)]
        if not Partial:
            Y.append(self.End)
        return X, Y

    def Batch(self, Rows, Device):
        Size = len(Rows)
        MaxX = max(len(X) for X, Y in Rows)
        MaxY = max(len(Y) for X, Y in Rows)
        Sources = torch.full((Size, MaxX), self.Pad, dtype = torch.long)
        Targets = torch.full((Size, MaxY), -100, dtype = torch.long)
        for I, (X, Y) in enumerate(Rows):
            Sources[I, :len(X)] = torch.tensor(X)
            Targets[I, :len(Y)] = torch.tensor(Y)
        return Sources.to(Device), Targets.to(Device)


def ReadPairs(Split):
    with gzip.open(Root / "data" / "prefixes.jsonl.gz", "rt", encoding="utf-8") as File:
        for Line in File:
            Row = json.loads(Line)
            if Row["split"] == Split:
                yield Row


def Pairs(Split, Tokens):
    Full = []
    Partial = []
    Clean = set()
    for Row in ReadPairs(Split):
        Text = Row["recognized"]
        if Row["target"]:
            Full.append(Tokens.Encode(Text, Row["target"]))
            Source = Row["source"]
            if Split == "fit" and Source not in Clean and Source != Text:
                Full.append(Tokens.Encode(Source, Row["target"]))
                Clean.add(Source)
        Examples = []
        Last = ""
        for Heard, Stable in Row["cuts"]:
            if not Stable or Stable == Last or Heard == Text:
                continue
            if len(Heard.split()) < 2:
                continue
            X, Y = Tokens.Encode(Heard, Stable, Partial = True)
            if Y and Tokens.Unknown not in Y and len(Y) <= 2 * len(X) + 4:
                Examples.append((X, Y))
                Last = Stable
        if Examples:
            Partial.append(Examples)
    return Full, Partial


def Length(Pair):
    return max(len(Pair[0]), len(Pair[1]))


def Batches(Full, Partial, Seed, Size, Mixed):
    Generator = random.Random(Seed)
    Data = list(Full)
    Generator.shuffle(Data)
    Data.sort(key = Length)
    Second = []
    if Mixed:
        if not Partial:
            raise ValueError("Missing partial sentences")
        while len(Second) < len(Data):
            Pool = list(Partial)
            Generator.shuffle(Pool)
            for Choices in Pool:
                Second.append(Generator.choice(Choices))
                if len(Second) == len(Data):
                    break
        Second.sort(key = Length)
    Batches = []
    for I in range(0, len(Data), Size):
        Batches.append((Data[I:I + Size], Second[I:I + Size]))
    Generator = random.Random(Seed + 4096)
    Generator.shuffle(Batches)
    return Batches


class LowRank(nn.Module):
    def __init__(self, Base, Rank, Scale):
        super().__init__()
        self.Base = Base
        self.Down = nn.Linear(Base.in_features, Rank, bias = False)
        self.Up = nn.Linear(Rank, Base.out_features, bias = False)
        self.Scale = Scale
        nn.init.kaiming_uniform_(self.Down.weight, a = math.sqrt(5))
        nn.init.zeros_(self.Up.weight)

    def forward(self, X):
        return self.Base(X) + self.Scale * self.Up(self.Down(X))


def Marian(Source):
    from transformers import MarianMTModel
    return MarianMTModel.from_pretrained(str(Source), local_files_only = True, dtype = torch.float32,
                                         attn_implementation = "eager")


def Attach(Model, Rank, Scale):
    Model.requires_grad_(False)
    for Name, Child in list(Model.named_modules()):
        Parent, Dot, Short = Name.rpartition(".")
        if Short in Parts and isinstance(Child, nn.Linear):
            Layer = LowRank(Child, Rank, Scale)
            setattr(Model.get_submodule(Parent), Short, Layer)
    return Model


def Weights(Model):
    return {Name: Value.detach().cpu().contiguous() for Name, Value in Model.named_parameters() if Value.requires_grad}


def Restore(Model, Saved):
    Parameters = {Name: Value for Name, Value in Model.named_parameters() if Value.requires_grad}
    if set(Parameters) != set(Saved):
        raise ValueError("Adapter layer names differ")
    with torch.no_grad():
        for Name, Value in Parameters.items():
            Value.copy_(Saved[Name])


def Merge(Model, Weights, Scale):
    Loaded = set()
    with torch.no_grad():
        for Name, Layer in Model.named_modules():
            A = Name + ".Down.weight"
            B = Name + ".Up.weight"
            if A not in Weights:
                continue
            Layer.weight.addmm_(Weights[B].float(), Weights[A].float(), alpha = Scale)
            Loaded.update([A, B])
    if set(Weights) != Loaded or not Loaded:
        raise ValueError("Unmatched adapter layers")
    return Model


def Objective(Model, X, Y):
    Start = Model.config.decoder_start_token_id
    Pad = Model.config.pad_token_id
    Decoder = torch.full_like(Y, Start)
    Decoder[:, 1:] = Y[:, :-1].clamp(min = 0)
    Decoder[:, 1:].masked_fill_(Y[:, :-1] == -100, Pad)
    Output = Model.model(input_ids = X, attention_mask = X.ne(Pad), decoder_input_ids = Decoder,
                         use_cache = False, return_dict = True)
    Active = Y != -100
    Logits = Model.lm_head(Output.last_hidden_state[Active])
    Logits = Logits + Model.final_logits_bias.to(Logits.dtype)
    return nn.functional.cross_entropy(Logits.float(), Y[Active])


def Convert(Source, Mode, Destination):
    import ctranslate2
    from safetensors.torch import load_file

    Weights = load_file(Root / "models" / "adapters.safetensors", device="cpu")
    Seeds = (42, 71, 103)

    class Export(ctranslate2.converters.TransformersConverter):
        def load_model(self, model_class, model_name_or_path, **kwargs):
            Model = super().load_model(model_class, model_name_or_path, **kwargs).float()
            # Average the three weight updates, not the low-rank factors.
            for Seed in Seeds:
                Prefix = f"{Mode}.{Seed}."
                State = {K[len(Prefix):]: V for K, V in Weights.items() if K.startswith(Prefix)}
                Merge(Model, State, 2.0 / len(Seeds))
            return Model

    Converter = Export(str(Source), copy_files=["source.spm", "target.spm"])
    Converter.convert(str(Destination / Mode), quantization="float16")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--base", type=Path, help="local OPUS-MT model directory")
    Parser.add_argument("--output", type=Path, default=Root / "models" / "cache")
    Args = Parser.parse_args()
    Source = Args.base or BaseModel()
    CheckBase(Source)
    Args.output.mkdir(parents=True, exist_ok=True)
    for Mode in ("full", "mixed"):
        Convert(Source, Mode, Args.output)
