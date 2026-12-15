import math
import os
import random

import sentencepiece
import torch
from torch import nn

from corpus import Corpus, Digest, Read, Root
from real_examples import Load

os.environ["HF_HOME"] = str(Root / ".cache" / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"
Source = Root / "models" / "zle"
Adapters = Root / "models" / "prefix"
Frozen = ["model.safetensors", "config.json", "source.spm", "target.spm", "vocab.json"]
Parts = ["q_proj", "v_proj", "out_proj"]


def CheckBase():
    Hashes = Read(Root / "resources.json")
    for Name in Frozen:
        if Digest(Source / Name) != Hashes["models/zle/" + Name]:
            raise ValueError(f"Изменилась модель перевода, {Name}")
    return Hashes["models/zle/model.safetensors"]


class Vocabulary:
    def __init__(self):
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


def Pairs(Split, Tokens):
    Labels = Corpus(Split)
    Histories = Load(Split)
    Full = []
    Partial = []
    Clean = set()
    for Id, Record in Histories.items():
        Row = Labels[Id]
        Text = Record["recognized"]
        if Row["target"]:
            Full.append(Tokens.Encode(Text, Row["target"]))
            Source = Row["source"]
            if Split == "fit" and Source not in Clean and Source != Text:
                Full.append(Tokens.Encode(Source, Row["target"]))
                Clean.add(Source)
        Examples = []
        Last = ""
        for Moment, Heard, Stable, Prefix, Line in Record["cuts"]:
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
            raise ValueError("Нет незаконченных предложений")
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


def Marian():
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
        raise ValueError("Разные слои адаптера")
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
        raise ValueError("Не все слои удалось объединить")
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
