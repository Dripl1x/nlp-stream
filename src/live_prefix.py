"""Кодирование уже подтверждённых слов при повторном переводе."""

import json
from functools import lru_cache
from stability import Root


@lru_cache(maxsize = 1)
def Vocabulary():
    Folder = Root / "models" / "precise"
    with (Folder / "shared_vocabulary.json").open(encoding = "utf-8-sig") as File:
        Pieces = frozenset(json.load(File))
    if "<unk>" not in Pieces:
        raise ValueError("Неизвестный словарь OPUS-MT")
    return Pieces


class PrefixTokenizer:
    def __init__(self, Processor):
        self.Processor = Processor
        self.Pieces = Vocabulary()
        self.Unknown = 0

    def encode(self, Text, out_type):
        Tokens = self.Processor.encode(Text, out_type = out_type)
        if out_type is not str:
            return Tokens
        # SentencePiece возвращает исходные символы для незнакомого фрагмента.
        # CTranslate2 возвращает <unk>, если его нет в общем словаре.
        for I, Piece in enumerate(Tokens):
            if Piece not in self.Pieces:
                Tokens[I] = "<unk>"
                self.Unknown += 1
        return Tokens

    def decode(self, Tokens):
        return self.Processor.decode(Tokens)


def Prepare(Translator):
    if not isinstance(Translator.Target, PrefixTokenizer):
        Translator.Target = PrefixTokenizer(Translator.Target)
    if getattr(Translator, "Early", None) is not None:
        Prepare(Translator.Early)


def Count(Translator):
    Total = Translator.Target.Unknown
    if getattr(Translator, "Early", None) is not None:
        Total += Count(Translator.Early)
    return Total
