"""Replay the English-to-Russian Hikari baseline on the FLEURS test recordings."""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile
import torch
from safetensors.torch import load_file
from silero_vad import load_silero_vad
from tokenizers import Tokenizer
from transformers.modeling_utils import no_init_weights

from evaluate import Rate, Read

# Hikari medium, revision b59fda0d59f4d8c211687dee08748b31b3d2c411.
Weights = {
    "config.json": "17c9411fca7830b2cdd7331fd2792c6292ffb6fba444b2f4231f608efb97dbe9",
    "model.safetensors": "77e0f8b87e6a32368c357005123f879cc6124a32ec4e6f54fac215b9b899b5e6",
    "tokenizer.json": "49a1af9d9c430c5f015309d681f5ddb208edae3b5619870a07a63492c7a7f700",
}
# sbintuitions/hikari, commit ea1766e1cb7bafd59198c1df91d2fa0ae8e22a95, src/hikari/models.
Source = {
    "configuration_hikari.py": "a9c97869b425ebf2fa91ea93fc3b7f0e6d45d9c7c138c557d0e78521bd596829",
    "modeling_hikari.py": "8d5f17e54b6d3384546b817b409b3bb39098ef1f31f33a65516b1fbe18605574",
    "hikari_model.py": "12e005b80d3ad39459678f25b8d68bf3a0e80809333c117c1a733f61e07b4ca5",
}
Step = 1280
Context = 337
Flush = 64
Wait = 93
Russian = [50258, 50263, 50358, 50363]


def Load(Code, Folder):
    for Name, Digest in Weights.items():
        with (Folder / Name).open("rb") as File:
            if hashlib.file_digest(File, "sha256").hexdigest() != Digest:
                raise ValueError(f"Different Hikari weights: {Name}")
    with tempfile.TemporaryDirectory() as Temp:
        Package = Path(Temp) / "hikari_reference"
        Package.mkdir()
        (Package / "__init__.py").touch()
        for Name, Digest in Source.items():
            Text = (Code / Name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(Text).hexdigest() != Digest:
                raise ValueError(f"Different Hikari source: {Name}")
            # Only imports change for Transformers 4.57.6. Leave the checkout intact.
            if Name == "modeling_hikari.py":
                Text = Text.replace(b"from termcolor import cprint", b"def cprint(*args, **kwargs):\n    print(*args)")
                Text = Text.replace(b"from transformers import initialization as init", b"from torch.nn import init")
            (Package / Name).write_bytes(Text)
        sys.path.insert(0, Temp)
        try:
            from hikari_reference.configuration_hikari import HikariConfig
            from hikari_reference.hikari_model import HikariForConditionalGeneration
        finally:
            sys.path.pop(0)
    Config = HikariConfig.from_pretrained(Folder, local_files_only=True)
    Config._attn_implementation = "sdpa"
    Config.use_cache = False
    with torch.device("meta"), no_init_weights():
        Model = HikariForConditionalGeneration(Config)
    Items = load_file(str(Folder / "model.safetensors"), device="cpu")
    State = {K: V.to(device="cuda", dtype=torch.float16) for K, V in Items.items()}
    State["proj_out.weight"] = State["model.decoder.embed_tokens.weight"]
    Model.load_state_dict(State, strict=True, assign=True)
    Model._effective_window = Config.max_target_positions
    return Model.eval()


def MelBank():
    # 80 area-normalized Slaney filters for a 400-point transform at 16 kHz.
    Frequencies = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 82)
    Hz = Frequencies * (200 / 3)
    Mask = Frequencies >= 15
    Hz[Mask] = 1000 * np.exp(np.log(6.4) * (Frequencies[Mask] - 15) / 27)
    Offset = Hz[:, None] - np.fft.rfftfreq(400, 1 / Rate)
    Gap = np.diff(Hz)[:, None]
    Filters = np.maximum(0, np.minimum(-Offset[:-2] / Gap[:-1], Offset[2:] / Gap[1:])).astype(np.float32)
    Filters *= (2 / (Hz[2:] - Hz[:-2]))[:, None]
    return torch.from_numpy(Filters)


Bank = MelBank()
Window = torch.hann_window(400)


def Features(Wave):
    Spectrum = torch.stft(Wave, 400, 160, window=Window, return_complex=True)
    Mel = Bank @ Spectrum[..., :-1].abs().square()
    Log = Mel.clamp_min(1e-10).log10()
    return (torch.maximum(Log, Log.amax() - 8) + 4) / 4


def Samples(Audio, Row):
    Size = Row["samples"]
    File = Audio / (Row["id"] + ".wav")
    Signal, Frequency = soundfile.read(File, start=Row["start"], frames=Size, dtype="float32")
    if Signal.shape != (Size,) or Frequency != Rate:
        raise ValueError(f"Expected a mono 16 kHz recording: {File.name}")
    # Reproduce the 16-bit PCM conversion used for both systems.
    Wave = np.clip(np.rint(Signal * 32768), -32768, 32767).astype("<i2").astype(np.float32) / 32768
    Level = 10 * np.log10(np.mean(Wave.astype(np.float64) ** 2))
    if abs(Level - Row["rms_dbfs"]) > 1e-5:
        raise ValueError(f"Unexpected audio level: {File.name}")
    return Wave


class Hikari:
    def __init__(self, Code, Folder):
        self.Net = Load(Code, Folder)
        self.Voice = load_silero_vad()
        self.Tokenizer = Tokenizer.from_file(str(Folder / "tokenizer.json"))
        self.Audio = torch.zeros(1, 80, 3000, device="cuda", dtype=torch.float16)
        self.Ids = torch.zeros(1, 375, device="cuda", dtype=torch.long)
        self.Positions = torch.arange(375, device="cuda").unsqueeze(0)
        self.Index = torch.tensor([3], device="cuda")
        self.Graph = torch.cuda.CUDAGraph()
        Stream = torch.cuda.Stream()
        Stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(Stream):
            for _ in range(3):
                self.Forward()
        torch.cuda.current_stream().wait_stream(Stream)
        with torch.cuda.graph(self.Graph, stream=Stream):
            self.Logits = self.Forward()
        torch.cuda.synchronize()

    def Forward(self):
        Model = self.Net.model
        Encoded = Model.encoder(self.Audio)[0]
        Hidden = Model.decoder.forward_graphed_noKV(
            self.Ids[:, :Context], Encoded, self.Positions[:, :Context], None)[0]
        return self.Net.proj_out(Hidden.index_select(1, self.Index)).squeeze(1)

    def Translate(self, Wave):
        Count = (len(Wave) + Step - 1) // Step + Flush
        Padded = torch.from_numpy(np.pad(Wave, (0, Count * Step - len(Wave))))
        self.Voice.reset_states()
        self.Audio.zero_()
        self.Ids.zero_()
        self.Positions.zero_()
        self.Positions[0, :3].copy_(torch.arange(3, device="cuda"))
        Sequence, Tokens, Events = Russian.copy(), [], []
        Penalty, Text, Last = 0., "", 0
        # Hikari first decodes at 240 ms, then once every 80 ms.
        for I in range(3, Count + 1):
            Chunk = Padded[max(0, I - Context) * Step:I * Step]
            Spectrum = Features(Chunk).half()
            self.Audio[0, :, :Spectrum.shape[-1]].copy_(Spectrum)
            if len(Sequence) > Context:
                Sequence.pop(4)
            At = min(Context - 1, I)
            self.Index.fill_(At)
            self.Ids[0, :At + 1].copy_(torch.tensor(Sequence))
            if I < Context:
                self.Positions[0, At] = I
            else:
                self.Positions[0, :Context].copy_(torch.arange(I - At, I + 1, device="cuda"))
            self.Graph.replay()
            Speech = self.Voice(Chunk[-512:], Rate).item() > .8
            Scores = self.Logits[0]
            Best = int(Scores.argmax())
            if Best != Wait and Best in Sequence[-5:]:
                Scores[Best] -= 40
            Scores[Wait] -= Penalty
            Token = int(Scores.argmax())
            Sequence.append(Token)
            if Token == Wait:
                if Speech and len(Sequence) > 10 and Sequence[-10:] == [Wait] * 10:
                    Penalty += .6
                continue
            Penalty *= .7
            Tokens.append(Token)
            Current = self.Tokenizer.decode(Tokens, skip_special_tokens=True).rstrip("\ufffd").strip()
            if Current != Text:
                Events.append([min(len(Wave), I * Step), len(Current)])
                Text = Current
                Last = I
        # Number of silent blocks read when the last character appeared.
        return Text, Events, max(0, Last - (Count - Flush))


def Main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--code", required=True, type=Path, help="src/hikari/models in the Hikari checkout")
    Parser.add_argument("--weights", required=True, type=Path, help="directory with the Hikari medium checkpoint")
    Parser.add_argument("--audio", required=True, type=Path, help="directory with the FLEURS English test WAVs")
    Parser.add_argument("--example", help="run a single recording instead of the full test set")
    Args = Parser.parse_args()
    Rows = [R for R in Read("fleurs") if not Args.example or R["id"] == Args.example]
    if not Rows:
        raise SystemExit("Unknown FLEURS recording")
    if not torch.cuda.is_available():
        raise SystemExit("Hikari replay requires CUDA")
    torch.set_num_threads(2)
    Engine = Hikari(Args.code, Args.weights)
    Matched = 0
    for I, Row in enumerate(Rows, 1):
        Text, Events, Late = Engine.Translate(Samples(Args.audio, Row))
        Record = Row["versions"]["hikari"]
        Same = Text == Record["text"] and Events == Record["emissions"] and Late == Record["flush_steps"]
        Matched += Same
        if not Same or Args.example:
            print(Row["id"], "match" if Same else "different", Text)
        if I % 20 == 0 or I == len(Rows):
            print(f"{Matched}/{I} identical translations and emission times", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        Main()
