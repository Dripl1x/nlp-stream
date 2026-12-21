# Simultaneous speech translation with revisable subtitles

Evgeniy Kazarin, HSE University · [Report](report.pdf)

How much of a subtitle can a viewer read before the speaker finishes? I let the translator show a short preview and decide which words to commit at each update. A word counts as stable from the moment it and all the preceding words stop changing.

The [streaming example](src/Streaming.ipynb) follows one recording from the first recognition result to the final translation. The [experiments](src/Experiments.ipynb) reproduce the comparisons, including the development results for the word classifier and the translation adapters.

## English to Russian

I trained the v5 classifier on truncated sentences. For v6 I used successive partial transcripts from [GigaAM v4](https://github.com/salute-developers/GigaAM) and adapted [OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-zle) to unfinished sentences.

| FLEURS test | v5 | v6 |
|:--|--:|--:|
| Edits per recording | 2.03 | 1.45 |
| Three stable words by 2 s | 357 / 636 | 404 / 636 |
| Median time to three stable words | 1.93 s | 1.77 s |
| Final words stable before speech ended | 88.7% | 81.6% |
| BLEU | 26.02 | 26.22 |
| LAAL | 1.74 s | 1.73 s |

The first three words stabilized earlier in v6, but a smaller share of the final translation was stable before the speaker stopped. Edits fell by 28.3%. The BLEU difference was small (+0.20, paired 95% interval −0.78 to 1.19).

[Hikari medium](https://huggingface.co/sbintuitions/hikari-medium/tree/b59fda0d59f4d8c211687dee08748b31b3d2c411) returned no text on 146 recordings. On the 490 clips with two nonempty translations, v6 scored 26.32 BLEU at 1.76 s LAAL and Hikari scored 14.94 at 2.31 s. On the 166 louder clips, Hikari had 0.40 s less lag. I chose the signal level cutoff after observing the omissions.

LAAL uses the audio time at which tokens were committed. I also replayed 12 development clips on an RTX 5070, including processing and queuing. I took the median time to three stable words over three runs for each clip. The average fell from 1.94 s to 1.55 s (Section 6.8 of the report).

## German, Italian and Chinese

I compared [QuickMT](https://huggingface.co/quickmt) policies on the same 21 MCIF-ST development talks. Splitting utterances at sentence boundaries raised German BLEU from 27.19 to 30.06 and Italian BLEU from 40.86 to 42.99. German LongYAAL fell from 3.13 to 2.51 s on the audio timeline and from 3.20 to 2.57 s including computation and queuing. In Chinese, retrying a repeated phrase changed two of 919 aligned segments.

## Reproduction

Open either notebook in Jupyter with Python 3.12. Each runs independently. For the saved results, install PyTorch 2.7.1 for your device and the following packages.

```bash
pip install numpy scipy matplotlib sacrebleu==2.6.0 PyYAML sentencepiece safetensors ctranslate2==4.9.0
pip install --no-deps omnisteval==0.1.10
```

[Experiments](src/Experiments.ipynb) reads the translations, emission times and [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet-xl-eole-fp16) components. Training is off by default. To export the six fitted adapters as two Russian decoders, set `ExportModels = True` in the prefix translation section.

[Streaming](src/Streaming.ipynb) shows the recorded updates and uses local models when available. CUDA decoding uses FP16. CPU decoding uses INT8 and can produce different words. The optional Hikari replay needs a CUDA device, the weights and the [English test audio](https://huggingface.co/datasets/google/fleurs/tree/main/data/en_us/audio).

<details>
<summary>Additional packages for decoding and audio replay</summary>

```bash
pip install transformers==4.57.6 huggingface_hub==0.36.0 opencc-python-reimplemented
pip install torchaudio==2.7.1 silero-vad==6.2.0 soundfile termcolor
pip install --no-deps https://github.com/sbintuitions/hikari/archive/ea1766e1cb7bafd59198c1df91d2fa0ae8e22a95.zip
```

The first line is sufficient for OPUS-MT export and QuickMT decoding. The other two are for the Hikari replay. Use the same CUDA build for PyTorch and torchaudio.

</details>

Training examples and evaluation records are derived from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) and [FBK MCIF-ST](https://huggingface.co/datasets/FBK-MT/MCIF-ST) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
