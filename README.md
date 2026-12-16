# Simultaneous speech translation with revisable subtitles

Evgeniy Kazarin, HSE University · [Report](report.pdf)

How early can a translator show the first few words of a subtitle without having to change them? I count a word as stable once it and all preceding words stay unchanged. I count one edit per update that removes or replaces words already on screen.

## English to Russian

In v5, I trained a word stability classifier on artificially truncated sentences. In v6, I [trained the classifier](src/StabilitySpeech.ipynb) on successive partial transcripts from [GigaAM v4](https://github.com/salute-developers/GigaAM). I also [fine-tuned OPUS-MT](src/PrefixTranslation.ipynb) on complete sentences and on prefixes whose translations remained stable as more speech arrived.

| Measure on [FLEURS](https://huggingface.co/datasets/google/fleurs) test | v5 | v6 |
|:--|--:|--:|
| Edits per recording | 2.03 | 1.45 |
| Recordings with three stable words by 2 s | 357 / 636 | 404 / 636 |
| Final words stable before speech ended | 88.7% | 81.6% |
| BLEU | 26.02 | 26.22 |
| LAAL (s) | 1.74 | 1.73 |

With v6, the number of edits per recording fell by 28.3% (mean reduction 0.57, 95% CI 0.46 to 0.69). Three words were stable within two seconds in 47 more recordings, but the share of words stable before the end of speech fell by 7.1 percentage points. The BLEU difference was small and uncertain (+0.20, 95% CI −0.78 to 1.19).

### Comparison with direct speech translation

I used the [636 recordings](https://dl.fbaipublicfiles.com/seamless/metrics/evaluation_data_ids.zip) in Meta's English-to-Russian test list. Of the [four published SeamlessStreaming settings](https://dl.fbaipublicfiles.com/seamless/metrics/streaming/seamless_streaming.zip), a threshold of 0.4 gave the highest BLEU and the lowest lag (23.9 BLEU, 1.96 s). With a fixed 320 ms update interval, v6 scored 26.34 BLEU at 1.80 s. Both evaluations trim silence, though the exact boundaries may differ.

I ran [Hikari medium](https://huggingface.co/sbintuitions/hikari-medium/tree/b59fda0d59f4d8c211687dee08748b31b3d2c411) with the [client settings](https://github.com/sbintuitions/hikari/blob/ea1766e1cb7bafd59198c1df91d2fa0ae8e22a95/src/hikari/client/app.py#L325-L398) on the same trimmed audio as v6. Hikari returned no text for 146 recordings. An empty translation receives the full clip duration as lag. Hikari added text during the 64 extra silent blocks on 380 recordings. I timestamped these tokens at the end of the source audio.

| Test subset | Clips | v6 BLEU | Hikari BLEU | v6 LAAL (s) | Hikari LAAL (s) |
|:--|--:|--:|--:|--:|--:|
| All recordings | 636 | 26.22 | 10.76 | 1.73 | 3.36 |
| Both returned text | 490 | 26.32 | 14.94 | 1.76 | 2.31 |
| RMS ≥ −40 dBFS | 166 | 25.20 | 15.54 | 1.83 | 1.42 |

On recordings with two translations, v6 gained 11.38 BLEU (95% CI 9.55 to 13.29). I checked signal levels after seeing the omissions. On the louder recordings, Hikari had 0.40 s less lag. The last two subsets overlap. Differences use unrounded scores.

## German, Italian and Chinese

I used the same 21 talks from the [MCIF-ST](https://huggingface.co/datasets/FBK-MT/MCIF-ST) development set for all three languages. For German and Italian I compared translating whole utterances with splitting them at sentence boundaries. For Chinese I retried decoding when a phrase repeated several times.

| Target | Method | BLEU | XCOMET-XL | LongYAAL (s) |
|:--|:--|--:|--:|--:|
| German | Whole utterance | 27.19 | 0.7850 | 3.13 |
| German | Sentence split | 30.06 | 0.8036 | 2.51 |
| German | Hikari, server settings | 25.13 | 0.7819 | 3.43 |
| German | Hikari, client settings | 24.41 | 0.7856 | 1.34 |
| Italian | Whole utterance | 40.86 | 0.7498 | 2.69 |
| Italian | Sentence split | 42.99 | 0.7519 | 2.33 |
| Chinese | Whole utterance | 44.94 | 0.7085 | 2.62 |
| Chinese | Repetition check | 45.00 | 0.7093 | 2.62 |

For German, sentence splitting reduced lag by 0.62 s and raised XCOMET-XL by 0.0186 (95% CI 0.0079 to 0.0299). [Hikari](https://github.com/sbintuitions/hikari) had the lowest lag with its client settings. The XCOMET-XL difference from the Hikari client was inconclusive (+0.0179, 95% CI −0.0041 to 0.0423). In Chinese, only one utterance changed, affecting two of 919 aligned segments.

## Reproducing the results

With Python 3.12, run the following from the repository root.

```bash
python -m pip install numpy sacrebleu==2.6.0 PyYAML
python -m pip install --no-deps omnisteval==0.1.10
python src/evaluate.py
python src/evaluate.py --example 851494165324091609
```

These commands recompute the local scores on CPU from translations, emission times and saved [XCOMET-XL](https://huggingface.co/eole-nlp/xcomet-xl-eole-fp16) outputs. The example shows how the subtitles changed as the speaker continued. Both lag measures use committed text and exclude computation time. I resampled 344 distinct sentences on FLEURS and 21 talks on MCIF-ST for the paired bootstrap intervals.

<details>
<summary>Checking the Russian comparison</summary>

Pass the directory containing Meta's two ZIP files to `--meta` to check the recording IDs and print all four thresholds. The optional `--tokenizer` check recomputes emission times from the committed prefixes using the [SeamlessM4T vocabulary](https://huggingface.co/facebook/seamless-m4t-large/blob/main/tokenizer.model).

```bash
python -m pip install sentencepiece
python src/evaluate.py --fleurs-only --meta archives --tokenizer tokenizer.model
```

To [replay Hikari](src/hikari_fleurs.py) from audio, use a CUDA build of PyTorch and local copies of the [model code](https://github.com/sbintuitions/hikari/tree/ea1766e1cb7bafd59198c1df91d2fa0ae8e22a95/src/hikari/models), the [weights](https://huggingface.co/sbintuitions/hikari-medium/tree/b59fda0d59f4d8c211687dee08748b31b3d2c411) and the [English test WAV files](https://huggingface.co/datasets/google/fleurs/tree/main/data/en_us/audio). The example compares text and emission times with the saved run. Omit `--example` for the full set.

```bash
python -m pip install torch==2.7.1 torchaudio==2.7.1 transformers==4.57.6 safetensors silero-vad==6.2.0 soundfile
python src/hikari_fleurs.py --code hikari/src/hikari/models --weights hikari-medium --audio test --example 851494165324091609
```

</details>

The following example translates the same partial English transcripts into German.

```bash
python -m pip install ctranslate2==4.9.0 sentencepiece opencc-python-reimplemented huggingface_hub==0.36.0
python src/streaming.py --language de
```

[German, Italian and Chinese](src/multilingual.py) use QuickMT (`de`, `it`, `zh`). For [Russian](src/streaming.py), first export the two [OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-zle) models with the supplied adapters.

```bash
python -m pip install torch transformers==4.57.6 safetensors
python src/adapt.py
python src/streaming.py --language ru
```

The first run downloads the required model files. The default CPU decoder uses INT8 and can differ from the FP16 runs in the report. Brackets mark words that can still change.

Training examples and evaluation records are derived from Google FLEURS and FBK MCIF-ST ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
