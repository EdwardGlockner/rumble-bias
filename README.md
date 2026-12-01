# rumble-bias

Word-list biasing for [Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash): give the model a
list of names or terms so that it writes them correctly more often, without writing them where they weren't
said.

This repo measures three known biasing techniques on this model, on English and Dutch speech with real word
lists. None of them is a new method (see [Related work](#related-work)).

## Summary

- Static trie biasing fixes 16% to 28% of the list words the model gets wrong on real lists of 300 to 1,400
  entries, for 0.0 to 0.4 points of WER. It is what [rumblex](https://github.com/EdwardGlockner/rumblex) ships
  as `--hotwords`.
- The CTC gate does not raise WER on those lists and gains about a third of what static biasing gains. The CTC
  head misses the same rare words as the decoder, so the gate rarely offers them. It is only better than static
  biasing on very large lists (10,000 words), where static biasing starts to cost WER.
- Two-pass recovers 55% to 106% of the static gain without raising WER, for two to three times the decode time.
- With 1,013 entries in the prompt, WER goes from 5.84 to 24.13. Lists of about 100 words in the prompt do not
  have this problem.
- With 14,000 or 102,000 dictionary terms, no method improves recall and every method costs some WER.
- Most remaining misses are confident near spellings ("monro" for "monroe"). Three ideas for them were tested
  and none helped.

## Approach

The baseline is the model's own prompt with the list words in it. The three methods all add a bonus α to the
decoder's logits for tokens that start or continue a list entry. They differ in which entries get the bonus.

| method | which entries are biased | extra cost |
|---|---|---|
| static | every entry in the list | almost none |
| gate | only the entries that the CTC head finds in the clip (the shortlist) | a spotting pass on the encoder states, no second encoder run |
| two-pass | the gate's shortlist, plus entries spelled close to a first transcript made without biasing | a second decode |

The gate is possible because the model has a CTC head that shares the decoder's vocabulary. One token trie of
the list serves both: the CTC head scores every entry against the clip, and the decoder is biased along the
same trie.

All results use α = 2 unless stated.

## Results

Five sets with real lists. List recall is the share of spoken list words that the model writes correctly. A
value in brackets is not clearly different from no biasing: the 95% bootstrap interval of the change includes
zero.

List recall (%):

| speech | list | clips | no biasing | static | gate | two-pass |
|---|---|---|---|---|---|---|
| Earnings-21 | Rev's list, 1,013 entries | 857 | 67.9 | 77.0 | 70.4 | 72.9 |
| Earnings-21 | ConEC, about 300 words per call | 857 | 86.5 | 89.8 | 88.0 | 89.0 |
| Eka, medical, Indian English | 1,419 drug words | 1,303 | 41.5 | 50.9 | 45.0 | 51.5 |
| PriMock57, mock consultations | 684 words from the clinicians' notes | 4,239 | 88.8 | 91.7 | 89.7 | 90.6 |
| VoxPopuli nl | IATE, 14,292 Dutch terms | 1,117 | 90.3 | (90.7) | (91.0) | (91.3) |

WER (%) on the same runs:

| speech | list | no biasing | static | gate | two-pass |
|---|---|---|---|---|---|
| Earnings-21 | Rev's list | 5.84 | 6.02 | (5.84) | (5.82) |
| Earnings-21 | ConEC | 5.84 | (5.88) | (5.79) | 5.77 |
| Eka | drug words | 8.47 | 8.86 | 8.40 | 8.25 |
| PriMock57 | words from the notes | 9.31 | 9.60 | (9.32) | (9.28) |
| VoxPopuli nl | IATE | 12.22 | 12.66 | 12.33 | 12.36 |

`python scripts/summarise.py <set>` prints the full tables with the intervals. There `ctc_flat` is the gate
as in the tables above, and `ctc` is the gate with the bonus scaled by the spotter's score.

### Static biasing against the prompt

Rev's 1,013 entries are 6,286 prompt tokens. With the list in the prompt, WER goes from 5.84 to 24.13 and
list recall drops from 67.9 to 52.0. That run was done in rumblex on the same clips, and its numbers are in
rumblex's [hotwords notes](https://github.com/EdwardGlockner/rumblex/blob/main/docs/hotwords.md), not in this
repo. As a static bias the same list takes recall to 77.0 for +0.18 WER.

With 100 words per clip on 150 Dutch FLEURS clips, the prompt takes WER from 9.35 to 8.16 and static biasing
to 8.07 (a second sample of clips: 9.69, 8.43 and 8.17). With the first 100 words of each ConEC list in the
prompt, recall goes up 1.4 points and WER 0.26. Those are the only prompt runs: the prompt was not tried on
the two medical sets or on IATE.

### The casing of the entries

Rev's list is all capitals. Passed in as it is, static biasing gains 2.8 points of recall. With a Title Case
form of each entry added, it gains 9.0. The tables above use the list with Title Case forms.

### Shortlist recall

The gate can only bias an entry that is on its shortlist. The share of the spoken list words that are on it:

| list | gate | two-pass |
|---|---|---|
| Rev | 26% | 44% |
| ConEC | 79% | 92% |
| Eka | 19% | 67% |
| PriMock57 | 78% | 94% |
| IATE | 82% | 96% |

Rev and Eka are the two lists with the most to gain, and there the shortlist is the smallest. The CTC head
misses the same rare names and drug words that the decoder misses. Two-pass helps because the first
transcript is often close to the right word ("monro" for "monroe"), so matching the list against it puts the
entry back on the shortlist.

### Large lists

On a 10,000-word list the gate keeps WER at the no-bias level, while static biasing gets worse as α grows:

![WER and false triggers against bias strength on a 10k list](figures/alpha_10k.png)

With a 10,000-word list from the wrong domain (Dutch, 300 clips), static biasing costs 0.69 WER and the gate
0.01.

On IATE's 14,292 terms no method improves recall. The model already writes 90% of the IATE terms that are
spoken, and every method costs some WER. The same holds for the full list of 102,063 terms.

### Decode time

On Earnings-21 with Rev's list a run took 489 s without biasing, 511 s static, 551 s with the gate and 1,054 s
two-pass. The GPU (GTX 1070) was shared with other jobs, so these are rough. On Eka, PriMock57 and IATE
two-pass took 1.7 to 3.0 times as long as no biasing. The ConEC timings are not usable: the unbiased run there
took longer than the biased ones.

### Negative results

The misses that remain are mostly confident near spellings. A stronger bonus breaks about as many words as it
fixes. Three ideas for them were tested:

- Bias only where the decoder is unsure. The words the bias breaks sit at the same high-entropy steps as the
  ones it fixes.
- Let the CTC head choose between the written word and the list entry. It prefers the list spelling in only 22%
  to 29% of the near misses.
- Build the list from the recording itself. Even a perfect version could add at most 5 to 11 points of recall.

The code for these three is not in this repo.

### Limitations

- The sets are small: 150 to 4,239 clips, one or two samples each.
- The Eka and Rev lists are built from the data's own annotations, so they are easier than a real list.
- Everything ran in float32 with greedy decoding on a GTX 1070 or GTX 1060.
- α was not tuned on the sets in the tables.

## Code

```
src/rumble_bias/   the trie, the CTC spotter, the logits processor and the biased transcriber
scripts/           the runs behind the numbers, see below
results/           per clip: reference, hypothesis and error counts, for every method
tests/
```

| script | writes | `summarise.py` argument |
|---|---|---|
| `eval_earnings21.py` | `results/earnings21_*.json` | `earnings21` |
| `eval_eka.py` | `results/eka_narration_sentence.json` | `eka` |
| `eval_primock.py` | `results/primock57.json` | `primock57` |
| `eval_iate.py` | `results/iate_ep.json`, `iate_full.json` | `iate` |
| `eval_constructed.py` | `results/constructed_seed*.json` (the 100-word and 10k lists) | `constructed` |
| `eval_wrong_domain.py` | `results/wrong_domain_seed*.json` | `wrong_domain` |

`build_conec.py` cuts the Earnings-21 clips and builds each call's list, `build_iate_lists.py` builds the
Dutch lists, and `plot_results.py` draws the figure.

```bash
uv sync --all-extras
uv run pytest
uv run python scripts/summarise.py earnings21
```

`summarise.py` needs nothing but the repo: the result files hold the counts of every clip. The eval scripts
need the model, a GPU and the data.

`pyproject.toml` takes torch from the CUDA 12.6 index, because my GPUs are too old for the newer builds.
The scripts use rumblex (0.6) to load the model and the audio. The runs in `results/` were made with a
development version of rumblex from before its first release. With rumblex 0.6.2 I reran every eval script on
a small part of its set: all 2,066 transcripts came out the same as the saved ones.

## Data

No audio and no word lists are in the repo. The files in `results/` hold the reference text of every clip,
and for the gated runs the few entries the spotter shortlisted per clip (not for ConEC). That text keeps the
licence of its dataset. The eval scripts look for the data under `D:/datasets/rumble-bias`; set
`RUMBLE_BIAS_DATA` to another folder.

| data | source | licence |
|---|---|---|
| Earnings-22, FLEURS nl, LibriSpeech | loaded through rumblex | CC BY-SA 4.0, CC BY 4.0, CC BY 4.0 |
| VoxPopuli nl | `facebook/voxpopuli` | CC0 |
| Earnings-21 and Rev's lists | `revdotcom/speech-datasets` | CC BY-SA 4.0 |
| ConEC per-call lists | `huangruizhe/ConEC` | none stated, so not redistributed |
| IATE terms | export from iate.europa.eu. Credit: Download IATE, European Union, 2026 | reuse with credit |
| European Parliament member names | EP Open Data Portal | CC BY 4.0 |
| Eka medical set | `ekacare/eka-medical-asr-evaluation-dataset` | MIT |
| PriMock57 | `babylonhealth/primock57` | CC BY 4.0 |

## Related work

- Le et al., "Contextualized streaming end-to-end speech recognition with trie-based deep biasing and shallow
  fusion", Interspeech 2021: trie biasing of the decoder, and the split of WER into list words and the rest
  that `metrics.py` follows.
- Huang et al., "ConEC: Earnings call dataset with real-world contexts for benchmarking contextual speech
  recognition", LREC-COLING 2024: the per-call lists.
- Del Rio et al., "Earnings-21: A practical benchmark for ASR in the wild", Interspeech 2021: the calls.
- Fox and Delworth, "Improving contextual recognition of rare words with an alternate spelling prediction
  model", Interspeech 2022: Rev's Earnings-21 biasing lists.
- Papadopoulos Korfiatis et al., "PriMock57: A dataset of primary care mock consultations", ACL 2022.

## Licence

Apache-2.0 for the code. The text in `results/` keeps the licences of the datasets it comes from.
