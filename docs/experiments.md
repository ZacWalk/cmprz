# Experiments

All sizes are real arithmetic-coded output in bytes, header included. Every
model change was checked by decoding (`--verify`). The neural memory layer's
backward pass has a finite-difference test (`ctest`).

## Setup

**Data** (created in `data/` by `scripts/setup_data.ps1`)

| Name | Content |
|---|---|
| enwik8 | first 10^8 bytes of enwik9 |
| census100 | enwik9 bytes 500,003,074–599,994,811 (whole pages), where most of the auto-generated US census articles are |
| dev sets | first 10 MB (or 3 MB) of enwik8; `census10` = enwik9 bytes 520,001,974–529,998,041 |

enwik9 holds 36,375 census articles, mostly between 400 and 650 MB; census100
holds 22,173 of them.

**Core model.** Bitwise context mixing in the PAQ style:

- Direct order-0/1/2 tables, and hashed order-3/4/6/8 contexts.
- Word and word-pair contexts.
- Two match models.
- A gated logistic mixer, and two APM stages.
- Each context slot keeps a probability, a hit count and its last 4 bits. The
  count and bits form a bit-history state, mapped to a probability by an
  adaptive state map (`--hist`, section 5).

Sections 1–4 are measured against the *plain core*: the same model without
the bit-history maps. Those runs used slots with 22-bit probabilities instead
of 20-bit, which changes the plain core's size by under 0.1%.

**Speed.** With several runs in parallel on one machine, the MLP stack codes
about 30 µs per byte and the minGRU stack about 115 µs per byte. One pass over
enwik9 therefore takes about 8 or 32 hours on one core; the prize allows about
50.

## Headline results

Full enwik8, against published results from the
[Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html):

| Compressor | enwik8 bytes |
|---|---|
| lpaq1 | 19,755,948 |
| plain core | 20,196,679 |
| core | 19,445,022 |
| core + modes + computed numbers | 18,982,251 |
| + hashed-context MLP | 18,506,286 |
| + hybrid minGRU instead of the MLP | 18,576,189 |
| + MLP, articles grouped by category | 18,346,272 |
| + MLP, grouped, `--mem=23` | 18,265,038 |
| **+ MLP + context tree (`--tree`)** | **18,169,333** |
| **+ MLP + context tree, grouped, `--mem=23` (best)** | **17,992,619** |
| tree engine (2020, `--engine=tree`) | 19,228,158 |
| tree engine + modes | 18,952,241 |
| mcm 0.83 | 18,233,295 |
| zpaq 6.42 | 17,855,729 |
| paq8px_v206fix1 | 15,849,084 |
| cmix v21 | 14,623,723 |

census100 (100 MB of the census region):

| Configuration | Bytes | vs core |
|---|---|---|
| core | 8,378,467 | – |
| + modes + computed numbers | 7,692,593 | −8.2% |
| + hashed-context MLP | 7,364,997 | −12.1% |
| + hybrid minGRU instead of the MLP | 7,287,318 | −13.0% |
| + MLP, articles grouped by category | 7,423,126 | −11.4% |
| **+ MLP + context tree (`--tree`)** | **7,184,979** | **−14.2%** |
| tree engine (2020, `--engine=tree`) | 8,140,255 | −2.8% |
| tree engine + modes | 7,983,520 | −4.7% |

`--mem=23` gives each hashed context table 512 MB instead of 256 MB. The
context tree takes up to 4 GB (2.7 GB on enwik8).

The best stack is still about 23% behind cmix on enwik8. cmix runs hundreds of
hand-built models plus an LSTM. The new parts here target redundancy those
models don't model, mainly arithmetic between numbers; see section 9.

## 1. Where the bits go

The parser labels every byte with a content class. The plain core's output
splits like this:

| enwik8 class | bytes | output | bits/byte |
|---|---|---|---|
| prose | 62.6% | 65.4% | 1.69 |
| link targets | 13.6% | 14.3% | 1.70 |
| external links | 3.7% | 4.4% | 1.92 |
| digits in prose | 0.8% | 1.7% | 3.50 |
| XML tags | 3.5% | 0.4% | 0.17 |
| all metadata values | 1.2% | 1.3% | 1.79 |

In the census region, digits are 4.7% of the input but 17% of the output, and
a third of it in the densest slice.

## 2. Content modes

`wiki_parser.cpp` is a causal state machine for the XML dump and the wikitext
inside it. It reports one of 24 modes for the next byte, for example a
metadata field, prose, link target, template parameter, table, math or
escaped tag. The predictor uses the mode in four ways:

| Flag | Use of the mode |
|---|---|
| `--mode-mix=2` | selects mixer weights by mode and partial byte |
| `--mode-apm` | adds an APM stage keyed by mode |
| `--mode-ctx` | adds context models keyed by mode plus order-2 and order-4 |
| `--ref` | predicts a field from its previous value, or from the article title |

On 10 MB with the plain core, all four together save 3.0% on enwik8 and 4.6%
on census. A control that feeds a constant mode saves only 0.09%, so the gain
is the mode information itself.

The largest relative gains are on XML tags (41%), interlanguage links,
headings and template parameters (12–15%), and links (4–8%). Prose gains
0.8%.

fx2-cmix-T already has ad-hoc wikitext state:
- flags for math, `<pre>` and `<nowiki>`,
- a table column context,
- bracket nesting.

So less should be expected on top of it.

## 3. Modes inside one stream, or separate streams?

`cmprz split` moves the metadata values into side streams, as the phda9
preprocessing does; `join` restores the input byte for byte.

| Plain core | enwik8 | census100 |
|---|---|---|
| one stream | 20,196,679 | 8,674,960 |
| separate field streams | −0.11% | −0.42% |
| one stream with modes | **−2.83%** | **−3.82%** |
| separate streams, modes on the main stream | −2.52% | −2.84% |

Separating makes the main stream cheaper, but the metadata itself costs more.
Switching modes inside one stream wins by 0.3–1.0% of the total. phda9 also
delta-codes page ids, which this test did not replicate.

## 4. Computed numbers

`numeric.cpp` predicts numbers that follow from earlier numbers in the same
article. For each context (the 20 characters before a number, digits
collapsed), it learns while coding which rule reproduces the numbers written
there:

- **copy:** the number last written in another context. Examples are a
  repeated population, and coordinates repeated in a map template.
- **exact formula:** matches after rounding. The formulas cover unit
  conversions, ratios, percentages, `a×b/c`, differences, sums, complements
  to 100% and degrees-minutes-seconds.
- **approximate formula:** within 1%. It predicts only the leading digits.
- **constraint set:** census percentages are round(100·k/N) for a
  count N stated earlier. For each context the model learns which earlier
  number is N. While a percentage is being written, it keeps the set of
  candidate values that are still possible, and predicts each bit from how
  that set splits. An adaptive map calibrates the prediction.

Operands are referenced by the context they were written in, not by position.
No rule is fitted to enwik9 in advance: all are found while coding.

| census10 (plain core 658,636) | Size | Saving |
|---|---|---|
| formulas over recent numbers by position | 639,882 | −2.85% |
| + copy by context, approximate formulas, degrees-minutes-seconds | 634,985 | −3.59% |
| + operands referenced by context | 623,363 | −5.36% |
| + smallest-error rule, 12-character operand keys | 614,900 | −6.64% |
| + constraint sets (on the bit-history core) | | a further −1.83% |

On census100, 1.82M numbers were coded. 753k were predicted in advance, and
73% of those predictions were exact. Constraint sets covered 264k numbers.

The numbers that still cost the most aren't derivable from earlier numbers in
the article:
- revision ids,
- first mentions of the population,
- incomes,
- housing-unit counts.

## 5. Bit-history core

Each slot's bit-history state (hit count, last 4 bits) goes through a
per-model adaptive state map. That gives a second input per context, as in
PAQ-style indirect modelling.

| 10 MB | enwik8 | census10 |
|---|---|---|
| plain core | 2,174,380 | 659,076 |
| + bit histories | **−3.53%** | **−3.07%** |
| + sparse (skip) contexts | −0.17% | −0.21% |
| both | −3.50% | −3.17% |

Sparse contexts were dropped.

## 6. Neural predictors trained online

These are the alternatives to a transformer. Each network learns while coding,
so nothing is pretrained or shipped. The network turns the context into a
feature vector once per byte. A binary tree of 255 logistic units, one per
partial byte, then turns the features into a probability for each bit, which
goes into the mixer as one more input.

The bitwise output replaced a 256-way softmax that was 5× slower. Hidden
layers train by Adam on 16- or 32-byte chunks, with truncated
backpropagation through time for recurrent layers. Embeddings train by SGD.

| Network (`--nn=`) | What it is |
|---|---|
| `mlp` | 12 hashed contexts (orders 1–8, words, mode) → 16-dim embeddings → 128 ReLU units: a neural n-gram model |
| `gru` | byte embedding → 2 minGRU layers. Gates depend only on the input, like a selective state-space model. |
| `hgru` | minGRU whose input also carries the 12 hashed context embeddings |
| `delta` | `hgru` plus a delta-rule associative memory, the core of DeltaNet and Kimi Linear (75% of the record's transformer layers) |
| `induct` | `hgru` plus a delta memory wired like an induction head. It writes (previous state → last byte) and reads with the current state. |

**10 MB results** (bit-history core: enwik8 2,097,694; census10 638,882):

| Network | enwik8 | census10 | Alone, bits/byte (enwik8 / census) | Extra time |
|---|---|---|---|---|
| mlp | −3.24% | −6.18% | 1.85 / 0.63 | ~16 µs/byte |
| gru | −1.04% | −4.21% | 2.61 / 0.98 | ~43 µs/byte |
| hgru | **−3.32%** | **−9.60%** | 1.90 / 0.57 | ~80 µs/byte |

Tuning on 3 MB found these settings:
- learning rates: Adam 0.001, output 0.003;
- 12 contexts rather than 8 (−0.35%);
- for `hgru`, 32-byte chunks (−0.35% on enwik8, −0.9% on census) and
  "chrono" gate-bias initialization, which spreads memory lengths (−1.0% on
  census).

The time column was measured with 8 runs in parallel.

**Additions that did not help** (3 MB, against the same network without them):

| Idea | Result |
|---|---|
| topic state: fast and slow averages of random word vectors | 0.0% |
| gate mixer: network features set every model's mixing weight | +0.1% (worse) |
| neural hash contexts: signs of random projections of the hidden state used as CM contexts | +0.13% to +0.25% (worse) |
| `delta`: delta-rule memory on the recurrent state | +0.0% to +0.1% |
| `induct`: induction-style delta memory | +0.4% to +0.8% (worse) |

**Reading.** In single-pass online learning, learning speed matters more than
capacity:

- Per-context parameters (hashed embeddings) learn fast. After 10 MB the MLP
  alone gets 1.85 bits/byte, against 2.61 for the pure recurrent model.
- The record's transformer avoids slow learning by pretraining for 320 epochs
  and shipping the weights.
- At 10 MB the hybrid recurrent model led on both sets. At full size it only
  wins where text is templated:

  | Full size, in the full stack | enwik8 | census100 | Alone, bits/byte (enwik8) | Time per 100 MB |
  |---|---|---|---|---|
  | mlp | **18,506,286** | 7,364,997 | 1.70 | 2,889 s |
  | hgru | 18,576,189 | **7,287,318** | 1.82 | 11,674 s |

  The MLP's embeddings keep improving with data, while the 128-unit
  recurrence levels off. On census the recurrence still wins by 1%, at four
  times the cost.
- The attention-like memories (delta rule, induction) added nothing over the
  CM's exact match models.

Without pretraining, the best transformer alternative found here is the
cheapest: a neural n-gram model over hashed contexts, mixed with CM. Gated
linear recurrence is worth adding for templated text. Pretraining, which is
how the record's transformer avoids slow learning, was not tried here.

## 7. Article reordering

Page ids in enwik8 and enwik9 increase strictly. So any order of whole pages
is undone by sorting on `<id>`, and a decoder needs no stored permutation.
`cmprz reorder` groups pages by a key and verifies the restore.

| enwik8, core | Bytes | Saving |
|---|---|---|
| original order | 19,445,022 | – |
| by first category | **19,266,943** | **−0.92%** |
| by first template | 19,346,377 | −0.51% |
| by title | 19,342,936 | −0.53% |

With the full MLP stack, grouping by category saves 0.86% on enwik8
(18,346,272). On census100 it *costs* 0.79% (7,423,126 against 7,364,997):
- The census articles already come grouped by state and county.
- The first category ("Cities in Minnesota") interleaves counties and
  template types.
- It cut constraint-set predictions by a fifth.

So grouping helps where similar articles are scattered and hurts where the
order is already good. For enwik9 that argues for grouping only the general
articles and leaving the census region in place.

fx2-cmix-T also restores by sorting on id. Its *compressor*, though, reads an
ML-derived order from a 1 MB file (`new_article_order`), and the prize counts
compressor size. Whether a deterministic grouping like this one could replace
that file without losing locality is untested.

## 8. The tree engine

The first version of cmprz (2020) built its model on trees instead of hash
tables. It is kept as `--engine=tree`, which codes exactly as that version
did:

- **Context tree.** Every context that has occurred is a node, found by
  walking back through the bytes before the current one, so statistics are
  exact. A context grows one byte deeper each time it repeats, up to 32
  bytes. The tree is capped at 4 GB and stops growing when full.
- **Context tree weighting.** Each node counts the bytes that followed it.
  For every bit the counts give a KT estimate at each node on the path, and
  CTW combines them from the deepest node up. The mixer also sees the
  estimates of orders 1–4 and 6 and of the two deepest contexts.
- **Match tree.** A binary search tree of past positions, ordered by the bytes
  before them read backwards, finds the longest repeat, as in LZ77 match
  finders.
- **Word tree.** A first pass picks up to 16,384 words and merges them
  bottom-up (Ward linkage) by the tokens around them. Each word becomes two
  code bytes, its path in that tree, and the word list is coded first.

Reports charge each code's bits to the input bytes it stands for. The word
list gets its own `word-list` row.

| Full size | enwik8 | census100 |
|---|---|---|
| plain core | 20,196,679 | 8,674,960 |
| core | 19,445,022 | 8,378,467 |
| tree engine without the dictionary (`--dict=none`) | 19,829,352 | 8,408,395 |
| **tree engine** | **19,228,158** | **8,140,255** |
| tree engine + modes (`--mode-mix=2 --mode-apm`) | 18,952,241 | 7,983,520 |

It codes at about 9 µs per byte, against about 4 for the core.

**The order of the word tree is what pays.** The first 10 MB of enwik8 and
census10, by `--dict=`:

| Word order | enwik8 | census10 |
|---|---|---|
| `none` (no dictionary) | 2,188,224 | 650,688 |
| `random` | 2,198,971 | 647,428 |
| `freq` | 2,176,484 | 644,863 |
| `suffix` (spelling, read from the end) | 2,177,239 | 644,698 |
| `alpha` (spelling) | 2,169,423 | 642,628 |
| `bisect` (usage, split top-down) | 2,150,838 | 638,054 |
| **`agglo` (usage, merged bottom-up; default)** | **2,145,661** | **637,539** |

On enwik8 a dictionary in random order is worse than none. The gain comes
from codes whose first bits group words used alike, not from shorter text.

**Cross-over.** `--tree` gives the hash engine the context tree's CTW
estimate, its deepest context and that context's counts. `--bst-match` adds
the match tree. On 10 MB:

| | enwik8 | census10 |
|---|---|---|
| plain core | 2,174,408 | 659,104 |
| + `--tree` | −1.52% | −4.43% |
| + `--bst-match` | −0.36% | −0.70% |
| + both | −1.56% | −4.45% |
| core + modes + computed numbers + MLP | 2,000,125 | 516,852 |
| + `--tree` | −0.65% | −2.04% |
| + `--tree --bst-match` | −0.67% | −1.99% |

At full size, `--tree` takes the MLP stack from 18,506,286 to 18,169,333 on
enwik8 (−1.82%) and from 7,364,997 to 7,184,979 on census100 (−2.44%). On
enwik8 grouped by category with `--mem=23` it gives 17,992,619, 1.49% below
the previous best. It adds about a quarter to the running time (10 MB: 439 s
against 353 s).

**Reading.**
- Without the dictionary, exact contexts weighted by CTW land between the
  plain core and the core: 1.8% better than plain hashed slots on enwik8, 2.0%
  worse than slots with bit histories. The word tree adds 3%.
- As an input to the hash engine, the context tree supplies what the hashed
  orders (up to 8 bytes) and the match models miss, most on templated census
  text.
- The match tree adds little next to the hash engine's two match models, and
  nothing on top of `--tree`.
- Parser modes help the tree engine as well: −1.4% on enwik8 and −1.9% on
  census100.

## 9. What this might be worth on the record

These are extrapolations from this baseline, not measurements on the record.

- **Computed numbers** target arithmetic: conversions, densities, repeats and
  percentages constrained by counts. The record has no model for this. Its
  context models only hash recent numbers, and its byte-level transformer
  sees at most 1,024 bytes of the current article. Scaled from census100 to
  all 36k census articles plus the rest of enwik9, the numeric model's savings
  come to about 0.7% of the record's size. That assumes the record spends as
  many bits on these digits as this core does; it probably spends fewer. So
  on its own this is likely below the prize's 1% threshold.
- **Modes** overlap with state the record already has, so only part of the
  measured gain would carry over.
- **Online neural models** are the record's own territory: a transformer
  pretrained on enwik9. The finding here is that, without pretraining, a
  cheap hashed-context MLP is the best value, and gated linear recurrence
  only pays on templated text.
- **A deterministic article grouping** could make the 1 MB order file in the
  record's compressor unnecessary.

None of this is measured on the record itself. That would mean adding the
numeric model and the modes to fx2-cmix-T as extra mixer inputs, which cost a
few µs per byte, and running enwik9 on Linux in about 50 hours.
