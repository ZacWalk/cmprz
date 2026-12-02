# cmprz

These are my experiments trying to improve on the winner of the
[Hutter Prize](http://prize.hutter1.net/)
([Wikipedia](https://en.wikipedia.org/wiki/Hutter_Prize)). The prize rewards
compressing enwik9, the first 10^9 bytes of English Wikipedia, into a smaller
self-extracting archive. The record is
[fx2-cmix-T](https://github.com/astOwOlfo/fx2-cmix-transformer-v1), a
context-mixing compressor with a pretrained transformer. Results for hundreds
of other compressors are in Matt Mahoney's
[Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html).

cmprz is a context-mixing compressor for trying ideas beyond the transformer:
content modes from a wikitext parser, computed numbers, neural predictors
trained while compressing, and the exact context trees of its 2020 version.

## Build

From an x64 Visual Studio developer prompt:

```
cmake --preset release
cmake --build --preset release
ctest --test-dir build/release
```

## Data

The test files are not in the repository. After building, run:

```
.\scripts\setup_data.ps1
```

It downloads `enwik9.zip` (322 MB) from the benchmark site into `data/`,
extracts enwik9, writes enwik8 (its first 10^8 bytes) and two slices of the
census region, and checks every file's MD5 sum. Rerunning it only redoes
missing or damaged files.

## Use

```
cmprz e FILE [flags] [--report] [--verify]   size, speed and cost per content class
cmprz c IN OUT [flags]                       compress (flags are stored in the file)
cmprz d IN OUT                               decompress
cmprz labels FILE OFFSET LENGTH              show the parser's class for each byte
cmprz split IN PREFIX [--single]             metadata into side streams (verified)
cmprz reorder IN OUT [--key=...]             group similar pages (restore verified)
```

The best configuration found, on enwik8 grouped by category
(`cmprz reorder data/enwik8 data/e8_category`):

```
--hist --mode-mix=2 --mode-apm --mode-ctx --ref --numeric --nn=mlp --mem=23 --tree
```

Other neural options are `--nn=hgru --nn-chunk=32 --nn-chrono` (1% better on
templated text, worse on general text, about 4× slower), and `gru`, `delta`
and `induct`. Run `cmprz` without arguments for the full flag list.

There are two engines. The default, `--engine=hash`, is the one above.
`--engine=tree` is the 2020 engine: a context tree with context tree
weighting, a match tree and a word dictionary ordered by usage (`--dict=` and
`--tree-*` flags). Each borrows from the other: `--tree` and `--bst-match` add
the context tree and the match tree to the hash engine, and `--mode-mix` and
`--mode-apm` give the tree engine the parser's modes.

`scripts/run.ps1` runs evaluations in parallel and appends per-class results
to a CSV in `results/`. `scripts/compare.py` compares two runs class by class.
`scripts/number_costs.py` ranks numbers by the bits they cost.

## Findings

- **enwik8: 17,992,619 bytes** with the configuration above, against
  19,755,948 for lpaq1, 18,233,295 for mcm and 17,855,729 for zpaq. cmix
  (14,623,723) is still 19% smaller.
- **Computed numbers** are the most promising idea to carry over to the
  record, which does no arithmetic. Together with content modes, rules learned
  while coding (copies, unit conversions, formulas, and the values a
  percentage can take) save 8% on the census region.
- **Online neural predictors.** Without pretraining, a cheap MLP over hashed
  n-gram embeddings is the best value. A gated linear recurrence fed with the
  same embeddings wins on templated text. Attention-like delta-rule memories
  added nothing on top of the context mixer.
- **Article reordering** is free on this data, because pages can be put back
  in order by sorting on page id. Grouping by category saves 0.9% on enwik8,
  but costs 0.8% on the census region, which is already well ordered.
- **Context trees** from the 2020 engine still pay. On its own the tree engine
  gets 19,228,158 on enwik8, ahead of the hashed core, mostly thanks to a
  dictionary whose codes are paths in a tree of words ordered by usage. As an
  extra input to the full hash stack, its context tree saves 1.8% on enwik8
  and 2.4% on the census region, for about a quarter more time.

Details, numbers and caveats are in [docs/experiments.md](docs/experiments.md).
