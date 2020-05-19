# cmprz

A small context-mixing compressor, written for the
[Hutter Prize](http://prize.hutter1.net/). In 2020 the prize moved to enwik9,
the first 10^9 bytes of English Wikipedia. The record to beat is
[phda9](https://mattmahoney.net/dc/text.html#1165) 1.8: 116,673,681 bytes for
archive plus decompressor.

PAQ-style compressors keep their context statistics in hash tables. cmprz uses
trees instead:

- **Context tree.** Every context that has occurred is a node, so the
  statistics are exact. A context grows one byte deeper each time it repeats,
  up to 32 bytes.
- **Context tree weighting.** Each node counts the bytes that followed it. The
  counts give a KT estimate for each bit, and CTW weighs the estimates along
  the path, from the deepest node up.
- **Match tree.** The longest earlier repeat comes from a binary search tree of
  past positions, as in LZ77 match finders.
- **Word tree.** A first pass builds a dictionary of up to 16,384 words, merged
  bottom-up by the words around them. A word's two code bytes are its path in
  that tree, so the first bits say what kind of word comes next.

A gated mixer and an APM combine the estimates.

## Build

From an x64 Visual Studio developer prompt:

```
cmake -S . -B build -G Ninja
cmake --build build
```

## Use

```
cmprz c IN OUT   compress
cmprz d IN OUT   decompress
```

The context tree is capped at 4 GB and stops growing when it is full.

## Results

- **enwik8: 19,228,086 bytes** (1.538 bits per byte). lpaq1 gets 19,755,948
  and phda9 1.8 gets 15,010,414.
- Coding takes about 9 µs per byte, in both directions.
- The order of the word tree matters. On the first 10 MB of enwik8, the
  dictionary ordered by usage saves 1.9% against no dictionary; the same words
  in random order cost 0.5% more than no dictionary.
