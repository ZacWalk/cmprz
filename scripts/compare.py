"""Compares per-class compressed sizes between two evaluation tags.

usage: python scripts/compare.py results/dev.csv BASE_TAG OTHER_TAG [file-substring]
"""
import csv
import sys
from collections import defaultdict


def load(path):
    rows = defaultdict(dict)  # (tag, file) -> class -> (bytes, bits)
    with open(path, newline='') as f:
        for tag, file, cls, nbytes, bits in csv.reader(f):
            rows[(tag, file)][cls] = (int(nbytes), float(bits))
    return rows


def main():
    path, base, other = sys.argv[1:4]
    filt = sys.argv[4] if len(sys.argv) > 4 else ''
    rows = load(path)
    for (tag, file), classes in rows.items():
        if tag != base or filt not in file or (other, file) not in rows:
            continue
        cmp = rows[(other, file)]
        total = sum(b for c, (_, b) in classes.items() if c != 'total')
        print(f'{file}: {base} -> {other}')
        print(f'{"class":16} {"bytes":>11} {base:>12} {other:>12} {"saved":>9} {"saved%":>7} {"of total":>8}')
        # Rows without input bytes but with bits, such as the tree engine's word list, are shown too.
        items = []
        for c in dict.fromkeys(list(classes) + list(cmp)):
            (n, b), (n2, b2) = classes.get(c, (0, 0.0)), cmp.get(c, (0, 0.0))
            if c != 'total' and (n or n2 or b or b2):
                items.append((c, max(n, n2), b, b2))
        items.sort(key=lambda it: it[2] - it[3], reverse=True)
        for c, n, b, b2 in items:
            pct = f'{100 * (b - b2) / b:6.2f}%' if b else '      -'
            print(f'{c:16} {n:11d} {b / 8:12.0f} {b2 / 8:12.0f} {(b - b2) / 8:9.0f} '
                  f'{pct} {100 * (b - b2) / total:7.2f}%')
        t1, t2 = classes['total'][1], cmp['total'][1]
        print(f'{"total":16} {classes["total"][0]:11d} {t1 / 8:12.0f} {t2 / 8:12.0f} {(t1 - t2) / 8:9.0f} '
              f'{100 * (t1 - t2) / t1:6.2f}%\n')


if __name__ == '__main__':
    main()
