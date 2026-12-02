"""Ranks the numbers in a file by the bits a model spent on them, grouped by the
20 characters before each number (digits collapsed to '#').

usage: python scripts/number_costs.py DATA COSTS [top]
COSTS is the float32-per-byte file written by `cmprz e DATA --costs=COSTS`.
"""
import array
import re
import sys
from collections import defaultdict


def main():
    data_path, costs_path = sys.argv[1:3]
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    text = open(data_path, 'rb').read()
    costs = array.array('f')
    costs.frombytes(open(costs_path, 'rb').read())
    groups = defaultdict(lambda: [0, 0.0, b''])
    for m in re.finditer(rb'(?<![A-Za-z0-9.,])\d[\d,]*(?:\.\d+)?', text):
        s, e = m.span()
        ctx = re.sub(rb'\d+', b'#', text[max(0, s - 40):s])[-20:]
        g = groups[ctx]
        g[0] += 1
        g[1] += sum(costs[s:e])
        g[2] = m.group()
    total = sum(costs) / 8
    numbers = sum(g[1] for g in groups.values()) / 8
    print(f'total {total:,.0f} bytes; numbers {numbers:,.0f} bytes ({100 * numbers / total:.1f}%)')
    print(f'{"bytes":>8} {"count":>6} {"bits/num":>8}  context -> example')
    for ctx, (n, bits, ex) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:top]:
        print(f'{bits / 8:8,.0f} {n:6d} {bits / n:8.1f}  {ctx.decode("utf-8", "replace")!r} -> {ex.decode()}')


if __name__ == '__main__':
    main()
