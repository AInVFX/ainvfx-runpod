#!/usr/bin/env python3
"""Run one part of the tests, so that CI runs the parts side by side. Standard library only, Python 3.8 or newer.

    python tests/shard.py 2 6                      # part 2 of 6, of every test
    python tests/shard.py 1 5 test_pod test_repo   # part 1 of 5, of these modules only
    python tests/shard.py --plan 6                 # print each part's tests and seconds; run nothing
    python tests/shard.py --record                 # run every test and write tests/durations.json

Without a module name, the tests are those of every test_*.py in this folder, as `python -m unittest discover -s tests`
finds them. The parts are a split of those tests: every test is in exactly one part (tests/test_repo.py checks it).

The split is by time. tests/durations.json holds the seconds each test took in one whole run. The longest tests are
placed first, each in the part that is the shortest so far, so the parts end up close in length. A test the file does
not know counts as the median of the others: a new test lands in some part without any edit here. Run `--record` from
time to time, or after adding many tests, to bring the file up to date.
"""
import json
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
DURATIONS = os.path.join(HERE, "durations.json")


def test_ids(modules):
    """The id of every test of these modules (or of every test_*.py here), in the loader's order."""
    sys.path.insert(0, HERE)
    loader = unittest.TestLoader()
    names = modules or sorted(f[:-3] for f in os.listdir(HERE) if f.startswith("test_") and f.endswith(".py"))
    ids = []

    def walk(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                walk(item)
            else:
                ids.append(item.id())
    for name in names:
        walk(loader.loadTestsFromName(name))
    if loader.errors:
        sys.exit("a test module does not load:\n" + "\n".join(loader.errors))
    return ids


def read_durations():
    try:
        with open(DURATIONS, encoding="utf-8") as f:
            return {k: float(v) for k, v in json.load(f).items() if not k.startswith("_")}
    except (OSError, ValueError):
        return {}


def plan(ids, parts, durations=None):
    """`parts` lists of test ids, close in total time: each test once, in the loader's order inside a part."""
    durations = read_durations() if durations is None else durations
    known = sorted(durations[i] for i in ids if i in durations)
    median = known[len(known) // 2] if known else 1.0
    cost = {i: durations.get(i, median) for i in ids}
    order = {i: n for n, i in enumerate(ids)}
    out = [[] for _ in range(parts)]
    total = [0.0] * parts
    for i in sorted(ids, key=lambda i: (-cost[i], order[i])):
        k = total.index(min(total))
        out[k].append(i)
        total[k] += cost[i]
    return [sorted(p, key=order.get) for p in out], total


class Timed(unittest.TextTestResult):
    """A text result that also keeps how long each test took."""
    seconds = {}

    def startTest(self, test):
        self._t0 = time.time()
        super().startTest(test)

    def stopTest(self, test):
        super().stopTest(test)
        Timed.seconds[test.id()] = round(time.time() - self._t0, 1)


def run(ids):
    suite = unittest.TestLoader().loadTestsFromNames(ids)
    result = unittest.TextTestRunner(verbosity=2, resultclass=Timed).run(suite)
    return result.wasSuccessful()


def main(argv):
    if argv[:1] == ["--record"]:
        ids = test_ids(argv[1:])
        ok = run(ids)
        if ok:
            data = {"_about": "Seconds each test took in one whole run, written by `python tests/shard.py --record`. "
                              "tests/shard.py splits the tests into parts of equal time with it."}
            data.update(sorted(Timed.seconds.items()))
            with open(DURATIONS, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
                f.write("\n")
            print("wrote", DURATIONS)
        return 0 if ok else 1
    if argv[:1] == ["--plan"] and len(argv) >= 2 and argv[1].isdigit() and int(argv[1]) >= 1:
        ids = test_ids(argv[2:])
        parts, total = plan(ids, int(argv[1]))
        for n, (p, t) in enumerate(zip(parts, total), 1):
            print("part {} of {}: {} tests, {:.0f} s".format(n, len(parts), len(p), t))
            for i in p:
                print("   ", i)
        return 0
    if len(argv) >= 2 and argv[0].isdigit() and argv[1].isdigit() and 1 <= int(argv[0]) <= int(argv[1]):
        ids = test_ids(argv[2:])
        parts, total = plan(ids, int(argv[1]))
        mine = parts[int(argv[0]) - 1]
        print("part {} of {}: {} of {} tests, about {:.0f} s".format(argv[0], argv[1], len(mine), len(ids),
                                                                    total[int(argv[0]) - 1]))
        sys.stdout.flush()
        if not mine:
            return 0
        return 0 if run(mine) else 1
    sys.exit(__doc__.split("\n\n")[1])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
