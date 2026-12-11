"""Compare the released scorer paths on identical native candidates (#225)."""
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

trainer, scorer = map(Path.resolve, map(Path, sys.argv[1:]))


def score(folder, data, *flags):
    start = time.monotonic()
    proc = subprocess.run([scorer, "--gpu", "off", *flags, folder, data],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr + proc.stdout)
    results = json.loads(proc.stdout)
    assert set(results) == {p.stem for p in folder.glob("*.json")}
    for result in results.values():
        assert all(math.isfinite(result[key]) for key in ("score", "error"))
    notes = [line for line in proc.stderr.splitlines() if "[cohort]" in line]
    return results, time.monotonic() - start, notes


def compare(left, right):
    assert left.keys() == right.keys()
    for stem in left:
        for key in ("score", "error"):
            assert math.isclose(left[stem][key], right[stem][key],
                                rel_tol=1e-6), (stem, key, left[stem], right[stem])
    assert sorted(left, key=lambda k: (-left[k]["score"], k)) == sorted(
        right, key=lambda k: (-right[k]["score"], k))


def run(root):
    data = root / "data"
    data.mkdir()
    with (data / "0.bin").open("wb") as output:
        for i in range(32768):
            x = (i % 251 - 125) / 125
            output.write(struct.pack("<ff", x, x * 0.8 + 0.1))
    hidden = [dict(type="hidden", uuid=f"h{i}", bias=i / 256,
                   squash="TANH") for i in range(64)]
    neurons = hidden + [dict(type="output", uuid="output-0", bias=0, squash="IDENTITY")]
    edges = [dict(fromUUID="input-0", toUUID=h["uuid"], weight=0.5 + i / 128)
             for i, h in enumerate(hidden)]
    edges.extend(dict(fromUUID=h["uuid"], toUUID="output-0", weight=0.01)
                 for h in hidden)
    baseline = root / "incumbent.json"
    baseline.write_text(json.dumps(dict(semanticVersion="4.0.0", forwardOnly=True,
                                        input=1, output=1, neurons=neurons, synapses=edges)))
    for mode, args in (("sweep", []), ("blocks", ["--strategies", "neuron"])):
        out = root / mode
        start = time.monotonic()
        subprocess.run([trainer, mode, baseline, data, "--skip-mse", "--seed", "1",
                        "--max-records", "128", "--output-dir", out, *args], check=True)
        setup = time.monotonic() - start
        batch = out / "candidates"
        assert len(list(batch.glob("*.json"))) >= 2
        shutil.copy(baseline, batch)
        pair = out / "pair"
        pair.mkdir()
        shutil.copy(baseline, pair)
        reference = None
        for cohort in (False, True, True, False, False, True):
            scores, elapsed, notes = score(batch, data, *(["--cohort"] if cohort else []))
            if cohort:
                assert any("hosted" in note for note in notes), notes
            if reference is None:
                reference = scores
            compare(reference, scores)
            winner = min((k for k in scores if k != "incumbent"),
                         key=lambda k: (-scores[k]["score"], k))
            shutil.copy(batch / (winner + ".json"), pair / "winner.json")
            verified, verification, _ = score(pair, data)
            gain = verified["winner"]["score"] - verified["incumbent"]["score"]
            total = setup + elapsed + verification
            print(json.dumps(dict(mode=mode, cohort=cohort, setup=setup, screening=elapsed,
                                  verification=verification, seconds=total, winner=winner,
                                  gain=gain, gain_per_hour=(gain if gain > 1e-6 else 0)*3600/total,
                                  notes=notes)), flush=True)
        ordinary, plain_time, _ = score(batch, data, "--cost", "MAE")
        fallback, fallback_time, notes = score(batch, data, "--cost", "MAE", "--cohort")
        compare(ordinary, fallback)
        assert any("fallback" in note for note in notes)
        print(json.dumps(dict(mode=mode, cost="MAE", ordinary=plain_time,
                              fallback=fallback_time, notes=notes)), flush=True)


with tempfile.TemporaryDirectory() as temp:
    run(Path(temp))
