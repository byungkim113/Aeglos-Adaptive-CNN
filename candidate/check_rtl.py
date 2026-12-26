"""Four classes, two views each, through Icarus RTL with the candidate ROMs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "sim")]
import field
from zoom import views
from check_rehearsal import check


def check_pair(index, samples):
    name = f"field_candidate_{index}"
    check(name, HERE / "params.json", samples)
    for file in ("cnn_cfg.vh", "w.mem", "hw.mem", "q.mem"):
        actual = (field.lab.OUT / name / file).read_bytes()
        expected = (HERE / "gen" / file).read_bytes()
        if actual.replace(b"\r\n", b"\n") != expected.replace(b"\r\n", b"\n"):
            raise ValueError(f"regenerated {file} differs from candidate")


if __name__ == "__main__":
    field.checked()
    rows = field.rows("test")
    selected = [next(r for r in rows if r["label"] == c) for c in field.lab.CLASSES]
    print("Observations", [r["observation"] for r in selected], flush=True)
    field.lab.OUT.mkdir(parents=True, exist_ok=True)
    pairs = [list(views(im)) for im in field.originals(selected)]
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(check_pair, range(len(pairs)), pairs):
            pass
