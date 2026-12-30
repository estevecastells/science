"""Checks that what the film says and shows still matches the script and the source data."""
import csv, json, re
from pathlib import Path

VIDEO = Path(__file__).resolve().parents[1]
REPO = VIDEO.parent
LINES = {i: s for sc in json.loads((VIDEO / "src/script.json").read_text())["scenes"] for i, _, s in sc["lines"]}
squash = lambda s: re.sub(r"\s+", " ", s).strip()


def cues():
    for block in (VIDEO / "how-do-you-know.srt").read_text().strip().split("\n\n"):
        _, times, *text = block.split("\n")
        a, b = (sum(float(x) * m for x, m in zip(t.replace(",", ".").split(":"), (3600, 60, 1))) for t in times.split(" --> "))
        yield a, b, " ".join(text)


def test_herb_bars_are_the_published_values():
    # regression: these bars were once placeholder numbers that matched no compound
    src = REPO / "10-urticaria-accessible-interventions-audit/data/processed/chembl_pk_guillotine.csv"
    want = [float(r["oem_oral"]) for r in csv.DictReader(src.open())][:14]
    got = json.loads(re.search(r"HERB_DOSE = (\[.*?\]);", (VIDEO / "src/scenes_b.js").read_text())[1])
    assert got == want and max(got) < 0.1


def test_minimum_wage_dots_are_labelled_as_a_sketch():
    assert "sketch, not real data points" in (VIDEO / "src/scenes_b.js").read_text()


def test_acting_directions_do_not_change_the_words():
    for i, s in json.loads((VIDEO / "src/delivery.json").read_text()).items():
        assert squash(re.sub(r"\[[^\]]*\]", " ", s)) == squash(LINES[i]), i


def test_subtitles_carry_the_whole_script_in_order():
    c = list(cues())
    assert all(a < b for a, b, _ in c) and all(p[1] <= q[0] + 1e-6 for p, q in zip(c, c[1:]))
    assert squash(" ".join(x[2] for x in c)) == squash(" ".join(LINES.values()))
