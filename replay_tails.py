"""Replay EllaMind GSM8K-Platinum reference solutions and controlled numeric probes.

Run from the Aleph-Alpha-Research/eval-framework checkout to test, with its
dependencies installed. The reference revision is dfaedbbe00bbd22e820be7adf3785f4f446fc5f6.
Setup uses curl. The project also imports NLTK code which expects punkt_tab
to have been downloaded or provisioned in NLTK_DATA.

    python /path/to/replay_tails.py --download
    PYTHONPATH=src:. HF_HUB_OFFLINE=1 python /path/to/replay_tails.py

By default, inputs are stored next to the script under data/. Run the second
command again from the other checkout. Only counts are printed. StubLlm returns
a supplied answer verbatim, with no inference or model download.

The reference check uses the dataset's own worked solution text as the entire
completion. It does not append the separate final-answer line. We independently
select solutions whose last number ends in .0, .00, ,0 or ,00 and matches the
integer target. We also check .000 and ,000 tails representing thousands.
These are worked references and synthetic controls, not model predictions.

For every multi-digit reference, insert a separator before the last digit to
submit one tenth of the target. For all references with at least four digits,
also check both conventional thousands formats. The task explicitly treats
1.000 and 1,000 as 1000. Counts refer to rows across translations.
"""

import argparse
import hashlib
import re
import subprocess
from collections import Counter
from pathlib import Path

REVISION = "5cc3c131feb98f4c61d45915666370f4f397ee0b"
ORIGIN = f"https://huggingface.co/datasets/ellamind/gsm8k-platinum-multilingual/resolve/{REVISION}"
DIGESTS = {
    "ces": "1ce520420b640d7bffff7eac122376b2743749ce3b5e3f9c0e512d8a90293a52",
    "dan": "6dce2e9d047865535be1e83b64bf86f081fb534432a3d46315b120efbdd48eec",
    "deu": "31a18b49f1e123488f56d3c5b4aea464587164ae0e28637d1ac7accfcd4d78e5",
    "fin": "2e3e51abec4b8979d3acbf1656453463e6f2d7fd2d234dabc967c06334f3db73",
    "fra": "aa08f84c21089f19b1917e40baf122e0e248793d7187a2c6f141070a227f58a8",
    "ita": "02a1967961acdee98fe09577248b24853c22552ea1028ba4fa146917a12e0566",
    "nld": "7c22a75bda6f9e13ed78b862945711d2e3b4ae97bbab43ef5fab6fc465bbf314",
    "pol": "25cd98b43ff11a1edbb48443d8b33cd570ca5b9ea687145017aa1368e8fc739e",
    "spa": "b1e641c6f3561a877ecc53c00cdbe2e887176ee364a47d9ddc30a2c105cdfe1f",
}


def check_files(folder, download):
    if download:
        folder.mkdir(exist_ok=True, parents=True)
    for config, expected in DIGESTS.items():
        path = folder / f"{config}.parquet"
        if download and not path.exists():
            url = f"{ORIGIN}/{config}/test-00000-of-00001.parquet"
            subprocess.run(["curl", "-fsSL", url, "-o", str(path)], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def audit(folder):
    import pyarrow.parquet as pq

    import eval_framework.tasks  # noqa: F401 -- register benchmark dependencies first
    from eval_framework.benchmarks.gsm8k_ellamind import (
        _FINAL_ANSWER_LINE,
        _LANGUAGES,
        gsm8k_ellamind_platinum,
    )
    from eval_framework.benchmarks.utils.ellamind_languages import ellamind_language
    from eval_framework.tasks.task_style import question_cue_text
    from tests.tests_eval_framework.benchmarks.utils import DatasetStub, StubLlm

    def audit_language(language):
        config = ellamind_language(language).config
        rows = pq.read_table(folder / f"{config}.parquet").to_pylist()
        benchmark = gsm8k_ellamind_platinum(language, dataset=DatasetStub({"test": rows}))
        task = benchmark.create(num_fewshot=0, custom_subjects=[config], custom_hf_revision=None, seed=42)
        metric = next(m for m in benchmark.metrics() if m.display_name() == "Accuracy Completion")
        samples = list(task.iterate_result_candidates(len(rows), repeats=1))
        prefix, _ = question_cue_text(ellamind_language(language).language)
        by_prompt = {f"{prefix}{row['question']}\n": row for row in rows}
        assert len(by_prompt) == len(rows) == len(samples)

        def score(sample, number):
            return score_text(sample, _FINAL_ANSWER_LINE[language].format(answer=number))

        def score_text(sample, text):
            (completion,) = task.generate_completions(StubLlm(text), [sample])
            accumulator = metric.accumulator()
            accumulator.prepare([completion])
            (result,) = accumulator.calculate(completion)
            assert result.value in (0, 1)
            return int(result.value)

        counts = Counter()
        for sample in samples:
            truth = sample.ground_truth
            assert re.fullmatch(r"-?\d+", truth)
            row = by_prompt.pop(sample.messages[0].content)
            assert truth == row["final_answer"].replace(",", "")

            # Pair by full prompt. Inspect the last numeric token independently of the scorer.
            solution = row["solution"]
            tail = re.search(r"(?<![\d.,])([-+]?\d+)([.,])(0{1,3})\D*\Z", solution)
            if tail:
                whole, mark, zeros = tail.groups()
                if len(zeros) == 3:
                    assert int(whole) * 1000 == int(truth)
                    key = "thousands"
                else:
                    assert int(whole) == int(truth)
                    key = "zero_fraction"
                counts[key] += 1
                counts[key + "_correct"] += score_text(sample, solution)
                counts[key + ("_dot" if mark == "." else "_comma")] += 1

            counts["rows"] += 1
            counts["integer"] += score(sample, truth)
            if abs(int(truth)) >= 10:
                counts["multidigit"] += 1
                for mark in ",.":
                    counts[f"decimal{mark}"] += score(sample, truth[:-1] + mark + truth[-1])
            if abs(int(truth)) >= 1000:
                counts["fourplus"] += 1
                for mark in ",.":
                    counts[f"grouped{mark}"] += score(sample, format(int(truth), ",").replace(",", mark))
        return counts

    totals = Counter()
    for language in _LANGUAGES:
        counts = audit_language(language)
        print(language, dict(counts))
        totals.update(counts)
    print("all", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download and verify the files, then exit")
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use standard Python with assertions enabled.")
    check_files(args.folder, args.download)
    if not args.download:
        audit(args.folder)
