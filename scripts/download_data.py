"""Restore the paper input files from pinned Hub revisions."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "sra-bench": ("WeihangSu/SRA-Bench", "6143f2634eb284955ce312213bac24b582d039f3", ""),
    "skillret": ("ThakiCloud/SKILLRET", "a050ad233a504a43135bafe8cdf45574052b5729", "data/"),
}
INPUT_FILES = {
    "sra-bench": (
        "corpus/corpus.json",
        "instances/bigcodebench.json",
        "instances/champ.json",
        "instances/logicbench.json",
        "instances/medcalcbench.json",
        "instances/theoremqa.json",
        "instances/toolqa.json",
    ),
    "skillret": (
        "qrels/test.jsonl",
        "queries/test.jsonl",
        "skills/test.jsonl",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--verify-only", action="store_true", help="Check that the required files are present and nonempty.")
    parser.add_argument("--dataset", choices=SOURCES)
    args = parser.parse_args()
    datasets = (args.dataset,) if args.dataset else SOURCES
    for dataset in datasets:
        repo, revision, prefix = SOURCES[dataset]
        for relative in INPUT_FILES[dataset]:
            target = args.directory / dataset / relative
            if target.is_file() and target.stat().st_size > 0:
                print("OK", target)
                continue
            if args.verify_only:
                raise SystemExit(f"Required file missing or empty: {target}")

            from huggingface_hub import hf_hub_download

            source = hf_hub_download(
                repo_id=repo, repo_type="dataset", revision=revision,
                filename=prefix + relative,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                staged = Path(temp.name)
            try:
                shutil.copyfile(source, staged)
                if staged.stat().st_size == 0:
                    raise SystemExit(f"Downloaded an empty file: {repo}@{revision}/{prefix}{relative}")
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)
            print("Restored", target)


if __name__ == "__main__":
    main()
