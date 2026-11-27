"""Restore the paper input files from pinned Hub revisions and check their digests."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "sra-bench": ("WeihangSu/SRA-Bench", "6143f2634eb284955ce312213bac24b582d039f3", ""),
    "skillret": ("ThakiCloud/SKILLRET", "a050ad233a504a43135bafe8cdf45574052b5729", "data/"),
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dataset", choices=SOURCES)
    args = parser.parse_args()
    for line in (ROOT / "data.sha256").read_text().splitlines():
        expected, name = line.split(None, 1)
        dataset, relative = name.split("/", 1)
        if args.dataset and args.dataset != dataset:
            continue
        target = args.directory / name
        if target.is_file() and checksum(target) == expected:
            print("OK", name)
            continue
        if args.verify_only:
            raise SystemExit(f"Missing file or SHA-256 mismatch: {target}")
        from huggingface_hub import hf_hub_download
        repo, revision, prefix = SOURCES[dataset]
        source = hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision,
                                 filename=prefix + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            staged = Path(temp.name)
        try:
            shutil.copyfile(source, staged)
            if checksum(staged) != expected:
                raise SystemExit(f"Upstream SHA-256 mismatch: {repo}@{revision}/{prefix}{relative}")
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)
        print("Restored", name)


if __name__ == "__main__":
    main()
