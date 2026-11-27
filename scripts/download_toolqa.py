"""Restore the 12 ToolQA input files named in the paper input manifest."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DRIVE_ID = "1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    missing = {}
    for line in (ROOT / "toolqa.sha256").read_text().splitlines():
        expected, rel = line.split(None, 1)
        path = ROOT / rel
        if not path.is_file() or sha256(path) != expected:
            missing["/".join(path.parts[-2:])] = (path, expected)
    if not missing:
        print("Verified all ToolQA input files")
        return
    import gdown
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        archive = stage / "toolqa.zip"
        if not gdown.download(id=DRIVE_ID, output=str(archive)):
            raise SystemExit("ToolQA archive download failed")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                key = "/".join(name.split("/")[-2:])
                if key not in missing:
                    continue
                path, expected = missing[key]
                staged = stage / path.name
                with z.open(name) as source, staged.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                if sha256(staged) != expected:
                    raise SystemExit(f"ToolQA checksum mismatch: {key}")
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)
                del missing[key]
        if missing:
            raise SystemExit(f"ToolQA archive is missing {', '.join(missing)}")


if __name__ == "__main__":
    main()
