"""Download the ToolQA files used by the agent evaluation."""
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DRIVE_ID = "1zRbHzPW2x4dDcfmphBWlan8cxUCRNmqk"
CORPUS_DIR = ROOT / "external/SR-Agents/data/external/toolqa/external_corpus"
CORPUS_FILES = (
    "agenda/agenda_descriptions_merged.jsonl",
    "airbnb/Airbnb_Open_Data.csv",
    "coffee/coffee_price.csv",
    "dblp/author2id_dict.pkl",
    "dblp/author_net.pkl",
    "dblp/id2author_dict.pkl",
    "dblp/id2title_dict.pkl",
    "dblp/paper_net.pkl",
    "dblp/title2id_dict.pkl",
    "flights/Combined_Flights_2022.csv",
    "scirex/Preprocessed_Scirex.jsonl",
    "yelp/yelp_academic_dataset_business.json",
)


def main():
    missing = {}
    for relative in CORPUS_FILES:
        path = CORPUS_DIR / relative
        if not path.is_file() or path.stat().st_size == 0:
            missing[relative] = path
    if not missing:
        print("All required ToolQA files are present")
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
                path = missing[key]
                staged = stage / path.name
                with z.open(name) as source, staged.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                if staged.stat().st_size == 0:
                    raise SystemExit(f"ToolQA archive contains an empty file: {key}")
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)
                del missing[key]
        if missing:
            raise SystemExit(f"ToolQA archive is missing {', '.join(missing)}")


if __name__ == "__main__":
    main()
