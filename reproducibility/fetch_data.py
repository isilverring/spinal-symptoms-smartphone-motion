"""Download the original public Beiwe archive used in the analyses."""
from pathlib import Path
import argparse
import hashlib
import urllib.request

SOURCE_URL = "https://zenodo.org/records/6471045/files/data.zip?download=1"
EXPECTED_BYTES = 747365918
EXPECTED_SHA256 = "2278b94bbb2f70344feb26581aabc527d334fa0276ead95e0eaf3127a0243bf7"
HERE = Path(__file__).resolve().parent

def validate(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return path.stat().st_size == EXPECTED_BYTES and digest.hexdigest() == EXPECTED_SHA256

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-path", type=Path,
                        default=HERE.parent / "reproduction_data" / "beiwe_2022_raw.zip")
    args = parser.parse_args()
    target = args.archive_path.resolve()
    if target.exists():
        if not target.is_file() or not validate(target):
            raise FileExistsError("Existing archive differs from the published study input: " + str(target))
        print("Original Beiwe archive verified: " + str(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Research-Data-Download/1.0"})
    with temporary.open("xb") as output:
        with urllib.request.urlopen(request, timeout=120) as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                output.write(block)
    if not validate(temporary):
        raise ValueError("Downloaded archive failed the size and SHA-256 checks: " + str(temporary))
    temporary.rename(target)
    print("Original Beiwe archive downloaded and verified: " + str(target))

if __name__ == "__main__":
    main()
