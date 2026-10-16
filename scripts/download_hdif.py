
from pathlib import Path
from remotezip import RemoteZip
import random
import time

BASE_URL = "https://zenodo.org/records/16140829/files"
FAKE_URL = f"{BASE_URL}/Fake-img.zip?download=1"
REAL_URL = f"{BASE_URL}/Real-img.zip?download=1"

TARGET = Path("data/HiDF")
COUNT = 150
SEED = 34

(TARGET / "fake").mkdir(parents=True, exist_ok=True)
(TARGET / "real").mkdir(parents=True, exist_ok=True)

with RemoteZip(FAKE_URL) as fake_archive, RemoteZip(REAL_URL) as real_archive:
    fake_files = [
        name for name in fake_archive.namelist()
        if name.lower().endswith(".jpg")
    ]

    real_files = {
        Path(name).stem: name
        for name in real_archive.namelist()
        if name.lower().endswith(".jpg")
    }

    random.Random(SEED).shuffle(fake_files)

    selected = []
    used_bases = set()

    for fake_name in fake_files:
        base_id = Path(fake_name).stem.split("_")[0]

        if base_id in used_bases or base_id not in real_files:
            continue

        selected.append((fake_name, real_files[base_id]))
        used_bases.add(base_id)

        if len(selected) == COUNT:
            break

    if len(selected) < COUNT:
        raise RuntimeError("Not enough matching fake/real pairs found")

    for i, (fake_name, real_name) in enumerate(selected, 1):
        fake_path = TARGET / "fake" / Path(fake_name).name
        real_path = TARGET / "real" / Path(real_name).name

        if not fake_path.exists():
            fake_path.write_bytes(fake_archive.read(fake_name))
            time.sleep(1)

        if not real_path.exists():
            real_path.write_bytes(real_archive.read(real_name))
            time.sleep(1)

        print(f"{i}/{COUNT}: {fake_path.name} | {real_path.name}")
