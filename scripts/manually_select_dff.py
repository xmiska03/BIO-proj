from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
import random

SOURCE = Path("data_raw/DeepFakeFace_raw")
TARGET = Path("data/DeepFakeFace")
SEED = 38

GROUPS = [
    ("wiki", "real", 150),
    ("text2img", "fake/text2img", 50),
    ("inpainting", "fake/inpainting", 50),
    ("insight", "fake/insight", 50),
]

plt.ion()
fig, ax = plt.subplots(figsize=(8, 8))
plt.show(block=False)

for archive_name, folder, count in GROUPS:
    output = TARGET / folder
    output.mkdir(parents=True, exist_ok=True)

    accepted = sum(
        p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        for p in output.iterdir()
    )

    if accepted >= count:
        print(f"{folder}: already completed ({accepted}/{count})")
        continue

    with ZipFile(SOURCE / f"{archive_name}.zip") as archive:
        files = [
            f for f in archive.namelist()
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        random.Random(f"{SEED}-{archive_name}").shuffle(files)

        for name in files:
            if (output / Path(name).name).exists():
                continue

            data = archive.read(name)
            image = Image.open(BytesIO(data))

            ax.clear()
            ax.imshow(image)
            ax.axis("off")
            ax.set_title(f"{folder}: {accepted}/{count}")
            plt.pause(0.1)

            answer = input("Accept? [y/n/q]: ").strip().lower()

            if answer == "q":
                plt.close()
                quit()

            if answer == "y":
                (output / Path(name).name).write_bytes(data)
                accepted += 1

            if accepted >= count:
                break

        print(f"{folder}: {accepted}/{count} selected")

plt.close()