from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import get_config_value, resolve_path
from src.utils.logging import get_logger


logger = get_logger(__name__)


def prepare_bird_images(max_classes: int, max_images_per_class: int) -> None:
    archive = resolve_path(get_config_value("paths.bird_archive"))
    output_dir = resolve_path(get_config_value("paths.bird_train_dir"))
    output_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        logger.warning("Bird archive not found: %s", archive)
        return

    class_counts: dict[str, int] = defaultdict(int)
    selected_classes: list[str] = []

    with zipfile.ZipFile(archive) as zf:
        image_names = [
            name
            for name in zf.namelist()
            if name.startswith("bird_train/") and name.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        for name in image_names:
            parts = name.split("/")
            if len(parts) < 3:
                continue
            class_name = parts[1]
            if class_name not in selected_classes:
                if len(selected_classes) >= max_classes:
                    continue
                selected_classes.append(class_name)
            if class_name not in selected_classes:
                continue
            if class_counts[class_name] >= max_images_per_class:
                continue

            target_dir = output_dir / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / Path(name).name
            if not target_path.exists():
                with zf.open(name) as src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            class_counts[class_name] += 1

    logger.info("Prepared bird image sample: %s", dict(class_counts))


def prepare_weather(rows: int) -> None:
    archive = resolve_path(get_config_value("paths.weather_archive"))
    output = resolve_path(get_config_value("paths.weather_csv"))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        logger.warning("Weather archive not found: %s", archive)
        return

    with zipfile.ZipFile(archive) as zf, output.open("w", newline="", encoding="utf-8") as out:
        with zf.open("asia.csv") as raw:
            decoded = (line.decode("utf-8") for line in raw)
            reader = csv.reader(decoded)
            writer = csv.writer(out)
            header = next(reader)
            writer.writerow(header)
            written = 0
            for record in reader:
                if "IN" in record:
                    writer.writerow(record)
                    written += 1
                if written >= rows:
                    break
    logger.info("Prepared weather sample at %s", output)


def prepare_ebird(rows: int) -> None:
    archive = resolve_path(get_config_value("paths.ebird_archive"))
    output = resolve_path(get_config_value("paths.ebird_csv"))
    output.parent.mkdir(parents=True, exist_ok=True)
    member = "0086343-230224095556074/0086343-230224095556074.csv"
    keep_columns = [
        "eventDate",
        "individualCount",
        "decimalLatitude",
        "decimalLongitude",
        "stateProvince",
        "scientificName",
        "locality",
    ]

    if not archive.exists():
        logger.warning("eBird archive not found: %s", archive)
        return

    with zipfile.ZipFile(archive) as zf, output.open("w", newline="", encoding="utf-8") as out:
        with zf.open(member) as raw:
            decoded = (line.decode("utf-8", errors="replace") for line in raw)
            reader = csv.DictReader(decoded, delimiter="\t")
            writer = csv.DictWriter(out, fieldnames=keep_columns)
            writer.writeheader()
            written = 0
            for record in reader:
                if record.get("countryCode") != "IN":
                    continue
                writer.writerow({col: record.get(col, "") for col in keep_columns})
                written += 1
                if written >= rows:
                    break
    logger.info("Prepared eBird sample at %s", output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare sampled local datasets")
    parser.add_argument("--sample", action="store_true", help="Use config sampling limits")
    parser.add_argument("--max-classes", type=int, default=get_config_value("data_prep.max_classes", 12))
    parser.add_argument(
        "--max-images-per-class",
        type=int,
        default=get_config_value("data_prep.max_images_per_class", 25),
    )
    parser.add_argument("--weather-rows", type=int, default=get_config_value("data_prep.weather_rows", 75000))
    parser.add_argument("--ebird-rows", type=int, default=get_config_value("data_prep.ebird_rows", 100000))
    args = parser.parse_args()

    prepare_bird_images(args.max_classes, args.max_images_per_class)
    prepare_weather(args.weather_rows)
    prepare_ebird(args.ebird_rows)


if __name__ == "__main__":
    main()
