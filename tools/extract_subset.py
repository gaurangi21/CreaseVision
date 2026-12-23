"""Extract only the selected player folders from the Kaggle archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

PLAYERS = {
    "Virat Kohli": "Virat Kohli", "Rohit Sharma": "Rohit Sharma",
    "Jasprit Bumrah": "Jasprit Bumrah", "M.S. Dhoni1": "MS Dhoni",
    "Hardik Pandya": "Hardik Pandya", "Ravindra Jadeja": "Ravindra Jadeja",
    "Rishabh Pant": "Rishabh Pant", "Shubman Gill": "Shubman Gill",
    "KL Rahul": "KL Rahul", "Smriti Mandhana": "Smriti Mandhana",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "data" / "players"
    count = 0
    with ZipFile(args.archive) as archive:
        for item in archive.infolist():
            parts = Path(item.filename).parts
            if len(parts) != 3 or parts[0] != "indian cricketer" or parts[1] not in PLAYERS:
                continue
            if Path(parts[2]).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            dest = target / PLAYERS[parts[1]] / Path(parts[2]).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(archive.read(item))
                count += 1
    print(f"Extracted {count} new images to {target}")

if __name__ == "__main__":
    main()
