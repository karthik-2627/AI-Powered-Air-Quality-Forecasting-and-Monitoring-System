"""Regenerate the included synthetic hourly dataset."""

from pathlib import Path

from air_quality import make_sample_data


if __name__ == "__main__":
    destination = Path(__file__).parent / "data" / "sample_air_quality.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    make_sample_data().to_csv(destination, index=False)
    print(f"Wrote {destination}")
