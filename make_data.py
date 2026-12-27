"""Create data/stories.csv with the 30 data sets of the final comparison."""
from pathlib import Path

from planning import settings as s
from planning.stories import generate_stories, save_stories

if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "data" / "stories.csv"
    save_stories({d: generate_stories(d) for d in s.DATASETS}, path)
    print(f"File saved: {path}")
