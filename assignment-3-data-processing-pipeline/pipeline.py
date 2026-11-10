from pathlib import Path
import pandas as pd

INPUT_FILE = Path("students_messy.csv")
OUTPUT_FILE = Path("students_clean.csv")


def load(file_path=INPUT_FILE):
    """Load student records from a CSV file."""
    return pd.read_csv(file_path)


def clean(data):
    """Clean whitespace, invalid values, missing required data, and duplicate IDs."""
    cleaned = data.copy()

    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    for column in ["age", "marks"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["student_id", "age", "marks"])
    cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first")
    cleaned = cleaned[
        cleaned["age"].between(0, 120) & cleaned["marks"].between(0, 100)
    ]
    return cleaned.reset_index(drop=True)


def add_features(data):
    """Add age_group and result columns to the cleaned data."""
    featured = data.copy()
    featured["age_group"] = featured["age"].apply(
        lambda age: "Adult" if age >= 18 else "Minor"
    )
    featured["result"] = featured["marks"].apply(
        lambda mark: "Pass" if mark >= 50 else "Fail"
    )
    return featured


def main():
    students = load()
    students_clean = clean(students)
    students_featured = add_features(students_clean)
    students_featured.to_csv(OUTPUT_FILE, index=False)
    print(f"Input rows: {len(students)}")
    print(f"Clean rows: {len(students_clean)}")
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Output shape: {students_featured.shape}")
    print(students_featured)


if __name__ == "__main__":
    main()
