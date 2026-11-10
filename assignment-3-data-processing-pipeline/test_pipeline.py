import pandas as pd
from pipeline import clean


def test_clean_removes_duplicate_and_strips_whitespace():
    messy_data = pd.DataFrame({
        "student_id": [101, 102, 102, 103],
        "name": [" Ayesha ", "Bilal ", "Bilal duplicate", " Sara"],
        "age": [19, 17, 17, 21],
        "marks": [85, 42, 42, 67],
    })

    result = clean(messy_data)

    assert len(result) == 3
    assert result["student_id"].is_unique
    assert result.loc[0, "name"] == "Ayesha"
    assert list(result.columns) == ["student_id", "name", "age", "marks"]
