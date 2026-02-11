from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import (
    load_csv_raw_data,
    load_fasttext_formatted_txt,
    preprocess_text,
    format_fasttext_label,
    combine_text_with_title,
    combine_text_only,
    prepare_csv_for_fasttext,
    export_fasttext_file,
)
from src.exceptions import DataLoadError, InvalidDataError


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)


def test_load_csv_raw_data_success(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    df = pd.DataFrame(
        {
            "score": [5, 1],
            "title": ["Great", "Bad"],
            "text": ["Loved it", "Hated it"],
        }
    )
    write_csv(csv_path, df)

    loaded = load_csv_raw_data(str(csv_path))
    assert list(loaded.columns) == ["score", "title", "text"]
    assert len(loaded) == 2


def test_load_csv_raw_data_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"
    with pytest.raises(DataLoadError):
        load_csv_raw_data(str(missing_path))


def test_load_csv_raw_data_empty_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("score,title,text\n", encoding="utf-8")

    with pytest.raises(InvalidDataError):
        load_csv_raw_data(str(csv_path))


def test_load_fasttext_formatted_txt_success(tmp_path: Path) -> None:
    txt_path = tmp_path / "train.txt"
    txt_path.write_text("__label__5 great product\n__label__1 bad product\n", encoding="utf-8")

    lines = load_fasttext_formatted_txt(str(txt_path))
    assert lines == ["__label__5 great product\n", "__label__1 bad product\n"]


def test_load_fasttext_formatted_txt_empty(tmp_path: Path) -> None:
    txt_path = tmp_path / "empty.txt"
    txt_path.write_text("", encoding="utf-8")

    with pytest.raises(InvalidDataError):
        load_fasttext_formatted_txt(str(txt_path))


def test_preprocess_text_normalizes() -> None:
    text = "This is  AMAZING!!!  "
    assert preprocess_text(text) == "this is amazing"


def test_preprocess_text_handles_non_string() -> None:
    assert preprocess_text(123) == "123"


def test_format_fasttext_label() -> None:
    scores = pd.Series([1, 2, 5])
    labels = format_fasttext_label(scores)
    assert labels.tolist() == ["__label__negative", "__label__negative", "__label__positive"]


def test_combine_text_with_title_success() -> None:
    df = pd.DataFrame(
        {
            "score": ["__label__5"],
            "title": ["Great product"],
            "text": ["Loved it"],
        }
    )
    combined = combine_text_with_title(df)
    assert combined.loc[0, "combined"] == "__label__5 Great product Loved it"


def test_combine_text_with_title_missing_column() -> None:
    df = pd.DataFrame({"score": ["__label__5"], "text": ["Loved it"]})
    with pytest.raises(InvalidDataError):
        combine_text_with_title(df)


def test_combine_text_only_success() -> None:
    df = pd.DataFrame({"score": ["__label__1"], "text": ["Bad"]})
    combined = combine_text_only(df)
    assert combined.loc[0, "combined"] == "__label__1 Bad"


def test_combine_text_only_missing_column() -> None:
    df = pd.DataFrame({"score": ["__label__1"], "title": ["Bad"]})
    with pytest.raises(InvalidDataError):
        combine_text_only(df)


def test_prepare_csv_for_fasttext_with_title(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    df = pd.DataFrame(
        {
            "score": [5],
            "title": ["Great"],
            "text": ["Loved it"],
        }
    )
    write_csv(csv_path, df)

    prepared = prepare_csv_for_fasttext(str(csv_path), include_title=True, preprocess=True)
    assert prepared.loc[0, "combined"].startswith("__label__positive ")
    assert prepared.loc[0, "combined"] == "__label__positive great loved it"


def test_prepare_csv_for_fasttext_without_title(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    df = pd.DataFrame(
        {
            "score": [1],
            "title": ["Bad"],
            "text": ["Not good"],
        }
    )
    write_csv(csv_path, df)

    prepared = prepare_csv_for_fasttext(str(csv_path), include_title=False, preprocess=False)
    assert prepared.loc[0, "combined"] == "__label__negative Not good"


def test_prepare_csv_for_fasttext_drops_neutral(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    df = pd.DataFrame(
        {
            "score": [3],
            "title": ["Neutral"],
            "text": ["Meh"],
        }
    )
    write_csv(csv_path, df)

    with pytest.raises(InvalidDataError):
        prepare_csv_for_fasttext(str(csv_path), include_title=False, preprocess=True)


def test_export_fasttext_file_success(tmp_path: Path) -> None:
    out_path = tmp_path / "train.txt"
    df = pd.DataFrame({"combined": ["__label__5 great", "__label__1 bad"]})

    export_fasttext_file(df, str(out_path))

    content = out_path.read_text(encoding="utf-8").splitlines()
    assert content == ["__label__5 great", "__label__1 bad"]


def test_export_fasttext_file_missing_column() -> None:
    df = pd.DataFrame({"text": ["__label__5 great"]})
    with pytest.raises(InvalidDataError):
        export_fasttext_file(df, "unused.txt")


def test_export_fasttext_file_empty_df() -> None:
    df = pd.DataFrame({"combined": []})
    with pytest.raises(InvalidDataError):
        export_fasttext_file(df, "unused.txt")
