from pathlib import Path

import pytest
import fasttext

from src.training import (
    train_model,
    create_train_valid_split,
    save_model,
    load_model,
)
from src.models import TrainingResult
from src.exceptions import DataLoadError, InvalidDataError, TrainingError, ModelNotFoundError


def write_fasttext_file(path: Path, lines: list) -> None:
    """Helper to write FastText-formatted training data."""
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(lines)


@pytest.fixture
def sample_fasttext_data():
    """Sample FastText training data."""
    return [
        "__label__5 great product loved it\n",
        "__label__5 excellent quality highly recommend\n",
        "__label__1 terrible waste of money\n",
        "__label__1 very disappointed poor quality\n",
        "__label__3 average nothing special\n",
    ]


def test_train_baseline_model_success(tmp_path: Path, sample_fasttext_data):
    train_file = tmp_path / "train.txt"
    write_fasttext_file(train_file, sample_fasttext_data)
    
    result = train_model(str(train_file), method='baseline', hyperparameters={'epoch': 1}, verbose=0)
    
    assert isinstance(result, TrainingResult)
    assert result.method == 'baseline'
    assert result.model is not None
    assert 'epoch' in result.hyperparameters
    assert result.study is None  # No Optuna study for baseline
    assert 'trained_at' in result.metadata
    # Verify model has expected attributes
    assert hasattr(result.model, 'get_labels')
    labels = result.model.get_labels()
    assert len(labels) > 0


def test_train_baseline_model_missing_file(tmp_path: Path):
    missing_file = tmp_path / "missing.txt"
    
    with pytest.raises(DataLoadError):
        train_model(str(missing_file), method='baseline')


def test_create_train_valid_split_success(tmp_path: Path, sample_fasttext_data):
    input_file = tmp_path / "input.txt"
    train_output = tmp_path / "train.txt"
    valid_output = tmp_path / "valid.txt"
    
    write_fasttext_file(input_file, sample_fasttext_data)
    
    train_path, valid_path = create_train_valid_split(
        str(input_file),
        str(train_output),
        str(valid_output),
        valid_size=0.2,
        random_state=42
    )
    
    assert Path(train_path).exists()
    assert Path(valid_path).exists()
    
    # Check split sizes
    with open(train_path) as f:
        train_lines = f.readlines()
    with open(valid_path) as f:
        valid_lines = f.readlines()
    
    assert len(train_lines) + len(valid_lines) == len(sample_fasttext_data)
    assert len(valid_lines) > 0


def test_create_train_valid_split_invalid_size(tmp_path: Path, sample_fasttext_data):
    input_file = tmp_path / "input.txt"
    write_fasttext_file(input_file, sample_fasttext_data)
    
    with pytest.raises(InvalidDataError):
        create_train_valid_split(
            str(input_file),
            str(tmp_path / "train.txt"),
            str(tmp_path / "valid.txt"),
            valid_size=1.5  # Invalid
        )


def test_create_train_valid_split_missing_file(tmp_path: Path):
    missing_file = tmp_path / "missing.txt"
    
    with pytest.raises(DataLoadError):
        create_train_valid_split(
            str(missing_file),
            str(tmp_path / "train.txt"),
            str(tmp_path / "valid.txt")
        )


def test_save_and_load_model(tmp_path: Path, sample_fasttext_data):
    # Train a simple model
    train_file = tmp_path / "train.txt"
    write_fasttext_file(train_file, sample_fasttext_data)
    
    result = train_model(str(train_file), method='baseline', hyperparameters={'epoch': 1}, verbose=0)
    
    # Save model
    model_path = tmp_path / "model.ftz"
    save_model(result.model, str(model_path))
    
    assert model_path.exists()
    
    # Load model
    loaded_model = load_model(str(model_path))
    
    assert loaded_model is not None
    # Verify loaded model has expected attributes (avoid predict() due to numpy 2.x incompatibility)
    assert hasattr(loaded_model, 'get_labels')
    labels = loaded_model.get_labels()
    assert len(labels) > 0


def test_save_model_with_metadata(tmp_path: Path, sample_fasttext_data):
    train_file = tmp_path / "train.txt"
    write_fasttext_file(train_file, sample_fasttext_data)
    
    result = train_model(str(train_file), method='baseline', hyperparameters={'epoch': 1}, verbose=0)
    
    metadata = {
        "model_type": "baseline",
        "include_title": False,
        "training_samples": 5
    }
    
    model_path = tmp_path / "model.ftz"
    save_model(result.model, str(model_path), metadata=metadata)
    
    # Check metadata file exists
    metadata_path = model_path.with_suffix('.json')
    assert metadata_path.exists()
    
    # Load and verify metadata
    import json
    with open(metadata_path) as f:
        loaded_metadata = json.load(f)
    
    assert loaded_metadata["model_type"] == "baseline"
    assert loaded_metadata["training_samples"] == 5


def test_load_model_not_found(tmp_path: Path):
    missing_model = tmp_path / "missing.ftz"
    
    with pytest.raises(ModelNotFoundError):
        load_model(str(missing_model))
