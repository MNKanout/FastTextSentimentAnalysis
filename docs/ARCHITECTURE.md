# Architecture Overview
## High-Level Pipeline Overview

The project follows a modular machine learning workflow:

Raw CSV Data
   ↓
Preprocessing (cleaning, normalization, formatting for FastText)
   ↓
Training (baseline | autotune | optuna workflows)
   ↓
Evaluation (metrics computation, model comparison, reporting)
   ↓
Saved models and experiment results

Each stage is implemented as an independent module to enable reuse, testing, and experimentation flexibility.

This document describes implementation-level details intended to support maintainability and reproducibility. For a conceptual overview of the workflow, refer to the high-level pipeline diagram above.

## Data Workflows

The preprocessing module supports two distinct workflows (now binary labels by default):

### Workflow 1: Raw CSV Data Processing
```
Raw CSV Data (score, title, text)
    ↓
[LOAD] → load_csv_raw_data()
    ↓
[CLEAN] → preprocess_text() (config-driven)
    ↓
[FORMAT] → format_fasttext_label() + combine_text_with_title() or combine_text_only()
    ↓
[PREPARE] → prepare_csv_for_fasttext() (orchestrates above steps)
    ↓
[EXPORT] → export_fasttext_file()
    ↓
FastText Training Dataset (ready for model training)
```

### Workflow 2: Pre-formatted FastText Files
```
Pre-formatted FastText TXT File (__label__X text)
    ↓
[LOAD] → load_fasttext_formatted_txt()
    ↓
FastText Training Dataset (ready for model training)
```

## Preprocessing Pipeline

## Module Organization

### `src/exceptions.py`
**Purpose:** Custom exception hierarchy for consistent error handling

**Classes:**
- `DataLoadError` → File I/O and loading failures
- `InvalidDataError` → Data validation failures (empty, missing columns, etc.)
- `TrainingError` → Training-related errors
- `ModelNotFoundError` → Missing model files

**Design rationale:** Context-specific exceptions enable precise error handling and better debugging messages throughout the codebase.

## Implemented Modules

### `src/preprocessing.py`

**Purpose:** All data loading, cleaning, and formatting operations

**Functions (in operation order):**

1. **`load_csv_raw_data(csv_path, columns)`**
   - Loads raw, unprocessed Amazon reviews CSV (score, title, text)
   - Starting point for data preprocessing workflow
   - Validates file exists and DataFrame is non-empty
   - Returns: pd.DataFrame

2. **`load_fasttext_formatted_txt(txt_path)`**
   - Loads pre-formatted FastText TXT files (__label__X text format)
   - For loading already-processed files, bypasses preprocessing pipeline
   - Validates file exists and has content
   - Returns: List[str]

3. **`preprocess_text(text)`**
   - Config-driven normalization (lowercase, punctuation removal, whitespace collapse)
   - Enforces `min_text_length` on the user text (ignores the leading label token)
   - Returns: str

4. **`format_fasttext_label(score, label_prefix, binary)`**
   - Maps scores to binary labels by default: 1–2 → negative, 4–5 → positive, drops 3-star
   - Supports multiclass when `binary=False`
   - Returns: pd.Series

5. **`combine_text_with_title(df, label_col, title_col, text_col, output_col)`**
   - Combines label + title + text into single column
   - Format: "__label__positive great product loved it" (binary default)
   - Returns: pd.DataFrame

6. **`combine_text_only(df, label_col, text_col, output_col)`**
   - Combines label + text (no title) into single column
   - Format: "__label__positive loved it"
   - Returns: pd.DataFrame

7. **`prepare_csv_for_fasttext(csv_path, include_title, preprocess, columns, binary_labels)`**
   - High-level orchestrator combining steps 1, 3, 4/5, 6
   - Handles missing values, binary label mapping (drops neutral), preprocessing, and empty-text pruning
   - Single entry point for CSV preparation
   - Returns: pd.DataFrame

8. **`export_fasttext_file(df, output_path, text_column)`**
   - Writes DataFrame to FastText format (no header, one example per line)
   - Creates output directories as needed
   - Returns: None

**Design rationale:** Functions ordered by workflow (load → clean → format → prepare → export) for self-documenting code and logical flow.

### `src/models.py`

**Purpose:** Data classes and containers for consistent data passing between modules

**Classes:**

1. **`TrainingResult`**
   - Unified return type for all training methods (baseline, autotune, optuna)
   - Attributes:
     - `model` → Trained FastText model
     - `method` → Training method used ('baseline', 'autotune', 'optuna')
     - `hyperparameters` → Final hyperparameters used
     - `study` → Optuna study object (None for non-optuna methods)
     - `metadata` → Training metadata (timestamp, method, etc.)
   - Automatically adds timestamp and method to metadata via `__post_init__`
   - Design rationale: Consistent return type improves usability and enables tracking training context for reproducibility

### `src/training.py`

**Purpose:** Model training with FastText, supporting three training methods

**Public Functions:**

1. **`train_model(train_file, validation_file, method, ...)`** → TrainingResult
   - Unified training interface supporting three methods: 'baseline', 'autotune', 'optuna'
   - All hyperparameters read from config.yaml (can be overridden)
   - Validates inputs and routes to appropriate training method
   - Returns TrainingResult with model, hyperparameters, and metadata
   - Raises: DataLoadError, InvalidDataError, TrainingError

2. **`create_train_valid_split(input_file, train_output, valid_output, valid_size, random_state)`** → Tuple[str, str]
   - Splits FastText training file into train and validation sets
   - **IMPORTANT**: Uses TRAINING data only (fixes notebook bug where test data was used)
   - Reads defaults from config.yaml (validation_size, random_state, stratify flag)
   - Applies stratified split only when class counts support it (>=2 per class); otherwise falls back to random split
   - Returns: Paths to train and validation output files

3. **`save_model(model, model_path, metadata)`** → None
   - Saves FastText model (.ftz format) with optional metadata (.json)
   - Creates output directories as needed
   - Raises: IOError if save fails

4. **`load_model(model_path)`** → fasttext.FastText._FastText
   - Loads saved FastText model from disk
   - Raises: ModelNotFoundError, IOError

**Private Helper Functions (Internal):**

1. **`_train_baseline(train_path, hyperparameters, verbose)`**
   - Baseline FastText training with specified hyperparameters
   - Returns: (model, hyperparameters)

2. **`_train_autotune(train_path, valid_path, duration, metric, verbose)`**
   - FastText built-in autotune feature
   - Returns: (model, hyperparameters)

3. **`_train_optuna(train_path, valid_path, n_trials, search_space, verbose)`**
   - Optuna hyperparameter search with validation set
   - Fixes notebook bug: uses proper train/valid split instead of test data
   - Honors configured metric (accuracy/precision@k by default, recall when requested) for optimization
   - Returns: (model, hyperparameters, optuna_study)

4. **`_optuna_objective(trial, train_file, valid_file, search_space, verbose, metric)`**
   - Objective function for Optuna trials
   - Samples hyperparameters and returns validation metric (precision@k or recall@k depending on config; other metrics are not supported)
   - Used internally by _train_optuna

5. **`_load_config()`**
   - Loads config.yaml and returns parsed configuration
   - Used by all public functions for default parameters

**Design Rationale:**
- **Hybrid approach**: Single public `train_model()` provides clean API, while private helpers keep each training method focused and testable
- **Configuration-driven**: All defaults from config.yaml enable easy adjustment without code changes
- **Consistent return type**: TrainingResult enables tracking training context (method, hyperparameters, metadata) for reproducibility
- **Bug fix**: Proper train/valid split (not test data) for Optuna optimization
- **Flexibility**: Supports three training methods through single interface with method parameter

---

### `src/evaluation.py`
**Purpose:** Model evaluation, metrics computation, and model comparison

**Public Functions:**

1. **`compute_metrics(model, test_file)`**
   - Computes core fastText metrics: precision@k (as accuracy proxy), recall@k, samples
   - Parameters: trained fastText model, test file path (k from config unless overridden)
   - Returns: Dictionary with accuracy (P@k), recall_at_k, k, samples

2. **`get_predictions(model, texts)`**
   - Get predictions and confidence scores for list of texts
   - Parameters: trained fastText model, list of text strings
   - Returns: Tuple of (predictions, confidence_scores)

3. **`compute_confusion_matrix(predictions, true_labels)`**
   - Computes confusion matrix from predictions and labels
   - Parameters: list of predictions, list of true labels
   - Returns: Tuple of (confusion_matrix numpy array, sorted label list)

4. **`compare_models(baseline_metrics, enhanced_metrics, model_names)`**
   - Compares two models' metrics
   - Returns: Dictionary with accuracy comparison, improvement, better model name

5. **`generate_report(model_name, metrics, predictions, true_labels)`**
   - Generates formatted evaluation report string
   - Optionally includes precision, recall, F1 if predictions/labels provided
   - Returns: Formatted report string

6. **`print_report(report)`**
   - Prints evaluation report to console and logs it
   - Parameters: report string from generate_report

**Design Rationale:**
- **Modular metrics**: Core metrics (compute_metrics) separated from detailed analysis
- **Flexible comparison**: compare_models works with any metric dictionaries
- **Optional verbosity**: Reports can be as simple or detailed as needed
- **Sklearn integration**: Uses sklearn.metrics for precision, recall, F1, confusion matrix

---

## Design Decisions

### Why separate preprocessing and training?
**Clear separation of concerns** - preprocessing can be reused across multiple training experiments  
**Testable** - data pipelines can be tested independently  
**Reusable** - downstream code doesn't reimplement data loading  

### Why custom exceptions instead of generic Exception?
**Context** - specific exceptions communicate failure modes clearly  
**Handling** - enables targeted exception handling in scripts  
**Debugging** - provides meaningful error messages with file/data context  

### Why no wrapper functions around sklearn.train_test_split?
**No value-add** - thin wrappers that just pass-through arguments add maintenance burden without business logic  
**Simplicity** - direct library usage is clearer and requires fewer abstractions  
**Professional practice** - only wrap when adding domain logic or standardization  

### Function ordering in preprocessing.py
**Self-documenting** - reading top-to-bottom shows natural data flow  
**Intuitive** - mirrors how a user would use the module  
**Maintainable** - related functions grouped by purpose
