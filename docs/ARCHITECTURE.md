# Architecture Overview

## Data Workflows

The preprocessing module supports two distinct workflows:

### Workflow 1: Raw CSV Data Processing
```
Raw CSV Data (score, title, text)
    ↓
[LOAD] → load_csv_raw_data()
    ↓
[CLEAN] → preprocess_text()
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
- `PreprocessingError` → Base for preprocessing-related errors
- `DataLoadError` → File I/O and loading failures
- `InvalidDataError` → Data validation failures (empty, missing columns, etc.)
- `TrainingError` → Training-related errors
- `ModelNotFoundError` → Missing model files
- `EvaluationError` → Evaluation pipeline errors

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
   - Regex-based text normalization
   - Removes special characters, normalizes whitespace, lowercases
   - Returns: str

4. **`format_fasttext_label(score, label_prefix)`**
   - Converts numeric scores to FastText format (__label__5)
   - Returns: pd.Series

5. **`combine_text_with_title(df, label_col, title_col, text_col, output_col)`**
   - Combines label + title + text into single column
   - Format: "__label__5 great product loved it"
   - Returns: pd.DataFrame

6. **`combine_text_only(df, label_col, text_col, output_col)`**
   - Combines label + text (no title) into single column
   - Format: "__label__5 loved it"
   - Returns: pd.DataFrame

7. **`prepare_csv_for_fasttext(csv_path, include_title, preprocess, columns)`**
   - High-level orchestrator combining steps 1, 3, 4/5, 6
   - Handles missing values, preprocessing, label formatting
   - Single entry point for CSV preparation
   - Returns: pd.DataFrame

8. **`export_fasttext_file(df, output_path, text_column)`**
   - Writes DataFrame to FastText format (no header, one example per line)
   - Creates output directories as needed
   - Returns: None

**Design rationale:** Functions ordered by workflow (load → clean → format → prepare → export) for self-documenting code and logical flow.

## Design Decisions

### Why separate preprocessing and training?
✅ **Clear separation of concerns** - preprocessing can be reused across multiple training experiments  
✅ **Testable** - data pipelines can be tested independently  
✅ **Reusable** - downstream code doesn't reimplement data loading  

### Why custom exceptions instead of generic Exception?
✅ **Context** - specific exceptions communicate failure modes clearly  
✅ **Handling** - enables targeted exception handling in scripts  
✅ **Debugging** - provides meaningful error messages with file/data context  

### Why no wrapper functions around sklearn.train_test_split?
✅ **No value-add** - thin wrappers that just pass-through arguments add maintenance burden without business logic  
✅ **Simplicity** - direct library usage is clearer and requires fewer abstractions  
✅ **Professional practice** - only wrap when adding domain logic or standardization  

### Function ordering in preprocessing.py
✅ **Self-documenting** - reading top-to-bottom shows natural data flow  
✅ **Intuitive** - mirrors how a user would use the module  
✅ **Maintainable** - related functions grouped by purpose
