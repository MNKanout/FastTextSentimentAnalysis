git f# SentimentAnalysis Project Refactor Plan

> **This document tracks the phased, branch-based refactoring strategy for the SentimentAnalysis project.** 
> Each stage is self-contained and should be merged into `main` before proceeding to the next stage.
> Use this as a guide during active development.

---

## 📌 Staged Refactoring Plan

### Stage 0: Baseline Snapshot & Project Analysis

**Objectives:**
- Preserve current project state before refactoring begins
- Establish clear reference point in git history

**Branch Name:** `refactor/baseline-snapshot`

**Files to Commit:**
- Existing notebooks (`sentimat-analysis.ipynb`, `sentiment-plain-txt.ipynb`)
- `docs/report.pdf` (project report)

**Files to Keep Locally in docs/ (Internal Reference Only):**
- `docs/BASELINE_ANALYSIS.md` - Baseline snapshot notes (not committed)

**Commit Strategy:**
- **Commit 1:** Notebooks only
- **Commit 2:** `docs/report.pdf` only

**Key Tasks:**
- Commit existing notebooks as-is to preserve starting state
- Move `report.pdf` to `docs/` and commit it separately
- Keep `BASELINE_ANALYSIS.md` locally for internal reference only

**Validation Checklist:**
- [ ] Both notebooks are committed to `refactor/baseline-snapshot` branch
- [ ] `docs/report.pdf` is committed
- [ ] `BASELINE_ANALYSIS.md` exists locally (not committed)
- [ ] Branch is ready for PR to main

**Commit 1 Title:** `docs: add baseline notebooks`

**Commit 1 Description:**
```
Adds the two baseline notebooks to the repository.
```

**Commit 2 Title:** `docs: add project report`

**Commit 2 Description:**
```
Adds the project report to docs/ for reference.
```

**PR Title:** `docs: add baseline notebooks and project report`

**PR Description:**
```
## Summary
Adds the baseline notebooks and the project report to the repository.

## Changes
- sentimat-analysis.ipynb
- sentiment-plain-txt.ipynb
- docs/report.pdf
```

**Status:** ✅ Complete (Merged to main)

---

### Stage 1: Project Structure & Configuration

**Objectives:**
- Establish a clean, scalable project directory structure
- Create essential configuration files and project metadata
- Set up version control hygiene with proper .gitignore

**Branch Name:** `refactor/project-structure-config`

**Files to Create/Modify:**
- Create `src/`, `data/`, `notebooks/`, `scripts/` directories
- Create `config.yaml` with project configuration
- Update `.gitignore` to exclude data/, models/, cache files

**Key Tasks:**
- Define directory structure matching Python package standards
- Write config.yaml with all necessary project parameters
- Ensure data/ is properly ignored but structure is visible
- Move existing notebooks into notebooks/ directory

**Validation Checklist:**
- [ ] `src/` directory exists with proper structure
- [ ] `config.yaml` is readable and contains all required parameters
- [ ] `.gitignore` prevents data, cache, and temporary files
- [ ] All directories organized per Python conventions

**PR Title:** `build: establish project structure and configuration`

**PR Description:**
```
## What
Establishes foundational project structure with clean organization of source code, 
data, notebooks, and scripts. Adds project-level configuration management via YAML.

## Why
Current project lacks standardized structure, making it difficult to scale and maintain. 
Configuration should be centralized and separate from code.

## Changes
- Created `src/`, `data/`, `notebooks/`, `scripts/` directories
- Added `config.yaml` with project parameters (paths, hyperparameters, model settings)
- Updated `.gitignore` for environment and data isolation
- Organized existing notebooks into `notebooks/` folder

## Testing/Validation
- Directory structure matches Python packaging standards
- `config.yaml` is valid YAML and loadable
- `git status` shows no unintended files are tracked
```

**Status:** ✅ Complete (Merged to main)

---

### Stage 2: Preprocessing Module

**Objectives:**
- Extract data loading and text preprocessing logic from notebooks
- Implement standardized text cleaning pipeline
- Create utility functions for data splitting

**Branch Name:** `refactor/preprocessing-module`

**Files to Create/Modify:**
- Create `src/preprocessing.py` (data loading, text normalization, functions)
- Create `src/__init__.py` (package initialization)
- Update `config.yaml` (add preprocessing parameters)

**Key Tasks:**
- Extract text cleaning functions from notebooks
- Implement data loading function reading from data/raw/
- Add train/test/validation split functions with consistent random seeds
- Add logging for preprocessing steps
- Ensure reproducibility

**Validation Checklist:**
- [ ] All text preprocessing functions from notebooks are extracted
- [ ] `preprocessing.py` imports without errors
- [ ] Functions accept expected parameters and return correct data structures
- [ ] Preprocessing pipeline produces same output as notebook version
- [ ] Module handles edge cases (missing values, invalid data)

**PR Title:** `refactor: extract preprocessing module`

**PR Description:**
```
## What
Extracts all data loading and text preprocessing logic from notebooks into 
modular `src/preprocessing.py`, enabling code reuse and testability.

## Why
Preprocessing logic is currently scattered across notebooks with duplication. 
Moving to a module enables testing and cleaner architecture.

## Changes
- Created `src/preprocessing.py` with text cleaning and data loading functions
- Added preprocessing parameters to `config.yaml`
- Extraction includes: text normalization, label formatting, train/test splitting
- Implements consistent random seed for reproducibility

## Testing/Validation
- Import module and verify all functions work correctly
- Compare preprocessing output with notebook output for consistency
- Verify data shapes, types, and label distribution match expectations
```

**Status:** ✅ Complete (Merged to main via PR #3)

**Commits:**
1. Add custom exception classes for error handling
2. Extract preprocessing module with data loading and formatting functions
3. Initialize src package with preprocessing module exports
4. Add preprocessing module tests and pytest configuration
5. Add production and development dependency specifications
6. Add architecture documentation and preprocessing workflow overview

**Additional Changes:**
- 17 passing unit tests
- `requirements.txt` and `requirements-dev.txt` created
- `docs/ARCHITECTURE.md` with comprehensive workflow documentation
- Function names updated for clarity (`load_csv_raw_data`, `load_fasttext_formatted_txt`)

---

### Stage 3: Training Module

**Objectives:**
- Extract model training logic into reusable module
- Support both baseline and title-enhanced models
- **Fix identified Optuna integration bug**

**Branch Name:** `refactor/training-module`

**Files to Create/Modify:**
- Create `src/training.py` (model training, hyperparameter tuning)
- Update `config.yaml` (add training hyperparameters: epochs, lr, wordNgrams, dim, loss)

**Key Tasks:**
- Implement `train_model()` function supporting baseline and title-enhanced modes
- Extract and fix Optuna hyperparameter tuning (currently uses test data incorrectly)
- Add model checkpointing and versioning
- Implement logging for training progress
- Add reproducibility via random seed management

**Validation Checklist:**
- [ ] `src/training.py` imports without errors
- [ ] `train_model()` produces trained fastText models matching notebook versions
- [ ] Optuna bug is fixed (proper train/validation split, not test data)
- [ ] Models are saved with proper naming convention
- [ ] Training metrics match notebook baseline

**PR Title:** `refactor: extract training module with Optuna bug fix`

**PR Description:**
```
## What
Extracts model training logic into `src/training.py`, supporting baseline and 
title-enhanced training with integrated Optuna hyperparameter optimization.

## Why
Training code is duplicated across notebooks. Module enables version control and 
reproducibility. Identified Optuna bug now fixed (was using test data for tuning).

## Changes
- Created `src/training.py` with training functions
- Added training hyperparameters to `config.yaml`
- Fixed Optuna bug: now uses proper train/validation split instead of test data
- Added model checkpoint management with versioning
- Implemented consistent random seed management

## Testing/Validation
- Train models using module and verify quality matches notebooks
- Confirm Optuna tuning works without errors
- Validate fixed hyperparameter tuning produces better results
- Compare module-trained vs notebook-trained models
```

**Status:** ⏳ Pending

---

### Stage 4: Evaluation Module

**Objectives:**
- Consolidate all model evaluation logic
- Compute comprehensive metrics (accuracy, precision, recall, F1)
- Enable model comparison and reporting

**Branch Name:** `refactor/evaluation-module`

**Files to Create/Modify:**
- Create `src/evaluation.py` (metrics, comparison, reporting functions)
- Update `config.yaml` (add evaluation parameters if needed)

**Key Tasks:**
- Extract evaluation functions from notebooks
- Implement metrics computation (accuracy, precision, recall, F1, confusion matrix)
- Add comparison functions for baseline vs. title-enhanced models
- Implement report generation functions
- Add per-category performance analysis

**Validation Checklist:**
- [ ] `src/evaluation.py` imports without errors
- [ ] Metrics match notebook calculations exactly
- [ ] Comparison functions correctly highlight model differences
- [ ] Reports are generated in expected format
- [ ] Confusion matrices are correct

**PR Title:** `refactor: extract evaluation and metrics module`

**PR Description:**
```
## What
Extracts all model evaluation, metrics computation, and comparison logic 
into `src/evaluation.py`, creating a comprehensive evaluation framework.

## Why
Evaluation logic scattered across notebooks prevents reuse. Dedicated module 
enables consistent metrics, model comparison, and report generation.

## Changes
- Created `src/evaluation.py` with metrics computation functions
- Extracted metrics: accuracy, precision, recall, F1, confusion matrix
- Added model comparison and reporting utilities
- Implemented per-category performance analysis

## Testing/Validation
- Verify computed metrics match notebook calculations
- Test comparison functions with sample models
- Generate evaluation reports and verify output format
- Validate confusion matrix calculations
```

**Status:** ⏳ Pending

---

### Stage 5: Utilities & Package Initialization

**Objectives:**
- Create shared utility functions
- Implement proper package initialization
- Set up logging and config infrastructure

**Branch Name:** `refactor/utils-and-init`

**Files to Create/Modify:**
- Create `src/utils.py` (config loading, path management, logging)
- Update `src/__init__.py` (expose key functions, version info)

**Key Tasks:**
- Implement `load_config()` to read config.yaml
- Create path management utilities for all directories
- Set up centralized logging configuration
- Add common helper functions (file I/O, data validation)
- Expose main functions in __init__.py

**Validation Checklist:**
- [ ] `src/utils.py` imports without errors
- [ ] `load_config()` correctly reads and parses config.yaml
- [ ] Logging works across all modules
- [ ] Path utilities resolve correctly across systems
- [ ] Package imports as `import src` with all exports available

**PR Title:** `refactor: add utilities module and package initialization`

**PR Description:**
```
## What
Creates `src/utils.py` with shared utilities and updates `src/__init__.py` 
for proper package initialization including config loading and logging.

## Why
Utilities are missing or duplicated across modules. Centralized utilities 
enable DRY code and consistent behavior.

## Changes
- Created `src/utils.py` with config loading and path management
- Updated `src/__init__.py` with package metadata and exports
- Implemented centralized logging configuration
- Added utility functions for common file and data operations

## Testing/Validation
- Import package and verify all exports work
- Test config loading with config.yaml
- Verify logging output appears correctly
- Test path utilities with file operations
```

**Status:** ⏳ Pending

---

### Stage 6: Consolidated Training Notebook

**Objectives:**
- Create single, clean notebook demonstrating full pipeline
- Reference extracted modules instead of duplicating logic
- Serve as primary narrative for analysis

**Branch Name:** `refactor/consolidated-notebook`

**Files to Create/Modify:**
- Create `notebooks/01_fasttext_amazon_sentiment.ipynb` (module-based consolidation)
- Remove/archive old notebook files (keep in git history)

**Key Tasks:**
- Write notebook importing from src modules
- Create clear narrative: config → load → preprocess → train → evaluate
- Add markdown explaining methodology and decisions
- Include result visualizations and comparisons
- Document data sourcing assumptions
- As modules are built in earlier stages, remove or move duplicate notebook code
	(preprocessing, training, evaluation) so the notebook stays slim and focused

**Validation Checklist:**
- [ ] Notebook runs end-to-end without errors
- [ ] Output matches previous notebook versions
- [ ] Module usage is clear and well-documented
- [ ] Data sourcing assumptions are explicitly stated
- [ ] Results are reproducible with set random seeds

**PR Title:** `refactor: consolidate training notebook with module references`

**PR Description:**
```
## What
Creates consolidated notebook that references all extracted modules, providing 
clean, single-source for training pipeline and reproducible analysis.

## Why
Multiple notebooks cause duplication and inconsistency. Single notebook 
ensures one source of truth and cleaner maintenance.

## Changes
- Created `notebooks/01_fasttext_amazon_sentiment.ipynb` with full pipeline
- Imports and uses preprocessing, training, evaluation modules
- Includes methodology explanation and data sourcing documentation
- Archived legacy notebooks

## Testing/Validation
- Run notebook end-to-end with all cells executing
- Confirm output matches original notebook results
- Verify all module imports and function calls work
- Check data shapes and model metrics align
```

**Status:** ⏳ Pending

---

### Stage 7: Runnable Training Scripts

**Objectives:**
- Create standalone Python scripts for training
- Support both baseline and enhanced modes
- Enable non-interactive, reproducible workflows

**Branch Name:** `refactor/runnable-scripts`

**Files to Create/Modify:**
- Create `scripts/train_baseline.py` (train baseline model)
- Create `scripts/train_with_title.py` (train with title features)
- Create `scripts/hyperparameter_tuning.py` (Optuna-based tuning)
- Create `scripts/predict.py` (load model and predict)

**Key Tasks:**
- Implement argument parsing for flexible configuration
- Add progress logging and error handling
- Implement model saving with versioning
- Support config override via command-line arguments
- Create result persistence (metrics, models to models/ and results/)

**Validation Checklist:**
- [ ] Each script runs without errors
- [ ] Models trained via scripts match notebook results
- [ ] Command-line arguments parse correctly
- [ ] Logging output is informative
- [ ] Models and results are saved to correct directories

**PR Title:** `feat: add runnable training scripts`

**PR Description:**
```
## What
Creates standalone Python scripts for model training, hyperparameter tuning, 
and inference, enabling non-interactive workflows.

## Why
Scripts enable automation, reproducibility without notebooks, and integration 
with CI/CD or batch processing pipelines.

## Changes
- Created `scripts/train_baseline.py` and `scripts/train_with_title.py`
- Added `scripts/hyperparameter_tuning.py` for Optuna optimization
- Added `scripts/predict.py` for inference on new data
- Implemented argument parsing and flexible configuration
- Added logging and result persistence

## Testing/Validation
- Run each script with default arguments
- Run with custom config parameters
- Verify generated models and results
- Check logging output is informative
```

**Status:** ⏳ Pending

---

### Stage 8: Documentation & Requirements

**Objectives:**
- Create comprehensive project documentation
- Document methodology and data sourcing
- Specify all dependencies with versions

**Branch Name:** `refactor/documentation-requirements`

**Files to Create/Modify:**
- Update `README.md` (overview, setup, usage, results)
- Create `APPROACH.md` (methodology, choices, sourcing)
- Create `requirements.txt` (dependencies with versions)

**Key Tasks:**
- Write README with problem statement, results table, setup instructions
- Document machine learning approach and model selection rationale
- List all dependencies with pinned versions for reproducibility
- Add troubleshooting section
- Create quick-start guide (3-4 commands)

**Validation Checklist:**
- [ ] README explains project purpose and final results
- [ ] Installation instructions work on fresh environment
- [ ] `requirements.txt` specifies all dependencies with versions
- [ ] APPROACH.md documents data sourcing and methodology
- [ ] Documentation is clear, complete, and free of typos

**PR Title:** `docs: add comprehensive documentation and requirements`

**PR Description:**
```
## What
Adds comprehensive project documentation including updated README, approach 
documentation, and requirements.txt for reproducibility.

## Why
Project lacks clear documentation making onboarding and reproduction difficult. 
Documentation essential for maintainability and project understanding.

## Changes
- Updated README with setup, usage, results, and key insights
- Created APPROACH.md documenting methodology and data sourcing
- Created requirements.txt with all dependencies and pinned versions
- Added troubleshooting and quick-start sections

## Testing/Validation
- Follow README setup in clean environment
- Verify all dependencies in requirements.txt are correct
- Confirm APPROACH.md accurately describes methodology
- Check documentation clarity and completeness
```

**Status:** ⏳ Pending

---

### Stage 9: Code Cleanup & API Refinement

**Objectives:**
- Make internal helper functions private (underscore prefix convention)
- Refine public APIs for clarity and consistency
- Ensure only essential functions are exposed to users

**Branch Name:** `refactor/code-cleanup`

**Files to Modify:**
- `src/preprocessing.py` - Make internal helpers private
- `src/__init__.py` - Update exports to reflect API changes
- `tests/test_preprocessing.py` - Update to use private functions where appropriate
- `docs/ARCHITECTURE.md` - Update to reflect private/public distinction

**Key Tasks:**

1. **Preprocessing Module Refactoring:**
   - Rename `format_fasttext_label()` → `_format_fasttext_label()` (internal helper)
   - Rename `combine_text_with_title()` → `_combine_text_with_title()` (internal helper)
   - Rename `combine_text_only()` → `_combine_text_only()` (internal helper)
   - Keep public: `load_csv_raw_data()`, `load_fasttext_formatted_txt()`, `preprocess_text()`, `prepare_csv_for_fasttext()`, `export_fasttext_file()`

2. **Update Exports:**
   - Remove private functions from `src/__init__.py` exports
   - Keep only public functions in `__all__` list
   - Update module docstrings to clarify public API

3. **Update Tests:**
   - Import private functions directly in test file (no re-export)
   - Tests can access private functions, but users cannot

4. **Documentation:**
   - Update ARCHITECTURE.md to show private vs public functions
   - Add note explaining underscore convention
   - Clarify public API surface for users

**Validation Checklist:**
- [ ] Private functions use `_` prefix consistently
- [ ] Public API is clear and minimal
- [ ] All tests pass with updated imports
- [ ] `__init__.py` exports only public functions
- [ ] ARCHITECTURE.md reflects private/public distinction
- [ ] Users importing from package only see public functions

**PR Title:** `refactor: make internal helpers private in preprocessing module`

**PR Description:**
```
## What
Makes internal helper functions private (underscore prefix) in preprocessing module 
to clarify the public API surface.

## Why
Public API was cluttered with internal implementation details. Users should only use:
- load_csv_raw_data() - Load raw CSV
- load_fasttext_formatted_txt() - Load pre-formatted files
- preprocess_text() - Clean individual text
- prepare_csv_for_fasttext() - High-level orchestrator
- export_fasttext_file() - Export to FastText format

Internal implementation details (_format_fasttext_label, _combine_text_*) don't need 
to be part of the public API.

## Changes
- Renamed internal helpers with _ prefix
- Updated __init__.py exports (removed private functions)
- Updated ARCHITECTURE.md to document public vs private
- Updated tests to import private functions directly

## Testing/Validation
- All 25 tests pass
- Public API verified to work correctly
- Private functions still accessible in tests
- Documentation updated
```

**Status:** ⏳ Pending

---

## 📊 Progress Summary

| Stage | Title | Status |
|-------|-------|--------|
| 0 | Baseline Snapshot & Project Analysis | ⏳ Pending |
| 1 | Project Structure & Configuration | ⏳ Pending |
| 2 | Preprocessing Module | ⏳ Pending |
| 3 | Training Module | ⏳ Pending |
| 4 | Evaluation Module | ⏳ Pending |
| 5 | Utilities & Package Initialization | ⏳ Pending |
| 6 | Consolidated Training Notebook | ⏳ Pending |
| 7 | Runnable Training Scripts | ⏳ Pending |
| 8 | Documentation & Requirements | ⏳ Pending |
| 9 | Code Cleanup & API Refinement | ⏳ Pending |
| 8 | Documentation & Requirements | ⏳ Pending |
| 9 | Code Cleanup & API Refinement | ⏳ Pending |

---

## 📝 Critical Notes

### Commit Strategy - Correlated Files Only
**RULE: Only commit files that are functionally correlated together. Never create giant bulk commits.**

Examples of proper commit grouping:
- ✓ `src/preprocessing.py` alone (single commit)
- ✓ `src/training.py` alone (single commit)
- ✓ `config.yaml` updates for that stage (separate commit)
- ✓ `.gitignore` updates (separate commit)
- ✗ Do NOT commit preprocessing.py + training.py + evaluation.py + config.yaml all together
- ✗ Do NOT commit code changes + documentation updates together (unless directly related)

**Commit message format:**
- Type first: `docs:`, `refactor:`, `feat:`, `build:`
- Clear, specific title (50 chars max)
- Explain what changed and why in description

**Applied to all 9 stages (0-8)** - each stage may have 2-4 commits depending on scope

### Data Sourcing
- Document exact data source (Kaggle Amazon Reviews dataset)
- Specify how to obtain data (manual download vs. download script)
- Note any licensing restrictions
- Document preprocessing assumptions (language, encoding, etc.)

### Optuna Bug Fix
- **Issue:** Current notebooks use test data for hyperparameter tuning instead of validation split
- **Fix:** Implemented in Stage 3 with proper train/validation separation
- **Impact:** Better hyperparameter optimization with reduced overfitting risk

### Workflow Rules
- ✓ All work on feature branches (no direct commits to main)
- ✓ Each stage's PR must be merged before starting next stage
- ✓ Provide PR title and description after each push
- ✓ Update this file's progress section as stages complete

### Success Criteria
- All 8 stages completed and merged
- Clean, modular project structure
- Full reproducibility via scripts and notebook
- Comprehensive documentation
- Professional presentation for recruiters
