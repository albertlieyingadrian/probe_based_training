# Test Suite for Probe-Based Training

This directory contains comprehensive tests for the probe-based training codebase, organized by resource requirements and complexity.

## Test Files

### `test_data.py`
**Lightweight unit tests** - Fast tests that can run on CPU without external dependencies:
- Data processing functions (format_into_prompt, tok_fn)
- Save/load data functionality with various data types
- Core probing functions (train_probes_per_layer, find_best_threshold, etc.)
- Mock-based tests for main.py workflow components

### `test_main_workflow.py`
**Main workflow integration tests** - Tests the setup and preprocessing pipeline:
- Model configuration parameters
- Directory setup logic
- Data loading structure verification
- LoRA configuration validation
- Probe parameter extraction
- Training arguments structure

### `test_integration_gpu.py`
**GPU-intensive integration tests** - Full end-to-end tests requiring GPU and real models:
- Real model setup and inference
- Activation collection with actual models
- Probe training on real activations
- Complete probe workflow with memory monitoring
- Performance and memory usage tests

## Running Tests

### Quick Development Tests (CPU only)
```bash
# Run fast unit tests only
pytest tests/test_data.py tests/test_main_workflow.py -v

# Skip slow and GPU tests
pytest -m "not slow and not gpu" -v
```

### Full Test Suite (CPU)
```bash
# Run all non-GPU tests including slow ones
pytest -m "not gpu" -v
```

### GPU Integration Tests
```bash
# Requires: GPU, HuggingFace token, full dependencies
export HF_TOKEN="your_huggingface_token"
pytest tests/test_integration_gpu.py -v -m gpu

# Or run specific GPU test classes
pytest tests/test_integration_gpu.py::TestGPUIntegration -v
```

### All Tests
```bash
# Run everything (requires GPU + token)
export HF_TOKEN="your_huggingface_token"
pytest -v
```

## Test Markers

- `@pytest.mark.unit` - Fast unit tests
- `@pytest.mark.integration` - Integration tests
- `@pytest.mark.slow` - Tests that take longer to run
- `@pytest.mark.gpu` - Tests requiring GPU
- `@pytest.mark.requires_token` - Tests requiring HuggingFace token

## Dependencies by Test Type

### Unit Tests (`test_data.py`, `test_main_workflow.py`)
- Basic Python packages (numpy, torch, sklearn)
- Mock testing capabilities
- No external model downloads
- No GPU required

### GPU Integration Tests (`test_integration_gpu.py`)
- Full project dependencies
- HuggingFace token (set `HF_TOKEN` environment variable)
- CUDA-capable GPU
- Internet connection for model downloads

## Coverage Areas

### Data Processing & Setup
- [x] Civil comments dataset loading
- [x] Prompt formatting
- [x] Tokenization workflow
- [x] Data save/load roundtrips
- [x] Model configuration

### Probing System
- [x] Individual probe training
- [x] Multi-layer probe training
- [x] Threshold optimization
- [x] Combined probe evaluation
- [x] Best layer selection

### Main Workflow
- [x] Directory setup
- [x] LoRA configuration
- [x] Probe parameter extraction
- [x] Training arguments validation
- [x] Toxicity classifier setup

### GPU Integration
- [x] Real model inference
- [x] Activation collection
- [x] End-to-end probe workflow
- [x] Memory usage monitoring
- [x] Performance testing

## Adding New Tests

1. **For fast unit tests**: Add to `test_data.py` or `test_main_workflow.py`
2. **For GPU/model tests**: Add to `test_integration_gpu.py` with appropriate markers
3. **For new test categories**: Create new test files following the naming convention

## Continuous Integration

For CI/CD pipelines:

```bash
# Fast CI tests (no GPU)
pytest -m "not gpu and not slow" --tb=short

# Full CI with GPU
pytest -m "not gpu" --tb=short  # CPU tests
pytest -m "gpu" --tb=short      # GPU tests (if GPU runner available)
```