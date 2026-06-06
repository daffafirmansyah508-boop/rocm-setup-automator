# Tests for ROCm Setup Automator

## Running Tests

```bash
# From project root
python3 -m pytest tests/ -v

# Or run directly
python3 tests/test_detect.py
```

## Test Coverage

- GPU detection (mocked lspci/rocm-smi output)
- Cloud provider detection (mocked metadata endpoints)
- ROCm version recommendation
- Validation checks
