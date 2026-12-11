---
name: unit-test-writer
description: >
  Guide for authoring clean, fast, deterministic Python `unittest` suites without
  external dependencies. Use when asked to write unit tests, add regression tests,
  or improve test coverage for a module.
tags: [testing, python, unittest]
---

# Unit Test Authoring SOP

Follow these conventions when writing tests for this project:

1. **Zero external dependencies**: Use Python's built-in `unittest` and `unittest.mock` (no `pytest` required).
2. **Isolate side effects**:
   - Use `tempfile.TemporaryDirectory()` for any filesystem read/write tests.
   - Mock network calls (`urllib.request.urlopen`) or inject fake `BaseLLMClient` queues so tests pass offline in milliseconds.
3. **Test behavior, not private internals**:
   - Cover the happy path, at least one realistic error/edge case, and boundary conditions.
   - Give each test method a descriptive name (`test_<behavior>_when_<condition>`).
4. **Always run the test suite after writing**:
   Run `python3 -m unittest discover -s tests -v` via `run_shell` and verify all tests pass before finishing.
