# Contributing

Thank you for taking an interest in the Colour-Based Object Detection & Tracking System.

## Development setup

1. Fork the repository and clone your fork.
2. Create and activate a Python 3.10–3.13 virtual environment.
3. Install the project and development dependencies:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install -r requirements-dev.txt
   ```

4. Run the test suite and linter before opening a pull request:

   ```bash
   pytest -q tests
   flake8 --max-line-length 120 --exclude .venv,runs,datasets .
   ```

## Contribution guidelines

- Keep changes focused and explain the problem they solve.
- Preserve the existing separation between colour processing, detection, tracking, evaluation, and UI modules.
- Add or update tests for bug fixes and new behaviour.
- Do not commit generated datasets, local model downloads, secrets, or personal images.
- Do not report synthetic-scene metrics as real-world benchmark results.
- Document changes to algorithms, evaluation assumptions, and user-facing options.
- Keep CPU-only workflows usable where practical.

## Pull request checklist

- [ ] The change has a clear purpose and description.
- [ ] Relevant tests have been added or updated.
- [ ] Tests and linting pass locally.
- [ ] Documentation reflects any changed behaviour.
- [ ] No credentials, private data, or unnecessary generated files are included.

For substantial algorithm changes, include the evaluation conditions and metrics used to validate the result.
