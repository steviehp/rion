# Automated tests

Fast checks that run without a GPU, a model, or the web app. Uses Python's built-in `unittest`, so
nothing extra is installed (pytest can also run these if you add it later).

Run everything from the repo root:

    .venv/bin/python -m unittest discover -s tests -v

or one file:

    .venv/bin/python -m unittest tests.test_context_pack -v

Rules for new tests: no GPU, no network, no writing into `data/` or `rion_memory/` (use a temp folder),
and each file stays under a few seconds. Model-quality checks are cycles, not tests.
