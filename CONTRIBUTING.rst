.. highlight:: shell

============
Contributing
============

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------------

Report Bugs
~~~~~~~~~~~

Report bugs at https://github.com/optbrea/diffractio/issues.

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

Write Documentation
~~~~~~~~~~~~~~~~~~~

Python diffraction and interference could always use more documentation, whether as part of the
official Python diffraction and interference docs, in docstrings, or even on the web in blog posts,
articles, and such.

Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue at https://github.com/optbrea/diffractio/issues.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions are welcome :)

Get Started!
------------

Ready to contribute? Here's how to set up `diffractio` for local development. Python 3.10 or later is needed.

1. Fork the `diffractio` repo on GitHub.
2. Clone your fork locally::

    $ git clone git@github.com:your_name_here/diffractio.git
    $ cd diffractio

3. Create a virtual environment, and install diffractio in development mode with all the tools
   (tests, code style and documentation)::

    $ python -m venv .venv
    $ source .venv/bin/activate        # in Windows: .venv\Scripts\activate
    $ pip install -r requirements_dev.txt

4. Create a branch for local development::

    $ git checkout -b name-of-your-bugfix-or-feature

   Now you can make your changes locally.

5. When you're done making changes, format the code with ruff and check that the tests pass::

    $ ruff format diffractio tests
    $ pytest

   ``pytest -n 4`` runs the tests in 4 processes. With ``tox`` they run in all the versions of Python
   that you have installed.

   The figures and data of the tests are saved in ``tests_results/last``, which is emptied at the start of each
   run. To keep them, for example to compare two versions, use ``pytest --results=before``: they are saved in
   ``tests_results/before``.

   The figures can be compared automatically with a set of accepted figures, ``tests_results/base``::

    $ pytest -n 4 --compare      # runs the tests and compares the figures with the accepted ones
    $ pytest --accept            # does not run tests: the last figures are the accepted ones from now on

   The first time, run ``pytest`` and ``pytest --accept`` before changing the code. Then, after the changes,
   ``pytest --compare`` writes ``tests_results/comparison/index.html``, with each figure that changed: before, now
   and the difference. The comparison informs, but does not fail: look at the figures, and accept them if the
   changes are right.

6. Commit your changes and push your branch to GitHub::

    $ git add .
    $ git commit -m "Your detailed description of your changes."
    $ git push origin name-of-your-bugfix-or-feature

7. Submit a pull request to the branch ``main`` through the GitHub website.

Pull Request Guidelines
-----------------------------

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated: write the docstring of the
   new function, and add the change to HISTORY.rst. A new module has also to be added to
   docs/modules.rst.
3. The tests should pass in all the supported versions of Python (3.10 to 3.14). GitHub Actions runs
   them in each pull request: https://github.com/optbrea/diffractio/actions

Tips
----

To run a subset of tests::

    $ pytest tests/test_diffractio.py
    $ pytest -k BWPM

To generate the documentation in docs/_build/html (it needs the program pandoc)::

    $ make docs


Publishing a version
--------------------

A reminder for the maintainers. The versions are published by hand: GitHub Actions only runs the tests.

1. Write the changes in HISTORY.rst, and the main ones in NEW.rst, with the date of the version.
   Update also ``date-released`` in CITATION.cff and docs/CITATION.cff.
2. Commit all the changes, and check that the tests pass.
3. Change the version number, which also creates the commit and the tag::

    $ bump2version minor  # possible: major / minor / patch
    $ git push
    $ git push --tags

4. Generate the package, in an empty dist folder, and upload it to PyPI::

    $ python -m build
    $ twine check dist/*
    $ twine upload dist/*

5. Add the DOI of the new version in Zenodo to CITATION.cff and docs/CITATION.cff.
