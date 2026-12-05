# Releasing NanoSuperlattice

The package builds from `pyproject.toml` with setuptools 77 or later and is released under the MIT license (`LICENSE`). The distribution name is `nanosuperlattice`, and it installs two commands, `nanosuperlattice` (viewer) and `nanosuperlattice-integrations`.

Two GitHub Actions workflows build the sdist and wheel, run the test suite against the built wheel, and upload with trusted publishing, so no API token is stored anywhere.

| Workflow | Index | Starts when |
|---|---|---|
| `publish-testpypi.yml` | https://test.pypi.org/project/nanosuperlattice/ | you start it by hand |
| `publish-pypi.yml` | https://pypi.org/project/nanosuperlattice/ | you publish a GitHub Release, or start it by hand |

## One-time setup for the real PyPI

TestPyPI is already set up. For PyPI:

1. Create an account at https://pypi.org if you don't have one. It is separate from your TestPyPI account. Verify your email and turn on two-factor authentication.
2. Open https://pypi.org/manage/account/publishing/ and add a pending GitHub publisher with these values: project `nanosuperlattice`, owner `nxuanloc2026`, repository `NanoSuperlattice`, workflow `publish-pypi.yml`, environment `pypi`.
3. In the GitHub repository, open Settings → Environments, create an environment named `pypi`, and save it. It is a good idea to add yourself under Required reviewers. Every PyPI upload then waits for you to click Approve.

## Every release

1. Bump `__version__` in `nanosuperlattice/__init__.py`. A version can be uploaded only once, and a PyPI upload can never be replaced.
2. Run the tests: `python -m unittest discover -v tests`.
3. Commit and push to `main`.
4. Optional rehearsal: Actions → Publish to TestPyPI → Run workflow. Then install it from TestPyPI and try it:

   ```sh
   python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ nanosuperlattice
   ```

5. Open Releases → Draft a new release on GitHub. Create the tag `v<version>` on `main` (for example `v0.1.1`), add release notes, and click Publish release. The PyPI workflow starts on its own. It stops before uploading if the tag does not match `__version__`.
6. Check https://pypi.org/project/nanosuperlattice/ and run `pip install nanosuperlattice`.

## Build and check locally

```sh
python -m pip install --upgrade build twine
python -m build
python -m twine check --strict dist/*
```

`dist/` then holds `nanosuperlattice-<version>.tar.gz` (source, including the license, tests and examples) and `nanosuperlattice-<version>-py3-none-any.whl`. To upload from your computer instead of GitHub, use `python -m twine upload --repository testpypi dist/*` or `python -m twine upload dist/*` with an API token from that index's account settings. Use `__token__` as the user name.
