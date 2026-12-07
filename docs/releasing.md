# Releasing

A release is a signed version tag. Pushing it runs the Release workflow, which tests the code, builds
and pushes the container image to GitHub's registry, and (when set up) publishes the package to PyPI.

1. Set the version in `pyproject.toml`, run `uv lock`, and add the version's section to
   `CHANGELOG.md`.
2. Run the checks: `make check` and `make bench` (the second recomputes every benchmark table from the
   committed results; it must leave no differences).
3. Commit, tag and push:

   ```bash
   git tag -s vX.Y.Z -m "CiteVet X.Y.Z"
   git push origin main
   git push origin vX.Y.Z
   ```

   Push one tag at a time: GitHub doesn't start workflows for tags pushed more than three at once.
4. Write the release notes on GitHub (Releases → Draft a new release → the tag).

## PyPI (optional)

The Release workflow's `pypi` job publishes with PyPI's trusted publishing, so no token is stored
anywhere. To turn it on once:

1. On pypi.org, add a pending publisher for the project `citevet`: owner `UtsavJain07`, repository
   `CiteVet`, workflow `release.yml`, environment `pypi`.
2. In the GitHub repository, add the variable `PYPI_PUBLISH` with the value `true`
   (Settings → Secrets and variables → Actions → Variables).

The next version tag then publishes the sdist and wheel built by `uv build`. A version number can be
published to PyPI only once.

## The container image and the demo

The image `ghcr.io/utsavjain07/citevet:X.Y.Z` (and `:latest`) is pushed on every version tag. The
Deploy workflow redeploys the Render service when the secret `RENDER_DEPLOY_HOOK_URL` is set; see
[deploy.md](deploy.md).
