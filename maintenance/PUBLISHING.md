# Publishing Gana

1. Check the release commit on `main`. Confirm the package version, citation
   metadata and matching changelog entry. The changelog supplies the release
   notes. Check that the required workflows have passed for this commit.
2. Run [Build Gana release artifacts](../.github/workflows/release-artifacts.yml)
   on `main`. Review the notebook checks, source archive, installed-wheel tests
   and checksums. The build produces wheels for Linux x64, Windows x64, Intel
   macOS and Apple Silicon. Record the successful run ID and commit.
3. With release approval, run [Publish Gana release](../.github/workflows/publish.yml)
   on the same `main` commit. Enter the build run ID as `build_run_id`. If
   `main` has advanced, review and rebuild the new commit before publishing.
4. Check the PyPI files and their hashes, the clean wheel installation,
   the GitHub release and the published documentation. The tag is the
   package version without a leading `v`.
