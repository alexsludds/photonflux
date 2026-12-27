# Photonflux desktop

Download the ZIP for your computer from [GitHub Releases](https://github.com/alexsludds/photonflux/releases) and extract the whole archive.

* **Mac** (Apple Silicon, macOS 15 or newer): move **Photonflux.app** to Applications.
* **Windows** (x64): keep **Photonflux.exe** together with the files in its folder.

The apps are not signed, so the first launch needs one extra step:

* **Mac:** open the app, dismiss the warning, then go to System Settings →
  Privacy & Security and click **Open Anyway**.
* **Windows:** if SmartScreen appears, click **More info** → **Run anyway**.

Open Photonflux to start the solver. The editor opens in your default browser
at `http://127.0.0.1:8642`. If you close the tab, click **Open editor** in
the launcher. **Quit Photonflux** stops the local server and any running simulation.
Opening it again while it runs just reopens the editor. Close any development
server on port 8642 first: the app would open that instead.

The browser keeps the workspace in local storage. Export important schematics
as JSON before clearing browser data or switching browsers. Uploaded models,
Touchstone files, cached models and `desktop.log` live in
`~/Library/Application Support/Photonflux` or `%LOCALAPPDATA%\Photonflux`.
The first run of a SKY130 geometry can take several minutes to extract model
parameters. Only open models you trust.

## Building a release

[Desktop](../.github/workflows/desktop.yml) builds every pull request that
touches the app, for both systems; run it manually for test artifacts. After each merge to main,
it publishes a GitHub Release `v<version>` if `pyproject.toml` has a version
that has not been released yet. The build moves the application to a
different directory and runs examples 01, 06 and 50 through its local HTTP API
using the packaged Python, OpenVAF, ngspice, SKY130 data and BSIM4 library.

For a local build, use a clean checkout on an Apple Silicon Mac with Python
3.12, `uv`, Git, Rust, the Xcode command-line tools, and Homebrew `llvm@20`,
`zstd` and `libngspice`. On Windows, use an x64 Visual Studio developer shell
with MinGW GCC and 7-Zip also on PATH. Run from the repository root.

```sh
python -m pip install zstandard
python desktop/build.py
```

Homebrew's `libngspice` only runs on the macOS it was built for, so a build
made on a newer Mac than the CI runner needs, for example, `MIN_MACOS=26.0`.

The compiler is kept in `desktop/compiler-bin`; delete it to build it again.
The build fetches the pinned OpenVAF source, Python runtime and SKY130 data.
The desktop bundle includes the Photonflux AMI models, stateye and BoTorch.
Vendor kits and the optional Docker bridge for foreign AMI binaries are excluded.
