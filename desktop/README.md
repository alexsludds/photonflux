# Photonflux desktop

Download the ZIP for your computer from [GitHub Releases](https://github.com/alexsludds/photonflux/releases).
Extract the whole archive. On Apple Silicon, move **Photonflux.app** to Applications.
On Windows x64, keep **Photonflux.exe** together with the files in its folder.
The builds are unsigned and macOS builds are not notarized.

Open Photonflux to start the solver. The editor opens in your default browser
at `http://127.0.0.1:8642`. If you close the tab, click **Open editor** in
the launcher. **Quit Photonflux** stops the local server and any running simulation.
Close any development server using port 8642 before starting the app.

The browser keeps the workspace in local storage. Export important schematics
as JSON before clearing browser data or switching browsers. Uploaded models,
Touchstone files, cached models and `desktop.log` live in
`~/Library/Application Support/Photonflux` or `%LOCALAPPDATA%\Photonflux`.
The first run of a SKY130 geometry can take several minutes to extract model
parameters. Only open models you trust.

## Building a release

Run [Desktop](../.github/workflows/desktop.yml) manually for test artifacts.
A push of a `v*` tag builds both targets and creates one GitHub Release.
The release job waits for both ZIPs. Each build moves the application to a
different directory and runs examples 01 and 06 through its local HTTP API
using the packaged Python, OpenVAF, ngspice, SKY130 data and BSIM4 library.

For a local build, use a clean checkout with Python 3.12, `uv`, Git, Rust
and native build tools. On macOS install Homebrew `llvm@20`, `zstd` and
`libngspice`. On Windows use an x64 Visual Studio developer shell with
MinGW GCC also on PATH. Run from the repository root.

```sh
python -m pip install zstandard
python desktop/build.py
```

The build fetches the pinned OpenVAF source, Python runtime and SKY130 data.
The desktop bundle includes the Photonflux AMI models, stateye and BoTorch.
Vendor kits and the optional Docker bridge for foreign AMI binaries are excluded.
