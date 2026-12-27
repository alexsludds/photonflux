"""Start the bundled Photonflux server and keep its lifetime visible."""
import json
import os
import sys
import threading
import traceback
import webbrowser
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
sys.path.insert(0, str(ROOT / "webapp"))


PORT = 8642


def hide_consoles():
    """Keep the Verilog-A compiler from flashing a console window: the app has
    none of its own, so Windows would open one for every program it starts."""
    import subprocess

    class Popen(subprocess.Popen):
        def __init__(self, *args, creationflags=0, **kwargs):
            super().__init__(*args, creationflags=creationflags |
                             subprocess.CREATE_NO_WINDOW, **kwargs)

    subprocess.Popen = Popen


def running(url):
    """Whether a Photonflux server already answers at url."""
    try:
        return b"photonflux" in urlopen(url, timeout=2).read().lower()
    except OSError:
        return False


def serve(data, port=PORT):
    if WINDOWS:
        hide_consoles()
    # ngspice's .lib parser splits absolute paths containing spaces.
    os.chdir(ROOT)
    compiler = ROOT / "bin" / ("openvaf-ir.exe" if WINDOWS else "openvaf-ir")
    library = "ngspice.dll" if WINDOWS else "libngspice.dylib"
    os.environ.update(PHOTONFLUX_DATA_DIR=str(data), PDK_ROOT="pdk",
                      NGSPICE_LIBRARY_PATH=str(ROOT / "pdk" / library),
                      OPENVAF_IR=str(compiler), PHOTONFLUX_OPENVAF_IR=str(compiler),
                      PHOTONFLUX_JAX_CACHE=str(data / "xla"))
    os.environ.pop("SKY130_NGSPICE_LIB", None)
    import server

    class LocalHandler(server.Handler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if (self.headers.get("Host") != host or
                    self.headers.get("Origin", url) != url):
                self.send_error(403)
                return False
            return True

    class Server(server.ThreadingHTTPServer):
        # On Windows SO_REUSEADDR lets a second process bind a port that is
        # already listening; requests would then go to either server.
        allow_reuse_address = not WINDOWS

    # A stable origin preserves browser storage across launches and updates.
    http = Server(("127.0.0.1", port), LocalHandler)
    host = f"127.0.0.1:{http.server_port}"
    url = "http://" + host
    server._load_engine()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    return http, url


def smoke():
    import tempfile
    import osdi_loader
    import stateye
    import botorch
    import tkinter
    tkinter.Tk().destroy()
    with tempfile.TemporaryDirectory() as tmp:
        # real data folders have spaces (Application Support) and may not be ASCII
        data = Path(tmp) / "Application Support é"
        data.mkdir()
        http, url = serve(data, port=0)
        assert b"photonflux" in urlopen(url).read().lower()
        # photonics, a SKY130 FET, the bundled IBIS-AMI Tx/Rx libraries, and a layout
        for route, name in (("run", "01_photodiode_tia"), ("run", "06_sky130_nfet_ft"),
                            ("run", "50_ami_serdes_link"), ("layout", "46_mrm_pam4_tdecq")):
            body = urlopen(f"{url}/api/examples/{name}").read()
            try:
                result = json.load(urlopen(f"{url}/api/{route}", data=body, timeout=1200))
            except HTTPError as error:
                raise RuntimeError(error.read().decode()) from error
            if not result.get("ok"):
                raise RuntimeError(result.get("error", result))
            print(name, route, "passed", flush=True)
        http.shutdown()
        http.server_close()


def launch():
    import tkinter as tk
    from tkinter import ttk

    base = Path(os.environ["LOCALAPPDATA"]) if WINDOWS else Path.home() / "Library/Application Support"
    data = base / "Photonflux"
    data.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{PORT}"
    if running(url):            # already open: show it instead of starting twice
        webbrowser.open(url)
        return
    sys.stdout = sys.stderr = (data / "desktop.log").open("w", encoding="utf-8", buffering=1)
    window = tk.Tk()
    window.title("Photonflux")
    status = ttk.Label(window, text="Starting the local solver…", wraplength=380)
    status.pack(padx=24, pady=20)
    button = ttk.Button(window, text="Open editor", state="disabled")
    button.pack(pady=(0, 16))
    ttk.Button(window, text="Quit Photonflux", command=window.destroy).pack(pady=(0, 16))

    def ready(url):
        status.config(text=f"Running at {url}\nKeep this window open while you work.")
        button.config(state="normal", command=lambda: webbrowser.open(url))
        webbrowser.open(url)

    def failed(error):
        status.config(text=f"Could not start Photonflux. {error}\nSee {data / 'desktop.log'}")

    outcome = []

    def start():
        # importing the solver takes a while; keep the window responsive
        try:
            _, url = serve(data)
        except Exception as error:  # noqa: BLE001 - shown to the user
            traceback.print_exc()
            outcome.append((failed, error))
        else:
            outcome.append((ready, url))

    def poll():
        # Tk 9 drops after() calls made from other threads, so only the main
        # thread touches Tk: it polls for the worker's result.
        if outcome:
            handler, value = outcome[0]
            handler(value)
        else:
            window.after(100, poll)

    threading.Thread(target=start, daemon=True).start()
    poll()
    window.mainloop()
    # interpreter shutdown can wait on a solve still running in another thread
    os._exit(0)


if __name__ == "__main__":
    smoke() if "--smoke" in sys.argv else launch()
