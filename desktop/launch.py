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


def serve(data, port=8642):
    # ngspice's .lib parser splits absolute paths containing spaces.
    os.chdir(ROOT)
    compiler = ROOT / "bin" / ("openvaf-ir.exe" if WINDOWS else "openvaf-ir")
    library = "ngspice.dll" if WINDOWS else "libngspice.dylib"
    os.environ.update(PHOTONFLUX_DATA_DIR=str(data), PDK_ROOT="pdk",
                      NGSPICE_LIBRARY_PATH=str(ROOT / "pdk" / library),
                      OPENVAF_IR=str(compiler), PHOTONFLUX_OPENVAF_IR=str(compiler))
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

    # A stable origin preserves browser storage across launches and updates.
    http = server.ThreadingHTTPServer(("127.0.0.1", port), LocalHandler)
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
        http, url = serve(Path(tmp), port=0)
        assert b"photonflux" in urlopen(url).read().lower()
        for name in ("01_photodiode_tia", "06_sky130_nfet_ft"):
            body = urlopen(f"{url}/api/examples/{name}").read()
            try:
                result = json.load(urlopen(url + "/api/run", data=body, timeout=1200))
            except HTTPError as error:
                raise RuntimeError(error.read().decode()) from error
            if not result.get("ok"):
                raise RuntimeError(result.get("error", result))
            print(name, "passed", flush=True)
        http.shutdown()
        http.server_close()


def launch():
    import tkinter as tk
    from tkinter import ttk

    base = Path(os.environ["LOCALAPPDATA"]) if WINDOWS else Path.home() / "Library/Application Support"
    data = base / "Photonflux"
    data.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = (data / "desktop.log").open("w", encoding="utf-8", buffering=1)
    window = tk.Tk()
    window.title("Photonflux")
    status = ttk.Label(window, text="Starting the local solver…", wraplength=380)
    status.pack(padx=24, pady=20)
    button = ttk.Button(window, text="Open editor", state="disabled")
    button.pack(pady=(0, 16))
    ttk.Button(window, text="Quit Photonflux", command=window.destroy).pack(pady=(0, 16))

    def start():
        try:
            _, url = serve(data)
        except Exception as error:
            traceback.print_exc()
            status.config(text=f"Could not start Photonflux. {error}\nSee {data / 'desktop.log'}")
            return
        status.config(text=f"Running at {url}\nKeep this window open while you work.")
        button.config(state="normal", command=lambda: webbrowser.open(url))
        webbrowser.open(url)

    window.after(100, start)
    window.mainloop()


if __name__ == "__main__":
    smoke() if "--smoke" in sys.argv else launch()
