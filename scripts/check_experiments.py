"""Exercise the experiments UI on a live server with Playwright."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from playwright.sync_api import sync_playwright


def check(server):
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(60000)
        page.goto(server)
        page.wait_for_selector("#tabs .stab.active")
        page.evaluate("""async () => {
            const doc = await (await fetch("/api/examples/01_photodiode_tia")).json();
            newTab(); loadDocument(doc); await runSim();
        }""")
        page.click("#pin-run")
        page.evaluate("state.instances.TIA1.settings.gain_ohm = 1000; runSim()")
        page.wait_for_selector("#compare-run:enabled")
        page.click("#compare-run")
        page.wait_for_selector("#experiments[open]")
        row = page.locator("#experiments tr").filter(has_text="vout peak-to-peak")
        _, before, after, _ = row.locator("td").all_text_contents()
        assert math.isclose(float(after)/float(before), 5, rel_tol=.001)
        assert "TIA1.gain_ohm" in page.inner_text("#experiments")
        with page.expect_download() as svg:
            page.get_by_text("Download SVG", exact=True).click()
        assert ElementTree.parse(svg.value.path()).getroot().tag.endswith("}svg")
        page.check("#exp-eyes")
        assert page.locator(".exp-charts svg").count() == 2
        page.click("#exp-close")
        page.select_option("#instrument select", "light")
        page.wait_for_selector("#instrument-overlay text")
        assert "dBm" in page.text_content("#instrument-overlay")
        page.select_option("#instrument select", "time")
        page.wait_for_selector("#instrument input:visible")
        page.click("#share-run")
        page.fill("#experiments textarea", "Test conclusion")
        page.check("#exp-sources")
        with page.expect_download() as file:
            page.get_by_text("Download experiment JSON", exact=True).click()
        path = Path(tmp) / "experiment.json"
        file.value.save_as(path)
        doc = json.loads(path.read_text())
        assert doc["manifest"]["packages"]["jax"] and doc["result"]["ok"]
        assert doc["notesText"] == "Test conclusion"
        page.get_by_text("Create link", exact=True).click()
        url = page.locator("#experiments input[readonly]").input_value()
        page.goto(url)
        page.get_by_text("Open in new tab", exact=True).click()
        page.wait_for_selector("#run-source:text('Restored')")
        page.fill("#glob-baud", "15G")
        page.press("#glob-baud", "Enter")
        page.wait_for_selector("#run-source.stale")
        page.reload()
        # with no results on screen, the history is reached from the main menu
        page.wait_for_selector("#history-run:has-text('History (3)')", state="attached")
        page.click("#btn-menu")
        page.get_by_text("Run history…", exact=True).click()
        page.locator("#experiments section button:text('Restore')").first.click()
        page.wait_for_selector("#compare-run:enabled")
        page.click("#btn-newtab")
        page.set_input_files("#file-load", path)
        page.get_by_text("Open in new tab", exact=True).click()
        page.click("#robust-run")
        page.fill("#rb-n", "2")
        page.click("#rb-nominal")
        page.fill("#rb-x input", "1")
        page.click("#rb-run")
        page.wait_for_selector("#rb-results canvas")
        assert "Sample yield 2/2" in page.inner_text("#rb-results")
        page.get_by_text("Open worst eye in new tab", exact=True).click()
        page.wait_for_selector("#run-source:text('robustness')")

        # a hostile link: markup in names, colours, results and the log stays text,
        # and an inline handler would not run even if some got through
        evil = """'"><img src=x onerror="window.pwned=1">"""
        for tr in doc["result"]["traces"]:
            tr["name"] = tr["probe"] = evil
        doc["result"]["log"] = [evil]
        doc["result"]["optim"] = {"best": [{"inst": evil, "param": evil, "value": 1}], "sens": [1],
                                  "objective": evil, "evals": evil, "best_obj": 1}
        for sch in (doc["schematic"], doc["payload"]["schematic"]):
            sch["probes"][0].update(name=evil, color=evil)
            sch["instances"][evil] = sch["instances"].pop("TIA1")
            sch["wires"] = [w for w in sch["wires"] if "TIA1" not in json.dumps(w)]
        path.write_text(json.dumps(doc))
        page.set_input_files("#file-load", path)
        page.get_by_text("Open in new tab", exact=True).click()
        page.wait_for_selector("#run-source:text('Restored')")
        page.evaluate("selection = {kind: 'probe', id: 0}; renderInspector(); renderLink(); renderEye()")
        assert "<img" in page.text_content("#log-pre") and "<img" in page.text_content("#link-report")
        assert page.locator("img[src=x]").count() == 0
        page.evaluate("""() => {
            document.body.insertAdjacentHTML("beforeend", '<img src=x onerror="window.pwned=1">');
        }""")
        page.wait_for_timeout(300)
        assert page.evaluate("window.pwned") is None

        # looking through a flow's steps is not an edit
        for name in ("49_cmr_flow_106g_tw", "54_ami_npo_tw_mzm", "57_sky130_tia_rx"):
            assert page.evaluate("""async (name) => {
                const doc = await (await fetch("/api/examples/" + name)).json();
                newTab(); loadDocument(doc);
                const t = tabs[activeTab], before = JSON.stringify(t.flow.steps);
                for (let i = t.flow.steps.length - 1; i >= 0; i--) flowSelect(i);
                return JSON.stringify(t.flow.steps) === before;
            }""", name), name
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    check(parser.parse_args().server)
