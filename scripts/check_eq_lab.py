"""Play the PAM4 equalization lab from start to finish with Playwright."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(server, shots=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(server)
        page.click('[data-panel="library"]')
        page.locator("#lab-list .lab-card", has_text="Reopening a PAM4").click()
        box = page.locator("#eq-lab")
        expect(box).to_be_visible()
        expect(box.locator("h2")).to_have_text("Reopening a PAM4 electrical eye with equalization")
        say, following = box.locator(".rl-say"), box.locator(".rl-next")

        def shot(name):
            page.wait_for_timeout(300)
            if shots:
                page.screenshot(path=str(Path(shots) / f"eq-{name}.png"))

        def slide(knob, value):
            """Move a slider with the keyboard until it reads ``value``."""
            field = box.locator(f'[data-knob="{knob}"]')
            key = "Home"
            for _ in range(30):
                field.locator("input").press(key)
                page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                if field.locator("output").inner_text() == value:
                    return
                key = "ArrowRight"
            raise AssertionError(f"{knob} never reached {value}")

        def passed(text, name):
            expect(say).to_have_class("rl-say met")
            expect(say).to_contain_text(text)
            shot(name)

        shot("1-start")
        page.get_by_text("Symbols run into each other").click()
        expect(say).to_contain_text("Now lengthen the trace")
        expect(following).to_be_hidden()
        slide("loss", "12 dB")
        page.get_by_text("Random noise").click()
        expect(say).to_contain_text("perfectly quiet")
        page.get_by_text("Symbols run into each other").click()
        passed("inter-symbol interference", "1-trace")
        for knob, start, value, text, name in [
            ("post", "−0.20", "−0.40", "squeezes the levels", "2-tx"),
            ("peaking", "5 dB", "11 dB", "lifted both", "3-ctle"),
            ("ffe", None, "2 taps", "Two taps are enough", "4-ffe"),
            ("dfe", "2 taps", "4 taps", "subtracting a known value", "5-dfe"),
        ]:
            following.click()
            expect(following).to_be_hidden()
            if start:
                slide(knob, start)
                expect(following).to_be_hidden()
            slide(knob, value)
            passed(text, name)
            if knob == "ffe":
                for n in (3, 4, 5):
                    slide(knob, f"{n} taps")
                    expect(say).to_contain_text(f"with {n} taps")
        following.click()
        shot("6-start")
        slide("ffe", "3 taps")
        slide("dfe", "3 taps")
        expect(say).to_contain_text("Which can you do without?")
        expect(box.locator(".rl-stats")).not_to_contain_text("eye")
        slide("post", "off")
        slide("peaking", "off")
        passed("That is the fewest", "6-done")
        assert box.locator(".eq-solo tr").count() == 5
        page.set_viewport_size({"width": 390, "height": 844})
        shot("6-phone")
        assert page.evaluate("document.querySelector('#eq-lab').scrollWidth") <= 390
        page.set_viewport_size({"width": 1440, "height": 900})

        # the finished design opens as an ordinary circuit, solved live
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status:text('done')", timeout=120000)
        expect(page.locator("#link-report #link-table").first).to_be_visible()
        shot("7-editor")
        live = page.evaluate("""() => {
            const run = eqRun({ loss: 20, post: 0, peaking: 0, ffe: 3, dfe: 3 }), want = eqWave(eqData, run);
            const got = lastResult.traces.find(t => t.name === "vout").values, off = [];
            lastResult.x.forEach((t, i) => {
              const at = t / eqData.ui * LAB_OSR, j = Math.floor(at), n = want.length;
              if (at < 100 * LAB_OSR) return;      // the solver starts from rest, the lab repeats forever
              off.push(got[i] - want[j % n] - (want[(j + 1) % n] - want[j % n]) * (at - j));
            });
            // The lab leaves out the DC level, which the solver settles to over hundreds of UI.
            let worst = 0;
            for (let i = 0; i + 160 <= off.length; i += 160) {
              const part = off.slice(i, i + 160), mean = labMean(part);
              worst = Math.max(worst, ...part.map(x => Math.abs(x - mean)));
            }
            return { worst, swing: Math.max(...want) - Math.min(...want),
              lab: run.snr, live: lastResult.link.snr_db, taps: lastResult.link.ffe_taps.length + lastResult.link.dfe_taps.length };
        }""")
        print(live)
        assert live["worst"] < 0.01 * live["swing"], live
        assert live["taps"] == 6 and abs(live["live"] - live["lab"]) < 1, live
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    args = parser.parse_args()
    check(args.server, args.shots)
