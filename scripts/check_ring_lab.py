"""Play the 53 GBd ring challenge from start to finish with Playwright."""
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
        page.locator("#lab-list .lab-card", has_text="53 GBd").click()
        box = page.locator("#ring-lab")
        expect(box).to_be_visible()

        def shot(name):
            page.wait_for_timeout(400)           # let the eye settle
            if shots:
                page.screenshot(path=str(Path(shots) / f"{name}.png"))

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

        say, following = box.locator(".rl-say"), box.locator(".rl-next")
        shot("1-question")
        expect(following).to_be_hidden()
        page.get_by_text("The ring stores light for too long").click()
        expect(say).to_contain_text("Not this time")
        page.get_by_text("The transistors are too weak").click()
        expect(say).to_contain_text("Yes")
        shot("1-answered")
        following.click()

        expect(following).to_be_hidden()
        slide("width", "15 µm")
        expect(say).to_contain_text("Keep going")
        slide("width", "20 µm")
        expect(say).to_have_class("rl-say met")
        shot("2-drive")
        following.click()

        expect(say).to_contain_text("Closed")
        shot("3-closed")
        good = page.evaluate("""() => { const w = RL_CHAPTERS[2].start.width;
            return [1, -1].map(p => rlData.grid.find(r => r.width === w && r.open >= .5 && r.polarity === p).pm); }""")
        slide("pm", f"{good[0]:+d} pm")
        expect(say).to_contain_text("One found")
        slide("pm", f"{good[1]:+d} pm")
        expect(say).to_contain_text("Both found")
        shot("3-both")
        following.click()

        width, pm = page.evaluate("""() => { const r = rlData.grid.filter(rlPasses)
            .sort((a, b) => a.energy - b.energy)[0]; return [r.width, r.pm]; }""")
        slide("width", "30 µm")
        shot("4-trying")
        page.locator(f'.rl-map [data-w="{width:g}"][data-pm="{pm}"]').click()
        expect(say).to_contain_text("cheapest driver in this grid")
        expect(box.locator(".rl-ending")).to_be_visible()
        assert page.locator(".rl-map rect.seen").count() == page.evaluate("rlData.grid.length")
        shot("4-done")
        page.set_viewport_size({"width": 390, "height": 844})
        shot("4-phone")
        assert page.evaluate("document.querySelector('#ring-lab').scrollWidth") <= 390
        page.set_viewport_size({"width": 1440, "height": 900})

        # the finished design opens as an ordinary circuit, solved live
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status:text('done')", timeout=600000)
        assert page.evaluate("state.instances.MN1.settings.w_um") == width
        expect(page.locator("#eye-trace")).to_have_value("popt")
        # and matches the saved run the lab showed
        worst = page.evaluate("""([w, pm]) => {
            const saved = rlData.at(w, pm).light, live = lastResult.traces.find(t => t.name === "popt").values;
            let worst = 0;
            for (let i = 0; i < saved.length; i++) {
              const at = (rlData.settle_ui + i / LAB_OSR) * rlData.samples_per_ui, j = Math.floor(at);
              worst = Math.max(worst, Math.abs(live[j] + (live[j + 1] - live[j]) * (at - j) - saved[i]));
            }
            return worst;
        }""", [width, pm])
        assert worst < 1e-3, f"live run differs from the saved run by {worst} mW"
        shot("5-editor")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    args = parser.parse_args()
    check(args.server, args.shots)
