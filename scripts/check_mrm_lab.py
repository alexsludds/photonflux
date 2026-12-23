"""Play the ring transmitter lab from start to finish with Playwright."""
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
        page.click('[data-panel="learn"]')
        page.locator("#learn .lab-card", has_text="Designing a ring transmitter").click()
        box = page.locator("#mrm-lab")
        expect(box).to_be_visible()
        say, following = box.locator(".rl-say"), box.locator(".rl-next")

        def shot(name):
            page.wait_for_timeout(400)            # the score curves fill in over a few frames
            if shots:
                page.screenshot(path=str(Path(shots) / f"{name}.png"))

        def slide(knob, value):
            """Move a slider with the keyboard until it reads ``value``."""
            field = box.locator(f'[data-knob="{knob}"]')
            key = "Home"
            for _ in range(34):
                field.locator("input").press(key)
                page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                if field.locator("output").inner_text() == value:
                    return
                key = "ArrowRight"
            raise AssertionError(f"{knob} never reached {value}")

        def done():
            expect(say).to_have_class("rl-say met")

        expect(following).to_be_hidden()
        shot("1-testbench")
        box.locator(".rl-answers").get_by_text("TDECQ", exact=True).click()
        expect(following).to_be_hidden()
        box.locator(".rl-answers").get_by_text("Bit error rate", exact=True).click()
        done()
        following.click()

        expect(box.locator(".mr-bench")).to_be_hidden()
        shot("2-start")
        slide("lock", "−20 pm")                   # passes all three positions on the way
        done()
        shot("2-done")
        following.click()

        slide("kb", "8%")
        slide("lock", "−35 pm")
        done()
        shot("3-done")
        following.click()

        slide("radius", "7 µm")
        slide("kd", "0.3%")
        done()
        shot("4-done")
        following.click()

        page.get_by_text("All three", exact=True).click()
        page.get_by_text("Only the bit error rate").click()
        slide("mw", "2.25 mW")
        done()
        shot("5-done")
        following.click()

        balance = box.get_by_role("switch", name="Balance TDECQ against OMA")
        shot("6-start")
        slide("txpre", "1")
        shot("6-pre-only")
        slide("txpre", "2")
        slide("txpost", "2")
        expect(say).to_contain_text("Now switch the balance off")
        shot("6-balanced")
        balance.uncheck()
        done()
        shot("6-done")
        following.click()

        shot("7-start")
        slide("rxpre", "1")
        slide("rxpost", "3")
        shot("7-taps")
        balance.uncheck()
        done()
        shot("7-done")
        following.click()

        box.get_by_role("switch", name="Level correction").check()
        slide("lock", "−30 pm")
        done()
        shot("8-done")
        following.click()

        slide("radius", "7 µm")
        slide("kd", "0.3%")
        box.get_by_role("switch", name="Level correction").check()
        slide("mw", "2.25 mW")
        done()
        shot("9-done")
        for pick in ("RLM", "TDECQ", "OMA − TDECQ", "Bit error rate"):
            box.get_by_role("button", name=pick, exact=True).click()
            expect(box.get_by_role("button", name=pick, exact=True)).to_have_attribute("aria-pressed", "true")
            shot("9-best-" + pick.split()[0].lower() + ("-net" if "−" in pick else ""))
        box.get_by_role("button", name="Your design", exact=True).click()
        done()
        page.emulate_media(color_scheme="light")
        shot("9-light")
        page.emulate_media(color_scheme="dark")
        page.set_viewport_size({"width": 390, "height": 844})
        shot("9-phone")
        assert page.evaluate("document.querySelector('#mrm-lab').scrollWidth") <= 390
        page.set_viewport_size({"width": 1440, "height": 900})

        # the editor's solver puts the settled outer levels where the lab does
        want = page.evaluate("""() => { const s = mrScope({ ...MR_CHAPTERS.at(-1).start, radius: 7, kd: .003, even: true, mw: 2.25 });
            return [Math.min(...s.light) * 2.25, Math.max(...s.light) * 2.25]; }""")
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status.ok", timeout=600000)
        got = page.evaluate("""() => { const t = lastResult.traces.find(t => t.name === 'popt'), v = t.values.slice(t.values.length / 10);
            return [Math.min(...v), Math.max(...v)]; }""")
        assert all(abs(g - w) < 0.03 for g, w in zip(got, want)), f"the editor's light spans {got} mW, the lab's {want}"
        shot("10-editor")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    args = parser.parse_args()
    check(args.server, args.shots)
