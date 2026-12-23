"""Play the guided experiments in tests/lab-plays.json from start to finish with Playwright."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PLAYS = json.loads((Path(__file__).parent.parent / "tests/lab-plays.json").read_text())


def play(page, server, lab, shots, editor):
    spec = PLAYS[lab]
    page.goto(server)
    page.click('[data-panel="learn"]')
    page.locator("#learn .lab-card", has_text=spec["card"]).click()
    box = page.locator(f"#{lab}-lab")
    expect(box).to_be_visible()

    def shot(name):
        page.wait_for_timeout(250)
        if shots:
            page.screenshot(path=str(Path(shots) / f"{lab}-{name}.png"))

    def fits():
        """Nothing sticks out sideways, and every figure has a size."""
        assert box.evaluate("b => b.scrollWidth <= innerWidth")
        assert box.locator(".lk-figs :is(svg, canvas)").evaluate_all("a => a.every(e => e.clientHeight > 80 || e.getBoundingClientRect().height > 80)")
        assert box.locator(".katex-error").count() == 0
        wide = box.locator(".rl-derive .katex-display").evaluate_all("a => a.filter(e => e.scrollWidth > e.clientWidth + 1).map(e => [e.scrollWidth - e.clientWidth, e.textContent.slice(0, 60)])")
        assert not wide, wide

    guided = lab in {"amp", "gm", "tia", "drv", "da", "dm"}
    for i, moves in enumerate(spec["moves"], 1):
        expect(box.locator("nav .on")).to_contain_text(f"{i}. ")
        fits()
        shot(f"{i}-start")
        if guided:
            expect(box.locator(".lk-context span")).not_to_be_empty()
            expect(box.locator(".lk-pinned")).to_have_count(0)
            expect(box.locator(".lk-predict button")).to_have_count(2)
            expect(box.locator(".lk-hints li")).to_have_count(0)
            expect(box.locator(".lk-takeaway")).to_be_hidden()
            if i == 1:
                box.locator(".lk-predict button").first.click()
                expect(box.locator(".lk-predict p")).not_to_be_empty()
                for _ in range(3):
                    box.locator(".lk-hints button").click()
                expect(box.locator(".lk-hints li")).to_have_count(3)
                before = box.locator(".rl-stats dd:first-of-type").all_text_contents()
                box.get_by_role("button", name="Pin reference").click()
        for move in moves:
            part = box.locator(f"""[data-go='{json.dumps(move, separators=(",", ":"))}']""")
            if part.count():             # a click in the figure does this
                part.click()
                continue
            for knob, value in move.items():
                box.locator(f'[data-knob="{knob}"] input').evaluate(
                    """(e, [names, knob, value]) => {
                      if (e.type === 'checkbox') e.checked = value; else e.value = eval(names[2])[knob].values.indexOf(value);
                      e.dispatchEvent(new Event('input'));
                    }""", [spec["names"], knob, value])
            page.wait_for_timeout(120)
        right = page.evaluate(f"({spec['names'][0]}[{i - 1}].answers || []).filter(a => a[2]).map(a => a[0])")
        say = box.locator(".rl-say")
        for button in box.locator(".rl-answers button").all():       # a wrong answer gets its reply, whatever the settings say
            if button.inner_text() not in right and "met" not in say.get_attribute("class").split():
                before = say.inner_text()
                button.click()
                assert say.inner_text() not in ("", before), f"chapter {i}: no reply to {button.inner_text()!r}"
        for label in right:
            box.locator(".rl-answers button", has_text=label).click()
        expect(box.locator(".rl-say")).to_have_class("rl-say met", timeout=20000)
        fits()
        shot(f"{i}-done")
        if guided:
            expect(box.locator(".lk-takeaway")).to_be_visible()
            if i == 1:
                assert box.locator(".lk-pinned").all_text_contents() == ["Pinned " + v for v in before]
                box.get_by_role("button", name="Restore", exact=True).click()
                assert box.locator(".rl-stats dd:first-of-type").all_text_contents() == before
                box.get_by_role("button", name="Clear", exact=True).click()
                expect(box.locator(".lk-pinned")).to_have_count(0)
        if i == 2 or i == len(spec["moves"]):
            page.emulate_media(color_scheme="light")
            shot(f"{i}-light")
            page.emulate_media(color_scheme="dark")
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(200)
            fits()
            if shots:
                box.locator(".rl-stage").screenshot(path=str(Path(shots) / f"{lab}-{i}-phone.png"))
            page.set_viewport_size({"width": 1440, "height": 900})
        if i < len(spec["moves"]):
            box.locator(".rl-next").click()
    if editor and box.locator(".rl-edit").is_visible():
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status.ok", timeout=900000)
        page.wait_for_timeout(1500)
        shot("editor")


def check(server, labs, shots=None, editor=True):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="dark")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for lab in labs:
            play(page, server, lab, shots, editor)
            assert not errors, errors
            print(lab, "ok")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--lab", action="append", choices=PLAYS, help="only this one; may repeat")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    parser.add_argument("--no-editor", action="store_true", help="skip solving the final design in the editor")
    args = parser.parse_args()
    check(args.server, args.lab or PLAYS, args.shots, not args.no_editor)
