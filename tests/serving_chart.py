"""Check the offline serving chart on desktop and mobile in a fresh headless browser."""

import argparse
from pathlib import Path

from browser import browser, logs_clean


def select(driver, element, value):
    driver.js(
        """const el=document.getElementById(arguments[0]);
        el.value=arguments[1];
        el.dispatchEvent(new Event('change'));""",
        element,
        value,
    )


def verify(driver, width, height, device, screenshots):
    def capture(name, section=None):
        if screenshots:
            if section:
                driver.js(
                    """document.getElementById(arguments[0]).closest('section')
                    .scrollIntoView({block:'center'})""",
                    section,
                )
            else:
                driver.js("window.scrollTo(0,0)")
            driver.screenshot(screenshots / f"chart-{name}{device}.png")

    def check(group, index):
        assert driver.js(
            """const buttons=document.querySelectorAll('#'+arguments[0]+' button');
               return [...buttons].every((b,i)=>b.getAttribute('aria-pressed')===
                String(arguments[1]===i+1)) && document.documentElement.scrollWidth<=innerWidth &&
                !document.body.innerText.match(/undefined|NaN|Infinity/);""",
            group,
            index,
        )

    driver.size(width, height, width < 600)
    for i in [1, 2, 5, 4, 6, 7, 3]:
        driver.click(f"#sizes > button:nth-child({i})")
        for phase in (["live"] if i > 5 else []) + ["cold", "edit", "repeat"]:
            select(driver, "phase", phase)
            clients, bars, speed = driver.js(
                """return [document.querySelectorAll('#clients tr').length,
                    document.querySelectorAll('#bars .bar').length,
                    document.querySelector('#metrics b').innerText]"""
            )
            assert clients == (3 if i > 5 and phase == "cold" else [1, 2, 4, 4, 4, 4, 4][i - 1])
            if phase == "repeat":
                assert bars == [2, 3, 3, 2, 2, 2, 2][i - 1]
            else:
                assert bars == (2 if i == 6 and phase == "live" else 1)
            reused, fresh = driver.js(
                """return [document.querySelector('#metrics div:last-child b').innerText,
                   [...document.querySelectorAll('#clients tr')].map(r=>r.cells[2].innerText)]"""
            )
            assert (reused == "100.00%") == (phase == "repeat")
            assert all((count == "0") == (phase == "repeat") for count in fresh)
            if i == 7 and phase == "cold":
                assert fresh == ["33", "32", "40"] and reused == ">99.99%"
            assert float(speed) > 0
            check("sizes", i)
    capture("")
    driver.click("#sizes > button:nth-child(6)")
    select(driver, "phase", "live")
    capture("live-")
    driver.click("#sizes > button:nth-child(3)")
    assert driver.js("return document.querySelector('#phase').value === 'cold'")
    for metric, columns in [("latency", 8), ("speed", 9)]:
        select(driver, "metric", metric)
        assert driver.js("return document.querySelectorAll('#single tr').length") == 9
        assert driver.js("return document.querySelectorAll('#single tr.current').length") == 7
        assert driver.js("return document.querySelectorAll('#soloLabels th').length") == columns
        check("sizes", 3)
        capture(metric + "-", "metric")
    for mode in ["serial", "concurrent"]:
        select(driver, "agentMode", mode)
        for i in range(1, 5):
            driver.click(f"#lanes button:nth-child({i})")
            title = driver.js("return document.querySelector('#agentTitle').textContent")
            assert title.startswith(f"Client {i} ")
            assert driver.js("return document.querySelectorAll('#agentTurns tr').length") == 6
            assert driver.js("return document.querySelectorAll('#lanes .interval').length") == 96
            check("lanes", i)
        capture(mode + "-", "agentMode")
    for ram in ["2", "5"]:
        select(driver, "parked", ram)
        for trial in ["0", "1", "2"]:
            select(driver, "trial", trial)
            assert driver.js("return document.querySelectorAll('#burst .interval').length") == 27
            assert driver.js(
                """const rows=[...document.querySelectorAll('#burst button')];
                return rows.every(b=>b.offsetHeight===rows[0].offsetHeight
                    && b.lastChild.scrollWidth<=b.lastChild.clientWidth)"""
            )
            for i in range(1, 10):
                driver.click(f"#burst button:nth-child({i})")
                title = driver.js("return document.querySelector('#queueDetails').textContent")
                assert title.startswith(f"Client {i} ")
                if trial == "0":
                    assert "no cache hit" in title
                elif ram == "5":
                    assert "tokens reused" in title
                check("burst", i)
        capture("queue-" + ram + "-", "parked")
    logs_clean(driver)
    print(
        f"Checked all client counts, prompt modes, coding sessions and queue timelines at {width}px."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=Path("docs/serving-4090.html"))
    p.add_argument("--screenshots", type=Path, help="Optional output folder for PNG screenshots")
    args = p.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(exist_ok=True, parents=True)
    with browser(args.file.resolve(strict=True).as_uri()) as driver:
        driver.until("document.querySelectorAll('#sizes > button').length===7")
        assert driver.js("return document.querySelectorAll('#single tr').length") == 9
        verify(driver, 1280, 1060, "wide", args.screenshots)
        verify(driver, 375, 812, "narrow", args.screenshots)


if __name__ == "__main__":
    main()
