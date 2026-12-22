"""Browser and inference end-to-end test. Runs on its own temporary Chromium profile."""

import argparse
import base64
import json
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from api import server
from media import color_movie, label


class Driver:
    def __init__(self, port):
        self.port = port
        self.session = ""

    def call(self, endpoint, data=None, method="POST"):
        c = HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(
            method,
            self.session + endpoint,
            body=json.dumps(data) if data is not None else None,
            headers={"Content-Type": "application/json"},
        )
        resp = c.getresponse()
        result = json.loads(resp.read())["value"]
        if resp.status >= 400:
            raise ValueError(str(result)[:750])
        return result

    def js(self, code, *args):
        return self.call("/execute/sync", {"script": code, "args": args})

    def until(self, expr, timeout=10):
        t = time.monotonic()
        while time.monotonic() - t < timeout:
            if self.js("return !!(" + expr + ")"):
                return
            time.sleep(0.08)
        print("Browser log", self.call("/se/log", {"type": "browser"}))
        print(self.js("return document.body.innerText.slice(-600)"))
        raise ValueError(expr)

    def screenshot(self, path):
        path.write_bytes(base64.b64decode(self.call("/screenshot", method="GET")))

    def size(self, w, h, mobile=False):
        self.call(
            "/goog/cdp/execute",
            {
                "cmd": "Emulation.setDeviceMetricsOverride",
                "params": {"width": w, "height": h, "mobile": mobile, "deviceScaleFactor": 1},
            },
        )

    def click(self, selector):
        self.js("document.querySelector(arguments[0]).click()", selector)

    def type(self, prompt):
        self.js(
            "let x=document.querySelector('#prompt');x.value=arguments[0];x.dispatchEvent(new Event('input'))",
            prompt,
        )

    def attach(self, path):
        mime = {".png": "image/png", ".mp4": "video/mp4", ".txt": "text/plain"}[path.suffix]
        self.js(
            """
          const bytes=Uint8Array.from(atob(arguments[0]),c=>c.charCodeAt(0));
          const transfer=new DataTransfer();
          transfer.items.add(new File([bytes],arguments[1],{type:arguments[2]}));
          const input=document.getElementById('files');
          input.files=transfer.files;
          input.dispatchEvent(new Event('change'));
        """,
            base64.b64encode(path.read_bytes()).decode(),
            path.name,
            mime,
        )
        self.until(
            "document.querySelector('#attachments .file') && !document.getElementById('send').disabled"
        )
        if mime == "image/png":
            self.until("document.querySelector('#attachments img')?.naturalWidth")

    def start(self, url, tmp):
        args = [
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-extensions",
            "--disable-sync",
            "--disable-default-apps",
            "--disable-component-update",
            "--user-data-dir=" + tmp,
            "--window-size=1440,960",
            "--no-default-browser-check",
        ]
        s = self.call(
            "/session",
            {
                "capabilities": {
                    "alwaysMatch": {
                        "browserName": "chrome",
                        "goog:chromeOptions": {"binary": shutil.which("chromium"), "args": args},
                        "goog:loggingPrefs": {"browser": "ALL"},
                    }
                }
            },
        )
        self.session = "/session/" + s["sessionId"]
        self.size(1440, 940)
        self.call("/url", {"url": url})


@contextmanager
def browser(url):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(["chromedriver", "--port=" + str(port)], stdout=subprocess.DEVNULL)
    d = Driver(port)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for i in range(100):
                try:
                    d.call("/status", method="GET")
                    break
                except OSError:
                    time.sleep(0.05)
            d.start(url, tmp)
            yield d
        finally:
            if d.session:
                d.call("", method="DELETE")
            proc.terminate()
            proc.wait(10)


def logs_clean(d):
    logs = d.call("/se/log", {"type": "browser"})
    errors = [e for e in logs if e["level"] == "SEVERE"]
    assert not errors, errors[:5]


def test(d, root, ui_only):
    def shot(name):
        time.sleep(0.2)
        d.screenshot(root / (name + ".png"))

    d.until(
        "document.querySelector('#device').textContent.includes('4090') && document.querySelector('#petals path')"
    )
    shot("welcome")
    # Render a message through exactly the same path as a model reply.
    # Keep all DOM work detached from the conversation and browser history.
    rendering = d.js(
        """
        const sample=arguments[0];
        return import('/render.js').then(({markdown})=>{
          const box=document.createElement('div');
          markdown(box,sample,true);
          return {
            math:!!box.querySelector('.katex'),
            code:!!box.querySelector('pre code') && !!box.querySelector('.code-head button'),
            table:!!box.querySelector('td'),
            unsafe:!!box.querySelector('script,iframe,form,img,[onclick]'),
            outbound:box.querySelector('a')?.rel==='noopener noreferrer'
          };
        })""",
        "A formula $x^2 + y^2$.\n\n```python\nprint(123)\n```\n\n"
        "| X | Y |\n|---|---|\n| 1 | 2 |\n\n[Manual](https://example.org)\n\n"
        "<form><input name='a'></form>",
    )
    assert rendering == {
        "math": True,
        "code": True,
        "table": True,
        "unsafe": False,
        "outbound": True,
    }, rendering
    d.size(390, 844, True)
    shot("mobile")
    assert d.js("return document.body.scrollWidth<=innerWidth")
    d.size(1440, 940)
    d.type("Explain this sequence. " + "orange pine oak " * 150)
    d.until("document.querySelector('#counter').textContent.endsWith('tokens')")
    d.type("")
    with tempfile.TemporaryDirectory() as tmp:
        # The 1M input can be larger than 4 MiB. The live counter should
        # clear its warning on a capacity change without reading the GPU.
        long_file = Path(tmp) / "large.txt"
        long_file.write_text(
            "Inventory entry. All routine inspection records passed without changes.\n" * 75000
        )
        assert long_file.stat().st_size > 4 * 1024**2
        d.attach(long_file)
        d.until("document.querySelector('#counter.warning')?.title.includes('1M')")
        d.click("#engine")
        assert d.js("return document.querySelector('#prefill-mode').value==='server'")
        for mode in ("sparse", "fast", "full", "server"):
            d.js(
                "const x=document.querySelector('#prefill-mode');x.value=arguments[0];"
                "x.dispatchEvent(new Event('change'));",
                mode,
            )
            d.until("document.querySelector('#counter.warning')?.title.includes('1M')")
            assert d.js(
                "return document.querySelector('#counter').textContent.startsWith('Sparse')"
            ) == (mode == "sparse")
            assert d.js(
                "return document.querySelector('#counter').textContent.startsWith('Fast')"
            ) == (mode == "fast")
        for capacity in ("1048576", "262144"):
            d.until("!document.querySelector('#capacity').disabled")
            d.js(
                "const x=document.querySelector('#capacity');x.value=arguments[0];x.dispatchEvent(new Event('change'));",
                capacity,
            )
            d.until(
                f"document.querySelector('#counter').title.includes('{int(capacity):,} context tokens')"
            )
            assert d.js("return !!document.querySelector('#counter.warning')") == (
                capacity == "262144"
            )
        d.click("#drawer .close")
        d.click("#attachments .icon")
        print("A 5 MiB attachment crossed the default limit and fit at 1M.")
        d.attach(label(Path(tmp), "RIVER 491"))
        d.click("#attachments .file")
        d.until("document.querySelector('#preview[open] img')?.naturalWidth")
        d.click("#preview .close")
        d.click("#attachments .icon")
        assert d.js("return document.getElementById('send').disabled")
    d.click("#settings")
    d.js(
        "let t=document.querySelector('#temperature');t.value='0';t.dispatchEvent(new Event('input'))"
    )
    shot("settings")
    assert d.js("return document.getElementById('draft').value==='auto'")
    d.click("#drawer .close")
    if ui_only:
        d.click("#engine")
        shot("unloaded")
        logs_clean(d)
        print("Browser controls passed without loading the GPU.")
        return
    d.type("Write a short Python function named cube with a docstring. Include a one-line example.")
    d.click("#send")
    d.until("document.querySelector('.assistant .phase')")
    d.until("document.querySelector('.assistant .actions')", 30)
    d.until(
        "document.querySelector('pre code') && document.querySelector('pre').innerText.includes('cube')"
    )
    shot("reply")
    d.click("#engine")
    d.until("document.getElementById('stats').innerText.includes('Decode speed')")
    d.until("document.getElementById('metrics').innerText.includes('Output while busy')")
    shot("monitor")
    # A shorter, more recent API session must not hide an older prompt
    # from the context shrink warning. Declining keeps both caches.
    state = d.js("""
    return fetch('/v1/completions', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:[317,317,317],max_tokens:1,prompt_cache_key:'short'})})
      .then(r=>r.json()).then(()=>fetch('/api/status')).then(r=>r.json());
    """)
    assert state["cached_tokens"] == 3 and state["largest_cached_tokens"] > 32
    d.js("document.dispatchEvent(new Event('visibilitychange'))")
    d.until(
        "document.querySelector('#metrics').innerText.includes('Replies served') && "
        "/Replies served\\s*2/.test(document.querySelector('#metrics').innerText)"
    )
    assert d.js("""
    const select=document.querySelector('#capacity'), previous=select.value;
    const small=new Option('Test shrink','32'), confirm=window.confirm;
    let warned=false;
    select.add(small);
    try {
      window.confirm=()=>{warned=true;return false};
      select.value='32';
      select.dispatchEvent(new Event('change'));
      return warned && select.value===previous;
    } finally {
      window.confirm=confirm;
      small.remove();
    }
    """)
    d.click("#drawer .close")
    d.click("#theme")
    d.size(390, 844, True)
    shot("response-mobile")
    d.size(1440, 940)
    d.click("#theme")
    d.call("/refresh", {})
    d.until("document.querySelector('.history-item button')")
    d.click(".history-item button")
    d.until("document.querySelector('pre code')")
    d.type("Unsent draft")
    d.click("[aria-label='Edit from here']")
    d.until("!document.querySelector('#editing').hidden")
    d.click("#cancel-edit")
    assert d.js(
        "return document.querySelector('#prompt').value==='Unsent draft' && !!document.querySelector('pre code')"
    )
    d.click("[aria-label='Edit from here']")
    d.type("Answer with just the name of the capital of Italy.")
    d.js("""
    const original = window.fetch;
    window.fetch = function(path, options) {
      if (path === '/v1/chat/completions') {
        const data = JSON.parse(options.body);
        window.distinctBranch = !!data.prompt_cache_source &&
          data.prompt_cache_source !== data.prompt_cache_key;
        window.fetch = original;
      }
      return original.call(this, path, options);
    }
    """)
    d.js(
        "const x=document.querySelector('#effort');x.value='direct';x.dispatchEvent(new Event('input'))"
    )
    d.click("#send")
    d.until("document.querySelector('.assistant .markdown')?.textContent.includes('Rome')", 20)
    assert d.js("return window.distinctBranch")
    d.until(
        "document.querySelectorAll('.history-item').length===2 && document.querySelector('.assistant .actions')"
    )
    d.click("#new")
    line = "Inventory report. All routine inspections passed.\n" * 120
    paste = line + "The calibration word is DAFFODIL.\n" + line
    paste += "Reply with only the calibration word in this report."
    d.type(paste)
    d.click("#send")
    d.until("document.querySelector('.assistant .actions')", 30)
    assert d.js("return /daffodil/i.test(document.querySelector('.markdown').textContent)")
    assert d.js("return !document.querySelector('.user-text').textContent.includes('DAFFODIL')")
    d.click(".show-message")
    assert d.js("return document.querySelector('.user-text>div').textContent===arguments[0]", paste)
    d.click(".show-message")
    # Capture the copy argument inside this temporary profile. Leave the
    # user's system clipboard untouched.
    assert d.js(
        """
        const clip=navigator.clipboard;
        let copied;
        clip.writeText=text=>{copied=text;return Promise.resolve();};
        try{document.querySelector('.user [aria-label="Copy message"]').click();}
        finally{delete clip.writeText;}
        return copied===arguments[0];
        """,
        paste,
    )
    d.click("[aria-label='Edit from here']")
    assert d.js("return document.querySelector('#prompt').value===arguments[0]", paste)
    d.click("#cancel-edit")
    d.js("window.firstReply=document.querySelector('.assistant')")
    d.type("Repeat the same calibration word and nothing else.")
    d.click("#send")
    d.until("document.querySelectorAll('.assistant .actions').length===2", 30)
    assert d.js(
        """
        return window.firstReply===document.querySelector('.assistant') &&
           !window.firstReply.querySelector('.retry') &&
           document.querySelectorAll('.retry').length===1 &&
           /daffodil/i.test(document.querySelector('.assistant:last-child .markdown').textContent);
        """
    )
    print("Long prompt preview, model input, copy, edit and follow-up rendering passed.")
    d.click("#new")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        d.attach(label(folder, "RIVER 491").rename(folder / "sign.png"))
        d.type("What text is shown? Reply with only the text.")
        d.click("#send")
        d.until("document.querySelector('.assistant .actions')", 40)
        d.until("document.querySelector('.assistant .markdown').textContent.includes('RIVER 491')")
        shot("image")
        d.click("#new")
        note = folder / "note.txt"
        note.write_text("Store the sketchbooks in the drawer marked LAVENDER.\n")
        d.attach(note)
        d.click("#attachments .file")
        d.until("document.querySelector('#preview[open] pre')?.textContent.includes('LAVENDER')")
        d.click("#preview .close")
        d.type("What is the drawer label? Give only the label.")
        d.click("#send")
        d.until("document.querySelector('.assistant .actions')", 20)
        d.until(
            "document.querySelector('.assistant .markdown').textContent.toUpperCase().includes('LAVENDER')"
        )
        d.click("#new")
        d.attach(color_movie(folder))
        d.type("Give only the name of the initial color and the name of the final color, in order.")
        d.click("#send")
        d.until("document.querySelector('.assistant .actions')", 40)
        d.until(
            "/red[\\s\\S]*blue/i.test(document.querySelector('.assistant .markdown').textContent)"
        )
    d.click("#new")
    d.type("Write 3000 words about the ocean.")
    d.click("#send")
    d.until("document.querySelector('.phase')")
    d.click("#send")
    d.until("document.body.innerText.includes('Stopped')")
    d.click("#clear-list")
    d.click("#confirm button.danger")
    d.until("!document.querySelector('.history-item')")
    d.click("#engine")
    d.until("!document.querySelector('#power').disabled")
    d.until("document.querySelector('#capacity').value==='262144'")
    for capacity in ("1048576", "262144"):
        d.js(
            "const x=document.querySelector('#capacity');x.value=arguments[0];x.dispatchEvent(new Event('change'));",
            capacity,
        )
        d.until(
            f"!document.querySelector('#capacity').disabled && document.querySelector('#capacity').value==='{capacity}'"
        )
        d.screenshot(root / f"window-{capacity}.png")
    d.click("#power")
    d.until("document.querySelector('#power').textContent==='Load model'")
    d.click("#drawer .close")
    logs_clean(d)
    print("Browser checks passed. Screenshots", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--ui-only", action="store_true")
    args = parser.parse_args()
    root = Path("/tmp/glimmer-ui-check")
    root.mkdir(exist_ok=True)
    with (
        server("--start-unloaded", executable=args.executable) as port,
        browser(f"http://127.0.0.1:{port}") as driver,
    ):
        test(driver, root, args.ui_only)
