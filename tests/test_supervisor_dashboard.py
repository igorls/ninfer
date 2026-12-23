"""Parse the JavaScript shipped in the Supervisor's executable HTML resource, check the capacity
arithmetic the Settings page shows against a plan the engine reported, and check the chat's
Markdown, code and math rendering and the document its page preview runs."""

import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.scripts = []
        self.current = None
        self.module = False
        self.name = ""

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            attrs = dict(attrs)
            self.current = [] if attrs.get("type", "") not in ("application/json", "importmap") else None
            self.module = attrs.get("type", "") == "module"
            self.name = attrs.get("id") or ""

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.current is not None:
            self.scripts.append(("".join(self.current), self.module, self.name))
            self.current = None


GIB = 1 << 30

# A served 27B at fp8 KV with DFlash2, 8 lanes, a 20 GiB pool and a 6 GiB reserve, as /admin/vram
# and the request log's server_start reported it. The engine logged a token estimate of 607950.
STATE = {
    "engine": {"state": "Running"},
    "health": {"status": 200},
    "device_memory": {"ok": True, "total_bytes": 102641958912, "used_bytes": 85738913792},
    "admin_vram": {
        "device": {"total_bytes": 102641958912, "free_bytes": 18774290432, "used_bytes": 83867668480},
        "plan": {
            "runtime_reservation_bytes": 22855900416,
            "minimum_context_capacity_bytes": 10774353920,
            "context_capacity_bytes": 21474836480,
            "context_capacity_automatic": False,
            "headroom_bytes": GIB,
            "available_after_weights_bytes": 37069344768,
            "cuda_graph_rebuild_estimate_bytes": 0,
            "effective_concurrency": 8,
        },
        "resources": {"allocations": {"device_bytes": 46111074560, "device_weights_bytes": 23255174144}},
        "context": {"capacities": [
            {"domain": "device", "capacity_bytes": 21474836480, "block_bytes": 195897344},
            {"domain": "host", "capacity_bytes": 10157113344, "block_bytes": 195897344},
        ]},
        "desktop_reserve": {"configured_bytes": 6 * GIB},
    },
    "engine_start": {
        "token_estimate": 607950, "device_capacity_bytes": 21474836480, "block_bytes": 195897344,
        "max_context": 262144, "max_concurrency": 8, "prefill_chunk": 2048, "kv_cache": "fp8",
        "speculative_backend": "dflash2", "draft_tokens": 7, "prefix_reuse": True, "vision": True,
    },
}

CHECKS = r"""
const assert = require('assert');
const C = window.NInferCapacity, GiB = 1073741824;
const state = JSON.parse(process.env.STATE);
const draft = extra => Object.assign({auto: false, capacity: 20 * GiB, reserve: 6 * GiB, maxContext: 262144,
  concurrency: 8, prefillChunk: 2048, draftTokens: 7, prefixReuse: true, changed: [], formatChanged: false}, extra);

assert.strictEqual(C.bytesOf('20GiB'), 20 * GiB);
assert.strictEqual(C.bytesOf('21474836480'), 20 * GiB, 'a bare integer is bytes, as the engine reads it');
assert.strictEqual(C.bytesOf('0B'), null);
assert.strictEqual(C.bytesOf('20.1GiB'), null, 'a fraction must land on a whole byte');
assert.strictEqual(C.normalize('20'), '20GiB', 'a bare number typed in the GiB field is GiB');
assert.strictEqual(C.normalize('20.5 gib'), '20.5GiB');
assert.strictEqual(C.normalize('20.1GiB'), '20582MiB');
assert.strictEqual(C.normalize('lots'), null);

const base = C.baseline(state);
assert.ok(base && base.shape, 'a ready engine with a matching start record gives a plan and its token shape');
assert.strictEqual(C.baseline({...state, health: {status: 503}}), null, 'no plan without a ready engine');
const stale = C.baseline({...state, engine_start: {...state.engine_start, device_capacity_bytes: 1}});
assert.ok(stale && !stale.shape, 'a start record for another pool gives no token figures');

const p = C.project(base, draft());
assert.strictEqual(p.tokens, 607950, 'the running pool reproduces the engine estimate');
assert.strictEqual(p.fullLength, 2);
assert.ok(p.perRequest > 67000 && p.perRequest < 68500, 'eight lanes share what their state leaves: ' + p.perRequest);
assert.strictEqual(p.minimum, 10774353920, 'unchanged shape reports the engine minimum');
assert.ok(p.minimumExact && p.fits && p.enough);
assert.strictEqual(p.reserveMaxGiB, 12, 'the reserve limit matches /api/desktop-reserve');
assert.strictEqual(p.left, 16903045120, 'what stays free is the live reading with the same pool');

const modelled = C.project(base, draft({changed: ['test']}));
assert.strictEqual(modelled.minimum, 10774353920, 'the working-set model reproduces the engine minimum');
assert.ok(!modelled.minimumExact);
const shorter = C.project(base, draft({maxContext: 65536, changed: ['max context']}));
assert.strictEqual(shorter.minimum, 22 * 195897344, 'at 64K the checkpoint handover set (8 + 2 states, 12 KV blocks) sets the minimum');
assert.strictEqual(shorter.fullLength, 7, 'and 109 blocks hold seven 64K requests');

const auto = C.project(base, draft({auto: true, capacity: null}));
assert.strictEqual(auto.pool, 157 * 195897344, 'auto takes whole blocks of what the reserve leaves');
assert.ok(auto.fits && auto.room - auto.pool < 195897344);
assert.strictEqual(C.project(base, draft({capacity: 40 * GiB})).fits, false, 'a pool beyond free memory does not fit');
assert.strictEqual(C.project(base, draft({capacity: 8 * GiB})).enough, false, 'a pool below the working sets is refused');
const bigger = C.project(base, draft({capacity: 12 * GiB, reserve: 16 * GiB}));
assert.ok(bigger.fits && bigger.reserveMaxGiB >= 16, 'a smaller pool makes room for a larger reserve');
const other = C.project(base, draft({formatChanged: true, changed: ['KV cache format']}));
assert.strictEqual(other.tokens, null, 'token figures wait for a restart when the KV format changes');

// Non-CUDA Intel Arc Pro B70 state: Level Zero device_memory and generic graph_rebuild_estimate_bytes.
const intelState = {
  engine: {state: 'Running'},
  health: {status: 200},
  dxgi: {ok: true, vendor_id: 0x8086, device_id: 0xE223, adapter_name: 'Intel(R) Arc(TM) Pro B70 Graphics', dedicated_video_memory_bytes: 32558 * 1048576},
  device_memory: {ok: true, source: 'level_zero', name: 'Intel(R) Arc(TM) Pro B70 Graphics', total_bytes: 32558 * 1048576, used_bytes: 20 * GiB},
  admin_vram: {
    device: {total_bytes: 32558 * 1048576, free_bytes: 11 * GiB, used_bytes: 20 * GiB},
    plan: {
      runtime_reservation_bytes: 6 * GiB,
      minimum_context_capacity_bytes: 2 * GiB,
      context_capacity_bytes: 4 * GiB,
      context_capacity_automatic: false,
      headroom_bytes: GiB,
      available_after_weights_bytes: 14 * GiB,
      graph_rebuild_estimate_bytes: GiB,
      effective_concurrency: 4,
    },
    resources: {allocations: {device_bytes: 22 * GiB, device_weights_bytes: 16 * GiB}},
    context: {capacities: [{domain: 'device', capacity_bytes: 4 * GiB, block_bytes: 64 * 1048576}]},
    desktop_reserve: {configured_bytes: 4 * GiB},
  },
  engine_start: null,
};
const intelBase = C.baseline(intelState);
assert.ok(intelBase && intelBase.graphs === GiB, 'Intel SYCL plan reads generic graph_rebuild_estimate_bytes');
const intelProj = C.project(intelBase, {auto: false, capacity: 4 * GiB, reserve: 4 * GiB, maxContext: 32768,
  concurrency: 4, prefillChunk: 2048, draftTokens: 0, prefixReuse: true, changed: [], formatChanged: false});
assert.strictEqual(intelProj.reserveMaxGiB, 6, 'Intel Arc B70 reserve limit matches reserve_budget.hpp');
console.log('capacity arithmetic ok');
"""

# The chat's Markdown renderer: model text never becomes markup, code keeps its exact text (what
# Copy takes), TeX becomes MathML, and hostile input stays bounded.
MARKDOWN_CHECKS = r"""
const assert = require('assert');
const MD = window.NInferMarkdown;
const html = s => MD.render(s);
const decode = s => s.replace(/<[^>]*>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
const codeOf = s => { const m = /<code>([\s\S]*)<\/code><\/pre>/.exec(html(s)); return m && decode(m[1]); };

// Model text is shown, never run or fetched.
const hostile = html('<script>x()</script> <img src=x onerror="y()"> [a](javascript:z()) [b](data:text/html,x) ![c](https://example.com/t.png) <a href="javascript:w()">d</a>');
assert.ok(!/<script|<img|<a href="(?:javascript|data):|<[^>]+\son\w+=/i.test(hostile), 'no live markup from model text: ' + hostile);
assert.ok(/<a href="https:\/\/example\.com\/t\.png"/.test(hostile), 'an image becomes a link to its address');
assert.ok(html('<mailto:a@example.com>').includes('>a@example.com</a>'), 'a mail link shows the address');

// Code keeps its exact source text in every highlighted language, including unclosed strings.
const sources = {
  python: 'def f(x):  # c\n    return f"hi {x}" + 0x1F\n\'\'\'doc',
  rust: "fn main<'a>(s: &'a str) -> char { let x = '\\n'; 'c' }",
  js: 'const a = `t ${b}`; // c\nlet s = "unterminated',
  sql: "SELECT a FROM t WHERE b = 'it''s' -- c",
  bash: 'echo "$HOME" # c\nls -la',
  json: '{"a": [1, true, null], "b": "<x>"}',
  html: '<a href="x">&amp;</a><!-- c -->',
  cpp: '#include <x>\nint main() { return 0; } /* open',
  text: 'plain <b>&</b>',
};
for (const [lang, src] of Object.entries(sources)) {
  assert.strictEqual(codeOf('```' + lang + '\n' + src + '\n```'), src, lang + ' code text is the source');
}
assert.ok(/<span class="tk-k">def<\/span>/.test(html('```python\ndef f(): pass\n```')), 'keywords are marked');

// Math: TeX becomes MathML; prices, escaped dollars and unreadable formulas stay text.
const inline = html('Rate \\(\\sum_{k=1}^{m}\\alpha^k\\) and $\\frac{a}{b} \\le \\sqrt{x}$.');
assert.ok(/<math>[\s\S]*<msubsup><mo[^>]*>∑<\/mo>/.test(inline), 'an inline sum takes its limits as scripts: ' + inline);
assert.ok(/<mfrac>[\s\S]*<mo>≤<\/mo><msqrt>/.test(inline), 'fractions, relations and roots');
const display = html('$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$');
assert.ok(/^<div class="md-math md-math-block"[^>]*><math display="block">[\s\S]*<munderover>/.test(display), 'display sums take limits above and below');
assert.ok(/<mo form="prefix" stretchy="false">\(<\/mo>/.test(display), 'a plain bracket is an unstretched opening fence');
assert.ok(/<mtable>[\s\S]*class="md-al-r"[\s\S]*class="md-al-l"/.test(html('\\begin{align}\nf(x) &= x^2 \\\\\n&= x x\n\\end{align}')), 'align rows alternate right and left columns');
assert.ok(/<mo stretchy="true" fence="true">\(<\/mo><mtable>/.test(html('$\\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}$')), 'a pmatrix is a table in stretched parentheses');
assert.ok(html('$\\mathbb{R}^n$').includes('ℝ'), 'math alphabets use their Unicode letters');
assert.strictEqual(html('Prices $5 and $10, and \\$20.'), '<p>Prices $5 and $10, and $20.</p>');
assert.ok(html('$\\frac{a}{$').includes('<code class="md-math-raw">'), 'a formula the converter cannot read is shown as its source');
const proto = html('$\\constructor \\toString \\left\\valueOf x\\right)$');
assert.ok(!/function|native code/.test(proto), 'command names never resolve through Object.prototype: ' + proto);
assert.ok(MD.math('\\alpha', false) && MD.math('\\begin{nosuchenv}x\\end{nosuchenv}', true) === null);

// A page preview: a Preview key on page blocks only; the policy comes first and allows no
// network source; linked files come from the reply's other blocks without closing their elements.
const previewKey = s => /class="md-preview"/.test(html(s));
assert.ok(previewKey('```html\n<p>x</p>\n```') && previewKey('```svg\n<svg></svg>\n```'), 'html and svg blocks have a Preview key');
assert.ok(previewKey('```\n<!DOCTYPE html><p>x</p>\n```'), 'so does an unlabelled page');
assert.ok(!previewKey('```js\nlet a = 1;\n```') && !previewKey('```\nplain\n```'), 'other blocks have none');
const page = MD.preview({lang: 'html', text: '<!DOCTYPE html>\n<html><head><link rel="stylesheet" href="./style.css">' +
    '<script src="https://cdn.example/lib.js"></script><script src="game.js" defer></script></head><body><p>x</p></body></html>'},
  [{lang: 'css', name: 'style.css', text: 'p{color:red}</style><b>'}, {lang: 'javascript', name: '', text: 'let s = "</script><!--";'}]);
assert.ok(page.html.startsWith('<!DOCTYPE html><meta http-equiv="Content-Security-Policy" content="'), 'the policy follows the doctype: ' + page.html.slice(0, 90));
const csp = /content="([^"]*)"/.exec(page.html)[1];
assert.ok(/default-src 'none'/.test(csp) && /connect-src 'none'/.test(csp) && /form-action 'none'/.test(csp), 'the policy denies by default: ' + csp);
assert.ok(!/https?:|\*|'self'|\/\//.test(csp), 'the policy names no network source: ' + csp);
assert.ok(page.html.includes('<style>p{color:red}<\\/style><b></style>'), 'a linked style sheet is inlined without closing its element early');
assert.ok(page.html.includes('<p>x</p><script>let s = "<\\/script><\\!--";</script></body>'), 'a deferred script is inlined, escaped, at the end of the body: ' + page.html);
assert.ok(!page.html.includes('src="game.js"') && page.html.includes('<script src="https://cdn.example/lib.js"></script>'), 'a remote script stays as written, for the policy to block');
assert.deepStrictEqual(page.inlined, ['style.css', 'game.js']);
assert.deepStrictEqual(page.missing, []);
assert.deepStrictEqual(page.blocked, ['https://cdn.example/lib.js']);
// A page that takes a library through an import map or a module import names its addresses in
// script text, not in a tag attribute.
const mods = MD.preview({lang: 'html', text: '<script type="importmap">{"imports": {"lib": "https://unpkg.example/lib.module.js", "lib/addons/": "https://unpkg.example/jsm/", "local": "./x.js"}}</script>' +
    '<script type="module">import * as LIB from "lib";\nimport {a} from \'https://esm.example/a.js\';\nimport "//side.example/b.js";\n' +
    'const c = await import("https://dyn.example/c.js");\nconst note = "see https://docs.example/ and <img src=\\"https://img.example/i.png\\">";</script>'}, []);
assert.deepStrictEqual(mods.blocked, ['https://unpkg.example/lib.module.js', 'https://unpkg.example/jsm/', 'https://esm.example/a.js', '//side.example/b.js', 'https://dyn.example/c.js'],
  'import map addresses and module imports are listed; other strings in a script are not');
assert.deepStrictEqual(MD.preview({lang: 'html', text: '<script>let u = "https://a.example/x";</script><img src="https://after.example/i.png">'}, []).blocked, ['https://after.example/i.png'],
  'tags after a script are still read');
const byName = MD.preview({lang: 'html', text: '<script src="a.js"></script><script src="b.js"></script>'}, [{lang: 'js', name: 'b.js', text: 'B'}, {lang: 'js', name: 'a.js', text: 'A'}]);
assert.ok(byName.html.endsWith('<script>A</script><script>B</script>'), 'scripts are matched by file name before order: ' + byName.html);
const short = MD.preview({lang: 'html', text: '<script src="a.js"></script><script src="b.js"></script>'}, [{lang: 'js', name: '', text: 'X'}]);
assert.deepStrictEqual(short.missing, ['a.js', 'b.js'], 'with fewer blocks than links nothing is guessed');
const mod = MD.preview({lang: 'html', text: '<script type="module" src="m.js"></script><p>after</p>'}, [{lang: 'js', name: 'm.js', text: 'M'}]);
assert.ok(mod.html.endsWith('<script type="module">M</script><p>after</p>'), 'a module script stays where it was linked: ' + mod.html);
assert.ok(MD.preview({lang: 'html', text: '<p>hi</p>'}, []).html.startsWith('<meta http-equiv="Content-Security-Policy"'), 'without a doctype the policy leads');
const svg = MD.preview({lang: 'svg', text: '<svg><circle r="4"/></svg>'}, []).html;
assert.ok(svg.startsWith('<!DOCTYPE html><html><head><meta http-equiv="Content-Security-Policy"') && svg.includes('<body><svg><circle r="4"/></svg></body>'), 'an svg is shown inside a page with the policy');
// The page's first script: storage that an opaque origin lacks, and what it tells the dashboard.
const runtime = /<script>([\s\S]*?)<\/script>/.exec(MD.preview({lang: 'html', text: '<p>x</p>'}, []).html)[1];
assert.ok(!/<\/script|<!--/i.test(runtime), 'the runtime cannot end its own script element');
assert.ok(page.html.indexOf(runtime) < page.html.indexOf('<html>'), 'the runtime runs before anything of the page');
{
  const sent = [], on = {};
  const win = {addEventListener: (t, f) => { on[t] = f; }, parent: {postMessage: (d, to) => sent.push([d.type, d.text, d.ninferPreview, to])}, document: {}};
  for (const n of ['localStorage', 'sessionStorage']) Object.defineProperty(win, n, {get() { throw new Error('SecurityError'); }, configurable: true});
  Object.defineProperty(win.document, 'cookie', {get() { throw new Error('SecurityError'); }, configurable: true});
  win.window = win;
  require('vm').runInNewContext(runtime, win);
  win.localStorage.setItem('best', 7);
  assert.strictEqual(win.localStorage.getItem('best'), '7', 'a page can keep a value in localStorage');
  assert.strictEqual(win.localStorage.getItem('none'), null);
  assert.strictEqual(win.localStorage.length, 1);
  win.localStorage.removeItem('best');
  assert.strictEqual(win.localStorage.length, 0);
  assert.strictEqual(win.sessionStorage.getItem('x'), null, 'sessionStorage is separate and empty');
  assert.strictEqual(win.document.cookie, '', 'reading cookies does not throw');
  on.error({message: 'boom'});
  on.unhandledrejection({reason: new Error('late')});
  win.alert('Game over');
  on.keydown({key: 'Escape', defaultPrevented: false});
  on.keydown({key: 'Escape', defaultPrevented: true});
  on.keydown({key: 'a', defaultPrevented: false});
  on.error({message: 'x'.repeat(5000)});
  assert.deepStrictEqual(sent.slice(0, 4), [['error', 'boom', 1, '*'], ['error', 'late', 1, '*'], ['alert', 'Game over', 1, '*'], ['escape', '', 1, '*']],
    'errors, alert text and an unused Escape reach the dashboard');
  assert.strictEqual(sent.length, 5, 'an Escape the page used and other keys are not reported');
  assert.strictEqual(sent[4][1].length, 300, 'a message is cut to 300 characters');
  on.securitypolicyviolation({blockedURI: 'https://cdn.example/lib.js'});
  on.securitypolicyviolation({blockedURI: 'inline'});
  on.securitypolicyviolation({blockedURI: 'data'});
  on.securitypolicyviolation({});
  assert.deepStrictEqual(sent.slice(5), [['blocked', 'https://cdn.example/lib.js', 1, '*']], 'a network address the policy refused is reported; other violations are not');
  for (let i = 0; i < 40; i++) on.securitypolicyviolation({blockedURI: 'wss://h' + i + '.example/'});
  assert.strictEqual(sent.length, 21, 'at most 16 refused addresses are reported');
}
assert.strictEqual(MD.fileName('css', '', 'body{}', 'Create index.html, style.css and script.js.'), 'style.css', 'the name of the block\'s own kind is taken from the text before it');
assert.strictEqual(MD.fileName('javascript', '', '// game.js\nlet a', ''), 'game.js', 'a first-line comment names its block');
assert.strictEqual(MD.fileName('html', 'html index.html', '', ''), 'index.html', 'the info string names its block');
assert.strictEqual(MD.fileName('', '', 'x', 'Save it as snake.html.'), 'snake.html', 'a full stop is not part of a name');
assert.strictEqual(MD.fileName('css', '', '#game { color: red }', ''), '', 'a CSS id selector is not a comment');

// Hostile input stays bounded: no stack overflow, and roughly linear time.
const t0 = Date.now();
MD.preview({lang: 'html', text: '<script src=a.js>'.repeat(20000)}, []);
MD.preview({lang: 'html', text: '<link href=x.css '.repeat(20000)}, []);
MD.preview({lang: 'html', text: '@import "'.repeat(20000) + 'url('.repeat(20000)}, []);
MD.preview({lang: 'html', text: '<script>'.repeat(20000)}, []);
MD.preview({lang: 'html', text: '<script type=module>' + 'import "//'.repeat(20000) + 'from' + ' '.repeat(20000) + 'import('.repeat(20000)}, []);
MD.preview({lang: 'html', text: '<script type=importmap>' + '"//'.repeat(20000) + '"https://' + 'a'.repeat(100000)}, []);
MD.fileName('js', 'js ' + 'a.'.repeat(20000), '// ' + 'a/'.repeat(20000), 'b-'.repeat(20000));
html('$' + '{'.repeat(20000) + 'x' + '}'.repeat(20000) + '$');
html('$5 '.repeat(20000));
html('\\('.repeat(20000));
html('```js\n' + '"a'.repeat(50000) + '\n```');
html('*a _b '.repeat(20000));
const spent = Date.now() - t0;
assert.ok(spent < 4000, 'pathological inputs took ' + spent + ' ms');
console.log('chat markdown ok');
"""

SPEED_CHART_CHECKS = r"""
const assert = require('assert');
const S = window.NInferSpeedChart;

// 1. Exact engine timings sampler: 4,436 tokens over ~8s with a bursty middle peak.
{
  const rec = S.createRecorder({windowMs: 300, sampleMs: 120});
  let tok = 0;
  for (let ms = 0; ms <= 8000; ms += 40) {
    const rateNow = ms < 2000 ? 450 : ms < 4500 ? 700 : 500;
    tok += Math.max(1, Math.round(rateNow * 0.04));
    rec.record({wallMs: 1000 + ms, engineMs: ms, exactTokens: tok});
  }
  const live = rec.livePoints();
  assert.ok(live.length >= 10 && live.length <= S.MAX_POINTS, 'live series stays bounded: ' + live.length);
  const done = rec.finalize({totalTokens: tok, durationMs: 8000, avgTps: tok / 8});
  assert.ok(done.length >= 10 && done.length <= S.MAX_POINTS, 'final series <= 80 points: ' + done.length);
  assert.strictEqual(done[done.length - 1].tok, tok, 'final point carries exact completion_tokens');
  const peak = Math.max(...done.map(p => p.tps));
  assert.ok(peak > 620 && peak < 780, 'rolling window tracks peak burst speed accurately: ' + peak);
}

// 2. Fallback chunk counter rescales cleanly to exact usage.completion_tokens on finish.
{
  const rec = S.createRecorder({windowMs: 300, sampleMs: 100});
  for (let i = 1; i <= 25; i++) {
    rec.record({wallMs: 5000 + i * 50, deltaTokens: 1});
  }
  const rescaled = rec.finalize({totalTokens: 500, durationMs: 1250, avgTps: 400});
  assert.ok(rescaled.length >= 3, 'rescaled fallback produces a multi-point series');
  assert.strictEqual(rescaled[rescaled.length - 1].tok, 500, 'fallback rescales cumulative tokens to usage');
  const mid = rescaled[Math.floor(rescaled.length / 2)];
  assert.ok(mid.tps > 300 && mid.tps < 500, 'fallback rescales tok/s proportionally: ' + mid.tps);
}

// 3. Downsampler preserves first, last, and peak points while capping at <= 80 points.
{
  const dense = [];
  for (let i = 0; i < 300; i++) {
    const tps = i === 137 ? 912.4 : 420 + (i % 17) * 5;
    dense.push({t: Math.round(i * 100) / 1000, tps, tok: (i + 1) * 40});
  }
  const slim = S.downsample(dense, 80);
  assert.strictEqual(slim.length, 80, 'downsampler hits exact budget');
  assert.strictEqual(slim[0].t, dense[0].t, 'preserves start point');
  assert.strictEqual(slim[slim.length - 1].t, dense[dense.length - 1].t, 'preserves end point');
  assert.ok(slim.some(p => p.tps === 912.4), 'preserves global peak point');
  for (let i = 1; i < slim.length; i++) {
    assert.ok(slim[i].t >= slim[i - 1].t, 'timestamps remain monotonic');
  }
}

// 4. Inline SVG chart rendering, hover lookup, and JSON persistence round-trip.
{
  const series = [{t: 0.2, tps: 480.5, tok: 120}, {t: 1.4, tps: 642.0, tok: 900}, {t: 3.0, tps: 520.2, tok: 1750}];
  const roundTripped = S.normalizeSeries(JSON.parse(JSON.stringify(series)));
  assert.deepStrictEqual(roundTripped, series, 'series persists losslessly through sessionStorage JSON');
  const html = S.renderHtml(roundTripped, {avgTps: 557.0});
  assert.ok(html.includes('<svg class="chat-speed-svg"') && html.includes('Speed over response'), 'renders inline SVG chart');
  assert.ok(html.includes('chat-speed-avg') && html.includes('avg 557'), 'renders dashed average speed reference line');
  assert.ok(html.includes('Peak <b>642</b> tok/s'), 'renders peak speed in header');
  assert.ok(html.includes('3.0s') && html.includes('0s'), 'renders X-axis duration labels');
  assert.ok(html.includes('data-speed-guide') && html.includes('data-speed-dot'), 'renders hover crosshair primitives');
  const hit = S.nearestPoint(roundTripped, 557.0, S.PAD_L + (S.VB_W - S.PAD_L - S.PAD_R) * 0.45);
  assert.strictEqual(hit.point.tps, 642.0, 'nearestPoint resolves hovered middle peak');
  const hoverText = S.hoverSummaryHtml(hit.point);
  assert.ok(hoverText.includes('1.4s') && hoverText.includes('642') && hoverText.includes('900'), 'hover readout formats t, tok/s, and tok: ' + hoverText);
}

// 5. Ultra-short reply (< 2 points) edge case: omits by default, renders compact note when requested.
{
  const one = [{t: 0.05, tps: 200, tok: 1}];
  assert.strictEqual(S.renderHtml([], {}), '', 'empty series omitted cleanly');
  assert.strictEqual(S.renderHtml(one, {}), '', 'single-point series omitted while streaming');
  const note = S.renderHtml(one, {showShortNote: true});
  assert.ok(note.includes('reply too short for a timeline') && !note.includes('<svg'), 'completed short reply shows compact note without broken SVG');
  assert.strictEqual(S.nearestPoint(one, 200, 100), null, 'hover returns null on < 2 points');
}

console.log('chat speed chart ok');
"""

RATE_CHART_CHECKS = r"""
const assert = require('assert');
const R = window.NInferRateChart;

// 1. Compact tick formatting keeps 66px left tape legible up to tens of thousands tok/s.
assert.strictEqual(R.compactTick(0), '0');
assert.strictEqual(R.compactTick(400), '400');
assert.strictEqual(R.compactTick(2000), '2k');
assert.strictEqual(R.compactTick(2500), '2.5k');
assert.strictEqual(R.compactTick(24000), '24k');

// 2. Cadence inference + gap-aware burst splitting mirrors real 5s reporting with idle gaps.
{
  const t = [0, 5000, 10000, 15000, 20000, 40000, 45000, 390000];
  const dec = [374.5, 386.0, 381.7, 380.3, 202.3, 223.3, 52.0, 20.4];
  const {cadenceMs, gapMs} = R.inferCadence(t, 5);
  assert.strictEqual(cadenceMs, 5000, 'median active interval is 5s: ' + cadenceMs);
  assert.strictEqual(gapMs, 12000, 'idle gap threshold is 2.4x cadence: ' + gapMs);
  const runs = R.splitBursts(t, dec, gapMs, cadenceMs);
  assert.strictEqual(runs.length, 3, '20s and 345s idle gaps split into 3 distinct bursts');
  assert.deepStrictEqual(runs.map(r => r.length), [5, 2, 1], 'burst lengths preserved exactly');
  assert.strictEqual(runs[0][0].tStart, -5000, 'leading burst starts one cadence before first sample');
  assert.strictEqual(runs[2][0].t, 390000, 'isolated sample stays its own 1-point burst');

  // Zero-rate entries also break runs cleanly instead of drawing ramps to zero.
  const zRuns = R.splitBursts([0, 5000, 10000, 15000], [300, 0, 0, 250], gapMs, cadenceMs);
  assert.strictEqual(zRuns.length, 2, 'zero samples separate runs cleanly');

  // Hovering in a 345s idle gap returns -1 (Idle) instead of snapping minutes away.
  assert.strictEqual(R.cursorSample(t, 200000, gapMs, 600000), -1, 'idle gap hover reports idle');
  assert.strictEqual(R.cursorSample(t, 10200, gapMs, 600000), 2, 'hover near sample snaps to exact index');
}

// 3. Twin-track lane geometry stays disjoint and bounded across desktop and compact heights.
for (const H of [320, 220, 140, 96]) {
  const L = R.laneGeometry(H, 8, 18);
  assert.ok(L.genBot < L.readTop, 'top and bottom lanes have a clean separating gap at H=' + H);
  assert.strictEqual(L.readBot, H - 18, 'bottom lane sits flush on the time axis at H=' + H);
  assert.ok(L.genH >= L.readH, 'generating lane gets primary vertical share at H=' + H);
}

// 4. Prefill burst bar binning handles both sparse (non-overlapping) and dense (peak-preserving) series.
{
  const win = {t0: 0, t1: 600000};
  const xOf = tt => 1 + 598 * ((tt - win.t0) / (win.t1 - win.t0));
  const sparse = R.binBars([60000, 65000, 400000], [1200, 2400, 0], xOf, 5000, 600, win);
  assert.strictEqual(sparse.length, 2, 'zero prefill samples produce no bar');
  assert.ok(sparse[1].x0 >= sparse[0].x1, 'adjacent sparse bars never overlap');

  const dt = [], dp = [];
  for (let i = 0; i < 600; i++) { dt.push(i * 1000); dp.push(i === 250 ? 18500 : 1000); }
  const dense = R.binBars(dt, dp, xOf, 1000, 600, win);
  assert.ok(dense.length <= 205, 'dense series bins cleanly into 3px columns: ' + dense.length);
  assert.ok(dense.some(b => b.v === 18500), 'dense binning preserves exact peak prefill spike');
}

console.log('monitor rate chart ok');
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", required=True)
    parser.add_argument("--html", required=True, type=Path)
    args = parser.parse_args()
    html = Scripts()
    html.feed(args.html.read_text(encoding="utf-8"))
    if not html.scripts:
        raise AssertionError("Supervisor resource contains no JavaScript")
    for index, (script, module, _) in enumerate(html.scripts):
        # Inside an inline script a comment opener changes how the browser finds the script's
        # end, so the page writes it as "<\!--"; a closing tag would end the script outright.
        if "<!--" in script:
            raise AssertionError(f"Supervisor script {index} contains a literal HTML comment opener")
        command = [args.node, "--check", "-"]
        if module:
            command.insert(1, "--input-type=module")
        result = subprocess.run(command, input=script, text=True,
                                encoding="utf-8", capture_output=True, check=False)
        if result.returncode:
            raise AssertionError(f"Supervisor script {index} cannot parse:\n{result.stderr}")
    print(f"Parsed {len(html.scripts)} Supervisor scripts")

    model = next((script for script, _, name in html.scripts if name == "capacity-model"), None)
    if model is None:
        raise AssertionError("Supervisor resource has no capacity-model script")
    result = subprocess.run([args.node, "-"], input="const window = {};\n" + model + CHECKS, text=True,
                            encoding="utf-8", capture_output=True, check=False,
                            env={**os.environ, "STATE": json.dumps(STATE)})
    if result.returncode:
        raise AssertionError(f"Capacity arithmetic failed:\n{result.stderr}")
    print(result.stdout.strip())

    markdown = next((script for script, _, name in html.scripts if name == "chat-markdown"), None)
    if markdown is None:
        raise AssertionError("Supervisor resource has no chat-markdown script")
    result = subprocess.run([args.node, "-"], input="const window = {};\n" + markdown + MARKDOWN_CHECKS, text=True,
                            encoding="utf-8", capture_output=True, check=False)
    if result.returncode:
        raise AssertionError(f"Chat markdown failed:\n{result.stderr}")
    print(result.stdout.strip())

    speed = next((script for script, _, name in html.scripts if name == "chat-speed-chart"), None)
    if speed is None:
        raise AssertionError("Supervisor resource has no chat-speed-chart script")
    result = subprocess.run([args.node, "-"], input="const window = {};\n" + speed + SPEED_CHART_CHECKS, text=True,
                            encoding="utf-8", capture_output=True, check=False)
    if result.returncode:
        raise AssertionError(f"Chat speed chart failed:\n{result.stderr}")
    print(result.stdout.strip())

    rates = next((script for script, _, name in html.scripts if name == "monitor-rate-chart"), None)
    if rates is None:
        raise AssertionError("Supervisor resource has no monitor-rate-chart script")
    result = subprocess.run([args.node, "-"], input="const window = {};\n" + rates + RATE_CHART_CHECKS, text=True,
                            encoding="utf-8", capture_output=True, check=False)
    if result.returncode:
        raise AssertionError(f"Monitor rate chart failed:\n{result.stderr}")
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
