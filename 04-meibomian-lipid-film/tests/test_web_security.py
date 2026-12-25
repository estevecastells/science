"""Automated DOM-XSS security & parity regression tests for localStorage-backed web tools.

Executes the actual inline JavaScript of:
  - docs/mgd/index.html (BYOK Gemini API key in localStorage + Open Beauty Facts + Gemini API)
  - docs/nocturnal-dryness/index.html (N-of-1 sleep logger in localStorage)
  - docs/cholu/index.html (N-of-1 CholU session logger in localStorage)
inside a sandboxed Node.js VM DOM harness against adversarial XSS payloads and
verifies byte-for-byte parity with their source mirrors under */web/index.html.
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

MIRROR_PAIRS = [
    ("04-meibomian-lipid-film/web/index.html", "docs/mgd/index.html"),
    ("03-nocturnal-dryness/web/index.html", "docs/nocturnal-dryness/index.html"),
    ("02-cholu/web/index.html", "docs/cholu/index.html"),
]

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

function extractScript(htmlPath) {
  const html = fs.readFileSync(htmlPath, "utf8");
  const scripts = [...html.matchAll(/<script(?![^>]*src=)[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
  if (!scripts.length) throw new Error("No inline script found in " + htmlPath);
  return scripts.join("\n");
}

function makeSandbox(initialIds, initialStorage, opts = {}) {
  const store = new Map(Object.entries(initialStorage || {}));
  const localStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(String(k), String(v)),
    removeItem: k => store.delete(k),
  };

  function makeEl(id, defaults = {}) {
    const listeners = {};
    const el = {
      id,
      value: defaults.value ?? "",
      textContent: defaults.textContent ?? "",
      innerHTML: defaults.innerHTML ?? "",
      className: defaults.className ?? "",
      style: { display: "", width: "", background: "", color: "" },
      dataset: { ...(defaults.dataset || {}) },
      selectedOptions: defaults.selectedOptions || [{ text: "Default (1.0)" }],
      files: [],
      classList: {
        add() {},
        remove() {},
        toggle() {},
      },
      addEventListener(evt, fn) {
        (listeners[evt] = listeners[evt] || []).push(fn);
      },
      async trigger(evt, eventObj = {}) {
        for (const fn of (listeners[evt] || [])) {
          await fn({ preventDefault() {}, target: el, dataTransfer: { files: [] }, ...eventObj });
        }
      },
      querySelectorAll(sel) {
        if (sel === "button[data-obf-idx]") {
          const matches = [...el.innerHTML.matchAll(/data-obf-idx="(\d+)"/g)];
          return matches.map(m => makeEl("", { dataset: { obfIdx: m[1] } }));
        }
        return [];
      },
      click() {},
      select() {},
      remove() {},
      getContext() { return { drawImage() {} }; },
      toDataURL() { return "data:image/jpeg;base64,AA=="; },
    };
    return el;
  }

  const elements = {};
  for (const [id, defs] of Object.entries(initialIds || {})) {
    elements[id] = makeEl(id, defs);
  }
  const getEl = id => {
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  };

  const obfButtons = [];
  const document = {
    getElementById: getEl,
    querySelectorAll(sel) {
      if (sel === "button[data-obf-idx]") return obfButtons;
      return [];
    },
    createElement(tag) { return makeEl(tag); },
    body: { appendChild() {} },
  };
  // Track audit buttons attached inside #obfResults
  const origObf = getEl("obfResults");
  origObf.querySelectorAll = function (sel) {
    if (sel === "button[data-obf-idx]") {
      obfButtons.length = 0;
      const matches = [...origObf.innerHTML.matchAll(/data-obf-idx="(\d+)"/g)];
      for (const m of matches) obfButtons.push(makeEl("", { dataset: { obfIdx: m[1] } }));
      return obfButtons;
    }
    return [];
  };

  const windowObj = {
    location: {
      origin: "https://estevecastells.github.io",
      pathname: "/science/test/",
      search: "",
      hash: opts.hash || "",
    },
    print() {},
  };

  const ctx = vm.createContext({
    window: windowObj,
    document,
    localStorage,
    history: { replaceState() {} },
    navigator: {},
    URL: { createObjectURL: () => "blob:mock" },
    Blob: class { constructor(parts) { this.parts = parts; } },
    fetch: opts.fetch || (async () => ({ ok: false, status: 500, json: async () => ({}) })),
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: () => 1,
    alert: () => {},
    console,
    Math,
    Date,
    JSON,
    Number,
    String,
    Boolean,
    Array,
    Object,
    RegExp,
    Error,
    Float64Array,
    parseInt,
    parseFloat,
    encodeURIComponent,
    decodeURIComponent,
  });

  return { ctx, elements, obfButtons, localStorage };
}

async function runTest(mode, htmlPath) {
  const code = extractScript(htmlPath);

  if (mode === "mgd") {
    const mgdDefaults = {
      heatMode: { value: "sustained_mask" },
      maskTemp: { value: "45" },
      holdMin: { value: "10" },
      lipidQ: { value: "0.25", selectedOptions: [{ text: "Severe MGD (0.25)" }] },
      roomRh: { value: "35" },
      blinkRate: { value: "6" },
      airFlow: { value: "1.0", selectedOptions: [{ text: "Still air (1.0)" }] },
      o1: { value: "2" }, o2: { value: "2" }, o3: { value: "2" },
      o4: { value: "2" }, o5: { value: "2" }, o6: { value: "2" },
    };

    // (1) Open Beauty Facts API XSS + audit auto-log into shelf
    const obfPayload = '<img src=x onerror="steal_obf()">';
    const inciPayload = 'Aqua, Retinol, <svg onload="steal_inci()">';
    const s1 = makeSandbox(
      { ...mgdDefaults, obfQuery: { value: "test cream" } },
      {},
      {
        fetch: async () => ({
          ok: true,
          json: async () => ({
            products: [{ brands: obfPayload, product_name: "Cream", ingredients_text: inciPayload, code: "12345678" }],
          }),
        }),
      }
    );
    vm.runInContext(code, s1.ctx);
    await s1.elements.obfSearchBtn.trigger("click");
    const obfHtml = s1.elements.obfResults.innerHTML;
    if (s1.obfButtons.length) await s1.obfButtons[0].trigger("click");
    const shelfHtml1 = s1.elements.shelfList.innerHTML;

    // (2) Gemini Grounded Web Lookup LLM prompt-injection XSS (API key stored in localStorage!)
    const s2 = makeSandbox(
      { ...mgdDefaults, obfQuery: { value: "mystery lotion" } },
      { science_mgd_gemini_key_v1: "AIzaSyFAKE_TEST_KEY_1234567890" },
      {
        fetch: async (url) => {
          if (String(url).includes("openbeautyfacts")) {
            return { ok: true, json: async () => ({ products: [] }) };
          }
          return {
            ok: true,
            json: async () => ({
              candidates: [{
                content: {
                  parts: [{
                    text: JSON.stringify({
                      brand: '<img src=x onerror="steal_brand()">',
                      product_name: 'Eye Serum',
                      product_type: 'eye cream',
                      inci_text: 'Aqua, Retinol, Phenoxyethanol, <svg onload="steal_g_inci()">',
                      confidence: 'high<img src=x onerror="steal_conf()">',
                      plain_advice: 'Keep away<script>steal_advice()</script>',
                    }),
                  }],
                },
              }],
            }),
          };
        },
      }
    );
    vm.runInContext(code, s2.ctx);
    await s2.elements.obfSearchBtn.trigger("click");

    // (3) Reflected query XSS (no API key, OBF empty)
    const s3 = makeSandbox(
      { ...mgdDefaults, obfQuery: { value: '<img src=x onerror="steal_query()">' } },
      {},
      { fetch: async () => ({ ok: true, json: async () => ({ products: [] }) }) }
    );
    vm.runInContext(code, s3.ctx);
    await s3.elements.obfSearchBtn.trigger("click");

    // (4) Stored localStorage poisoning (shelf + OSDI + daily comfort log + printable sheet)
    const s4 = makeSandbox(
      mgdDefaults,
      {
        science_mgd_shelf_v1: JSON.stringify([{
          id: "1",
          scanned_at: '2026-12-25<img src=x onerror=steal_dt()>',
          name: '<img src=x onerror="steal_ls_name()">',
          source: '<svg onload="steal_ls_src()">',
          verdict: "CRITICAL",
          badgeText: '<img src=x onerror="steal_badge()">',
          badgeCls: 'pill-warn" onmouseover="steal_cls()',
          flags: '<img src=x onerror="steal_flags()">',
          full_inci: '<script>steal_ls_inci()</script>',
        }]),
        science_mgd_osdi_v1: JSON.stringify([{ date: '<img src=x onerror="steal_osdi()">', score: 42 }]),
        science_mgd_n_of_1_v1: JSON.stringify([{
          date: '2026-12-25',
          routine: '<img src=x onerror="steal_routine()">',
          am: 5, pm: 7, screen: 8,
          note: '<svg onload="steal_note()">',
        }]),
      }
    );
    vm.runInContext(code, s4.ctx);
    await s4.elements.printPrepBtn.trigger("click");

    // (5) Malformed percent-encoded URL hash resilience (#gemini_key=%E0%A4%A)
    let hashCrash = null;
    let peakAfterBadHash = "";
    try {
      const s5 = makeSandbox(mgdDefaults, {}, { hash: "#gemini_key=%E0%A4%A" });
      vm.runInContext(code, s5.ctx);
      peakAfterBadHash = s5.elements.kpiPeakT.textContent;
    } catch (e) {
      hashCrash = String(e);
    }

    return {
      obfHtml,
      shelfHtml1,
      geminiObfHtml: s2.elements.obfResults.innerHTML,
      geminiScanHtml: s2.elements.scanResults.innerHTML,
      geminiAiBoxHtml: s2.elements.aiSummaryBox.innerHTML,
      geminiShelfHtml: s2.elements.shelfList.innerHTML,
      reflectedQueryHtml: s3.elements.obfResults.innerHTML,
      storedShelfHtml: s4.elements.shelfList.innerHTML,
      storedOsdiHtml: s4.elements.osdiHist.innerHTML,
      storedMBodyHtml: s4.elements.mBody.innerHTML,
      storedMSummaryHtml: s4.elements.mSummary.innerHTML,
      printHtml: s4.elements.printDynamic.innerHTML,
      hashCrash,
      peakAfterBadHash,
    };
  }

  if (mode === "nocturnal") {
    const s = makeSandbox(
      {
        rh: { value: "35" }, temp: { value: "21" }, oral: { value: "65" }, drugTax: { value: "1.00" },
        logDate: { value: "2026-12-25" },
        logRh: { value: "40" },
        logLever: { value: '<svg onload="steal_lever()">' },
        logDry: { value: "6" },
        logWake: { value: "2" },
        logNote: { value: '<img src=x onerror="steal_note()">' },
      },
      {
        science_nocturnal_dryness_logs_v1: JSON.stringify([{
          date: '2026-12-25<img src=x onerror="steal_dt()">',
          rh: 35,
          lever: '<svg onload="steal_lever()">',
          dry: 7,
          wake: 2,
          note: '<img src=x onerror="steal_note()">',
        }]),
      }
    );
    vm.runInContext(code, s.ctx);
    return {
      logBodyHtml: s.elements.logBody.innerHTML,
      leverStatsHtml: s.elements.leverStats.innerHTML,
    };
  }

  if (mode === "cholu") {
    const s = makeSandbox(
      {},
      {
        cholu_lab_nof1_logs_v1: JSON.stringify([{
          id: 'x1" onclick="steal_id()',
          date: '2026-12-25<img src=x onerror="steal_dt()">',
          trigger: '<svg onload="steal_trig()">',
          condition: 'A_<img src=x onerror="steal_cond()">',
          intensity: 6,
          prickleMin: 5,
          sweatMin: 12,
          sweatRelief: '<script>steal_rel()</script>',
          notes: '',
        }]),
      }
    );
    vm.runInContext(code, s.ctx);
    return {
      logTableHtml: s.elements.logTable.innerHTML,
    };
  }
  throw new Error("Unknown mode: " + mode);
}

const [mode, htmlPath] = process.argv.slice(1);
runTest(mode, htmlPath)
  .then(res => process.stdout.write(JSON.stringify(res)))
  .catch(err => { process.stderr.write(String(err.stack || err)); process.exit(1); });
"""


def _run_node(mode: str, rel_html: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", _NODE_HARNESS, mode, str(ROOT / rel_html)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


_DANGEROUS_TAGS = frozenset({"img", "svg", "script", "iframe", "object", "embed"})


class _XssAuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _DANGEROUS_TAGS:
            self.violations.append(f"raw <{t}> tag")
        for attr_name, _ in attrs:
            if attr_name.lower().startswith("on"):
                self.violations.append(f"event handler attribute {attr_name!r} on <{t}>")


def _assert_no_raw_xss(label: str, html: str) -> None:
    parser = _XssAuditParser()
    parser.feed(html)
    parser.close()
    assert not parser.violations, f"XSS violation(s) in {label}: {parser.violations} | html={html!r}"


def test_mgd_xss_open_beauty_facts_gemini_and_localstorage() -> None:
    """MGD Lab stores a real Google Gemini API key in localStorage; all Open Beauty Facts,
    Gemini Vision/Web LLM, search-query, and localStorage sinks must HTML-escape untrusted data.
    """
    res = _run_node("mgd", "docs/mgd/index.html")
    for key in (
        "obfHtml",
        "shelfHtml1",
        "geminiObfHtml",
        "geminiScanHtml",
        "geminiAiBoxHtml",
        "geminiShelfHtml",
        "reflectedQueryHtml",
        "storedShelfHtml",
        "storedOsdiHtml",
        "storedMBodyHtml",
        "storedMSummaryHtml",
        "printHtml",
    ):
        _assert_no_raw_xss(key, res[key])

    # Confirm escaped text is still rendered (not dropped silently)
    assert "&lt;img" in res["obfHtml"]
    assert "&lt;script&gt;" in res["geminiAiBoxHtml"]
    assert "&lt;img" in res["reflectedQueryHtml"]
    assert "&lt;img" in res["storedShelfHtml"]
    assert "&lt;svg" in res["storedMBodyHtml"]
    assert "&lt;img" in res["printHtml"]

    # Malformed #gemini_key hash must not crash page initialization
    assert res["hashCrash"] is None, f"Malformed hash crashed script: {res['hashCrash']}"
    assert res["peakAfterBadHash"].endswith("°C")


def test_nocturnal_dryness_xss_localstorage_and_note() -> None:
    """Nocturnal Dryness N-of-1 logger shares origin with MGD Lab and must escape log fields."""
    res = _run_node("nocturnal", "docs/nocturnal-dryness/index.html")
    _assert_no_raw_xss("logBodyHtml", res["logBodyHtml"])
    _assert_no_raw_xss("leverStatsHtml", res["leverStatsHtml"])
    assert "&lt;img" in res["logBodyHtml"]
    assert "&lt;svg" in res["leverStatsHtml"]


def test_cholu_xss_localstorage_and_table() -> None:
    """CholU N-of-1 logger shares origin with MGD Lab and must escape log table & button attributes."""
    res = _run_node("cholu", "docs/cholu/index.html")
    _assert_no_raw_xss("logTableHtml", res["logTableHtml"])
    assert "&lt;svg" in res["logTableHtml"]
    assert "&quot;" in res["logTableHtml"]


def test_web_and_docs_html_parity_and_js_syntax() -> None:
    """Verify exact parity between */web/index.html and docs/*/index.html and valid JS syntax."""
    for src_rel, dst_rel in MIRROR_PAIRS:
        src = (ROOT / src_rel).read_text(encoding="utf-8")
        dst = (ROOT / dst_rel).read_text(encoding="utf-8")
        assert src == dst, f"Mirror drift detected between {src_rel} and {dst_rel}"

        # Syntax check every inline <script> block with Node vm.Script
        check_js = (
            'const fs=require("fs"),vm=require("vm");'
            'const h=fs.readFileSync(process.argv[1],"utf8");'
            'for(const m of h.matchAll(/<script(?![^>]*src=)[^>]*>([\\s\\S]*?)<\\/script>/gi))'
            'new vm.Script(m[1],{filename:process.argv[1]});'
        )
        subprocess.run(["node", "-e", check_js, str(ROOT / dst_rel)], check=True)
