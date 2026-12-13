"""Apertura del sito (docs/assets/app.js, start() e createClient()), provata con Node.

app.js gira con un DOM finto che accetta tutto e un Supabase finto che risponde dopo 60 ms:
le richieste dell'apertura devono partire insieme (una tappa di rete, non tre), una richiesta che
fallisce non lascia la pagina bianca, e il collegamento al database non riprova da solo e si
arrende dopo 20 s sulle sole letture.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"
NODE = shutil.which("node")

RUNNER = r"""
const fs = require("fs"), path = require("path");
const [assets, scenario] = process.argv.slice(1);
const work = fs.mkdtempSync(path.join(require("os").tmpdir(), "site-"));
for (const f of ["app.js", "registra.js", "report-csv.js"]) {
  let s = fs.readFileSync(path.join(assets, f), "utf8").replace(/(\.js)\?v=\d+/g, "$1");
  fs.writeFileSync(path.join(work, f.replace(/\.js$/, ".mjs")), s.replace(/\.js"/g, '.mjs"'));
}
// a DOM that accepts everything; #content remembers what is written in it
const written = [];
const el = (name) => new Proxy(function () {}, {
  get(t, k) {
    if (k === Symbol.toPrimitive) return () => "";
    if (k === "then") return undefined;
    if (k === "textContent" || k === "value") return t[k] ?? "";
    if (k === "children" || k === "length") return t[k] ?? (name === "#content" ? { length: written.length } : []);
    if (k === "innerHTML") return t[k] ?? "";
    if (k === "insertAdjacentHTML") return (_w, h) => written.push(h);
    if (k === "querySelector") return () => null;
    if (k === "querySelectorAll") return () => [];
    if (k === "matches") return () => false;
    if (k in t) return t[k];
    return el(name + "." + String(k));
  },
  set(t, k, v) { t[k] = v; if (name === "#content" && k === "innerHTML" && v) written.push(v); return true; },
  apply() { return el(name + "()"); },
});
const doc = new Proxy({}, { get: (t, k) => k === "querySelector" ? (s) => el(s) : k === "querySelectorAll" ? () => [] : el("document." + String(k)) });
const status = [];
globalThis.document = doc;
globalThis.window = { APP_CONFIG: { supabaseUrl: "http://x", supabaseKey: "k" }, matchMedia: () => ({ matches: true }), addEventListener() {}, isSecureContext: false, scrollY: 0 };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage = globalThis.localStorage;
Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
globalThis.location = { search: "", hash: "", href: "http://x/" };
globalThis.history = { replaceState() {}, pushState() {} };
globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);

const t0 = Date.now();
const starts = {};
const fail = scenario === "species-fails" ? "species_stats" : scenario === "list-fails" ? "observations-list" : "";
const query = (table) => {
  const q = { table, head: false };
  const done = () => new Promise((resolve) => {
    const key = table === "observations" && !q.head ? "observations-list" : table + (q.head ? "-count" : "");
    (starts[key] ||= []).push(Date.now() - t0);
    setTimeout(() => {
      if (key === fail) return resolve({ data: null, error: new Error("boom") });
      const row = { id: 1, day: "2026-11-19", status: "pending", scientific_name: "Parus major", clips: [] };
      resolve({ data: table === "observations" ? [row] : table === "species_stats" ? [{ scientific_name: "Parus major", italian_name: "Cinciallegra" }] : [], error: null, count: 0 });
    }, 60);
  });
  const chain = new Proxy(q, {
    get(t, k) {
      if (k === "then") return (a, b) => done().then(a, b);
      if (k === "select") return (_c, opts) => { if (opts?.head) q.head = true; return chain; };
      return () => chain;
    },
  });
  return chain;
};
let created;
globalThis.window.supabase = { createClient: (url, key, opts) => { created = opts; return { from: query, storage: { from: () => ({}) } }; } };

import(path.join(work, "app.mjs")).then(async () => {
  await new Promise((r) => setTimeout(r, 500));
  const out = { starts, written: written.join("\n").length, painted: /observation/.test(written.join("\n")), errorPage: /Non riesco a caricare/.test(written.join("\n")), retry: created.db.retry, schema: created.db.schema };
  const keep = setInterval(() => {}, 50); // the timeout timer alone does not keep Node alive
  if (created.global) {
    // the timeout: only reads give up, after 20000 ms
    const asked = [];
    const realTimeout = AbortSignal.timeout;
    AbortSignal.timeout = (ms) => { asked.push(ms); return realTimeout.call(AbortSignal, 5); };
    globalThis.fetch = (url, o) => new Promise((resolve, reject) => {
      if (!o.signal) return resolve("sent");
      o.signal.addEventListener("abort", () => reject(o.signal.reason));
    });
    out.get = await created.global.fetch("http://x", { method: "GET" }).then(() => "answered", (e) => e.name);
    out.post = await created.global.fetch("http://x", { method: "POST" });
    out.asked = asked;
  }
  clearInterval(keep);
  process.stdout.write(JSON.stringify(out));
  process.exit(0);
}).catch((e) => { console.error(e); process.exit(1); });
"""


@unittest.skipUnless(NODE, "Node non installato")
class SiteStartTest(unittest.TestCase):
    def run_scenario(self, scenario: str) -> dict:
        proc = subprocess.run(
            [NODE, "-e", RUNNER, str(ASSETS), scenario], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_requests_start_together(self):
        out = self.run_scenario("ok")
        first = [out["starts"][k][0] for k in ("species_stats", "shared_settings", "observations-list", "observations-count", "clips-count")]
        # one round of network: all asked before the first answer (60 ms) could arrive
        self.assertLess(max(first) - min(first), 40, out["starts"])
        self.assertEqual(len(out["starts"]["observations-list"]), 1)  # the list is asked once
        self.assertTrue(out["painted"])

    def test_species_failing_still_shows_the_list(self):
        out = self.run_scenario("species-fails")
        self.assertTrue(out["painted"])
        self.assertFalse(out["errorPage"])

    def test_list_failing_says_it_in_the_page(self):
        out = self.run_scenario("list-fails")
        self.assertTrue(out["errorPage"])

    def test_client_does_not_retry_and_reads_time_out(self):
        out = self.run_scenario("ok")
        self.assertIs(out["retry"], False)
        self.assertEqual(out["schema"], "birds")
        self.assertEqual(out["get"], "TimeoutError")
        self.assertEqual(out["post"], "sent")
        self.assertEqual(out["asked"], [20000])


if __name__ == "__main__":
    unittest.main()
