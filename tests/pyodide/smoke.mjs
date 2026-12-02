// Pyodide smoke test: build the sclab wheel, install it in Pyodide (node),
// then run driver.py. Needs network (the Pyodide CDN and PyPI). See README.md.
//
//   node tests/pyodide/smoke.mjs
//
// Env: PYODIDE_JS  path to pyodide.mjs (default: the "pyodide" npm package)
//      PYODIDE_CACHE  directory for downloaded Pyodide packages (optional)
//      SCLAB_WHEEL  a prebuilt sclab wheel (default: built with `uv build`)
import { execFileSync } from "node:child_process";
import { createServer } from "node:http";
import { mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");

let wheel = process.env.SCLAB_WHEEL;
if (!wheel) {
  const out = mkdtempSync(join(tmpdir(), "sclab-wheel-"));
  execFileSync("uv", ["build", "--wheel", "--out-dir", out, root], { stdio: "inherit" });
  wheel = join(out, readdirSync(out).find((f) => f.endsWith(".whl")));
}

const pyodideJs = process.env.PYODIDE_JS;
const { loadPyodide } = await import(pyodideJs ? pathToFileURL(pyodideJs).href : "pyodide");
const options = process.env.PYODIDE_CACHE ? { packageCacheDir: process.env.PYODIDE_CACHE } : {};
const py = await loadPyodide(options);

py.FS.mkdirTree("/wheels");
py.FS.writeFile(`/wheels/${basename(wheel)}`, readFileSync(wheel));
await py.loadPackage("micropip", { messageCallback: () => {} });

// Serves Pyodide's file system over HTTP (GET, HEAD, one byte range), for
// driver.py's read_adata/gene_values URL checks: http://127.0.0.1:<port>/srv/...
const server = createServer((req, res) => {
  let data;
  try {
    data = py.FS.readFile(decodeURIComponent(new URL(req.url, "http://x").pathname));
  } catch {
    res.writeHead(404).end();
    return;
  }
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
  if (!m) {
    res.writeHead(200, { "Content-Length": data.length }).end(data);
    return;
  }
  const [start, end] = m[1] === ""
    ? [data.length - Number(m[2]), data.length]
    : [Number(m[1]), m[2] === "" ? data.length : Number(m[2]) + 1];
  res.writeHead(206, { "Content-Range": `bytes ${start}-${end - 1}/${data.length}` });
  res.end(data.subarray(start, end));
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
py.runPython(`import os; os.environ["SCLAB_SMOKE_HTTP"] = "http://127.0.0.1:${server.address().port}"`);

const t0 = Date.now();
try {
  await py.runPythonAsync(`
import micropip
# anndata needs typing-extensions>=4.16, newer than Pyodide's
await micropip.install("typing-extensions>=4.16", reinstall=True)
await micropip.install("emfs:/wheels/${basename(wheel)}")
await micropip.install("pylimma")  # the 'de' extra
# the 'de-edger' extra without numba (no wasm build): sclab swaps in NumPy kernels
await micropip.install(["statsmodels", "matplotlib"])
await micropip.install("edgepython", deps=False)
try:  # the 'de-deseq2' extra: pure Python, needs formulaic; the smoke test skips it if it fails
    await micropip.install("pydeseq2")
except Exception as e:
    print("[SKIP] pydeseq2 not installable:", str(e)[:300])
await micropip.install("scikit-misc")  # HVG flavors seurat_v3, seurat_v3_paper
# scrublet without annoy, umap-learn, numba (no wasm builds): exact neighbors
await micropip.install(["scikit-image", "matplotlib"])
await micropip.install("scrublet", deps=False)
# scDblFinder without R (the 'scdblfinder-py' extra): Pyodide's own xgboost wasm build
await micropip.install(["xgboost", "igraph", "tqdm"])
await micropip.install("pyscdblfinder", deps=False)
`);
  console.log(`[OK] installed sclab and its dependencies (${Date.now() - t0} ms)`);
  await py.runPythonAsync(readFileSync(join(here, "driver.py"), "utf8"));
} catch (e) {
  console.error(String(e.message ?? e));
  console.error("SMOKE TEST FAILED");
  process.exit(1);
} finally {
  server.close();
}
