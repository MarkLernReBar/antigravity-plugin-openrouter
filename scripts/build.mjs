import { build } from "esbuild";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, "dist");
mkdirSync(outDir, { recursive: true });

// 1. Bundle single-file self-contained MCP App HTML
const uiResult = await build({
  entryPoints: [join(root, "src", "app.tsx")],
  bundle: true,
  minify: true,
  format: "iife",
  platform: "browser",
  target: ["es2022"],
  jsx: "automatic",
  outdir: outDir,
  entryNames: "app-bundle",
  write: false,
  define: {
    "process.env.NODE_ENV": '"production"',
  },
});

let js = "";
let css = "";
for (const file of uiResult.outputFiles) {
  if (file.path.endsWith(".js")) js += file.text;
  else if (file.path.endsWith(".css")) css += file.text;
}

const escapeScript = (code) => code.replace(/<\/script>/gi, "<\\/script>");
const escapeStyle = (code) => code.replace(/<\/style>/gi, "<\\/style>");

const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OpenRouter Agents</title>
  <style>${escapeStyle(css)}</style>
</head>
<body>
  <div id="root"></div>
  <script>${escapeScript(js)}</script>
</body>
</html>
`;

const htmlPath = join(outDir, "app.html");
writeFileSync(htmlPath, html, "utf8");
console.log(`Built ${htmlPath} (${(Buffer.byteLength(html, "utf8") / 1024).toFixed(1)} KiB)`);

// 2. Bundle Node ESM MCP server
await build({
  entryPoints: [join(root, "src", "mcp-server.ts")],
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node22",
  outfile: join(outDir, "mcp-server.mjs"),
  banner: {
    js: "import{createRequire as __orReq}from'node:module';const require=__orReq(import.meta.url);",
  },
});
console.log(`Built ${join(outDir, "mcp-server.mjs")}`);
