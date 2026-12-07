import { build } from "esbuild";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const tmpDir = mkdtempSync(join(tmpdir(), "openrouter-ts-tests-"));
const outFile = join(tmpDir, "mcp-server.test.mjs");

try {
  await build({
    entryPoints: [join(root, "tests", "mcp-server.test.ts")],
    bundle: true,
    platform: "node",
    format: "esm",
    target: "node22",
    outfile: outFile,
  });

  const result = spawnSync(process.execPath, ["--test", outFile], {
    stdio: "inherit",
    cwd: root,
  });
  process.exitCode = result.status ?? 1;
} finally {
  rmSync(tmpDir, { recursive: true, force: true });
}
