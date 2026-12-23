// Optional, offline renderer for review stills. Run with Playwright and Three installed.
import { chromium } from "@playwright/test";
import { createRequire } from "node:module";
import { readFile, mkdir } from "node:fs/promises";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const root = fileURLToPath(new URL("../../", import.meta.url));
const three = resolve(
  dirname(createRequire(import.meta.url).resolve("three")),
  "..",
);
const output = join(root, "build/tyrannosaurus-rex/frames");
await mkdir(output, { recursive: true });
const patch = execFileSync(
  process.env.PYTHON || "python3",
  [join(root, "tools/rex_lips.py")],
  { maxBuffer: 16 * 1024 * 1024 },
);
const origin = "http://study.test";
const html = `<!doctype html><script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><script type="module" src="/scene.js"></script>`;
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: ["--enable-unsafe-swiftshader"],
});
try {
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.error(error));
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (url.origin !== origin) return route.abort();
    if (path === "/")
      return route.fulfill({ contentType: "text/html", body: html });
    if (path === "/patch.json")
      return route.fulfill({ contentType: "application/json", body: patch });
    if (path === "/original.glb")
      return route.fulfill({
        path: join(
          root,
          "species/tyrannosaurus-rex/reference/tyrannosaurus.glb",
        ),
      });
    if (path === "/scene.js")
      return route.fulfill({
        contentType: "text/javascript",
        body: await readFile(join(root, "tools/review/scene.js")),
      });
    if (path.startsWith("/three/") && path.endsWith(".js"))
      return route.fulfill({
        contentType: "text/javascript",
        path: join(three, path.slice("/three/".length)),
      });
    return route.abort();
  });
  await page.goto(origin);
  await page.waitForFunction(() => window.ready);
  for (const [view, angle] of Object.entries({
    profile: 180,
    angle: 144,
    front: 90,
    right: 0,
  })) {
    for (const [name, pose] of Object.entries({
      rest: "11.2",
      idle: "idle",
      parted: "0",
      gape: "gape",
      bite: "bite",
    })) {
      for (const mode of name === "bite" ? ["base"] : ["base", "new"]) {
        const data = await page.evaluate(
          (args) => window.draw(...args),
          [angle, pose, mode, 1280, 864],
        );
        const file = join(output, [view, name, mode].join("-") + ".webp");
        execFileSync("cwebp", ["-quiet", "-q", "89", "-o", file, "--", "-"], {
          input: Buffer.from(data.split(",")[1], "base64"),
        });
      }
    }
  }
  console.log("Review frames written to", output);
} finally {
  await browser.close();
}
