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
const blend = process.argv.includes("--v3");
const motion = blend || process.argv.includes("--motion");
const output = join(
  root,
  "build/tyrannosaurus-rex",
  blend ? "motion-v3" : motion ? "motion" : "frames",
);
await mkdir(output, { recursive: true });
const patch = execFileSync(
  process.env.PYTHON || "python3",
  [join(root, "tools/rex_lips.py")],
  { maxBuffer: 16 * 1024 * 1024 },
);
const v2 =
  motion &&
  execFileSync(
    process.env.PYTHON || "python3",
    [join(root, "tools/rex_v2.py")],
    { maxBuffer: 16 * 1024 * 1024 },
  );
const v3 =
  blend &&
  execFileSync(
    process.env.PYTHON || "python3",
    [join(root, "tools/rex_v3.py")],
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
    if (blend && path === "/v3.json")
      return route.fulfill({ contentType: "application/json", body: v3 });
    if (path === "/")
      return route.fulfill({ contentType: "text/html", body: html });
    if (motion && path === "/next.json")
      return route.fulfill({ contentType: "application/json", body: v2 });
    if (path === "/patch.json")
      return route.fulfill({ contentType: "application/json", body: patch });
    if (path === "/original.glb")
      return route.fulfill({
        path: join(
          root,
          "species/tyrannosaurus-rex/reference/tyrannosaurus.glb",
        ),
      });
    if (path === "/scene.js" || path === "/motion.js")
      return route.fulfill({
        contentType: "text/javascript",
        body: await readFile(join(root, "tools/review", path.slice(1))),
      });
    if (path.startsWith("/three/") && path.endsWith(".js"))
      return route.fulfill({
        contentType: "text/javascript",
        path: join(three, path.slice("/three/".length)),
      });
    return route.abort();
  });
  await page.goto(origin + (blend ? "/?history" : motion ? "/?motion" : "/"));
  await page.waitForFunction(() => window.ready);
  if (motion) await renderMotion(page);
  else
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

async function renderMotion(page) {
  const { writeFile } = await import("node:fs/promises");
  const fps = 24;
  for (const [name, seconds] of Object.entries(
    blend ? { open: 8 } : { open: 8, walk: 3, idle: 8 },
  )) {
    const dir = join(output, name);
    await mkdir(dir, { recursive: true });
    let start;
    for (let index = 0; index <= seconds * fps; index++) {
      const frame = await page.evaluate(
        (args) => window.motion(...args),
        blend ? [name, index / fps, 800, 544] : [name, index / fps, 896, 608],
      );
      const bytes = Buffer.from(frame.split(",")[1], "base64");
      if (index === 0) start = bytes;
      if (index === seconds * fps) {
        if (!start.equals(bytes))
          throw new Error(name + " loop failed to close");
        break;
      }
      await writeFile(join(dir, index + ".jpg"), bytes);
      if (index % fps === 0) console.log(name, index / fps);
    }
    execFileSync("ffmpeg", [
      "-loglevel",
      "error",
      "-y",
      "-framerate",
      String(fps),
      "-i",
      join(dir, "%d.jpg"),
      "-frames:v",
      String(seconds * fps),
      "-an",
      "-c:v",
      "libx264",
      "-crf",
      "16",
      "-preset",
      "medium",
      "-pix_fmt",
      "yuv420p",
      "-g",
      "24",
      "-movflags",
      "+faststart",
      "-metadata",
      "comment=Adapted from AnimalAnimator.com under CC BY 4.0 https://animalanimator.com/free-3d-animated-t-rex-reference/ | T. rex lip geometry, motion and lighting study",
      join(output, name + ".mp4"),
    ]);
  }
}
