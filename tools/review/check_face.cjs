const { chromium } = require("@playwright/test");
const fs = require("node:fs");
const dir = require("node:path").resolve(
  __dirname,
  "../../build/tyrannosaurus-rex/phone-check",
);
fs.mkdirSync(dir, { recursive: true });
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const link = process.argv[2] || "http://127.0.0.1:5259/";
    const page = await browser.newPage({
      viewport: { width: 390, height: 844 },
      isMobile: true,
      hasTouch: true,
      deviceScaleFactor: 1,
    });
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (msg) => {
      if (msg.type() === "error") console.log(msg.text());
    });
    await page.goto(link + "?frame=92");
    const ready = () =>
      page.waitForFunction(() => {
        const v = document.querySelector("video");
        return v.readyState >= 2 && !v.seeking;
      });
    await ready();
    const snapshot = () =>
      page.evaluate(() => {
        const v = document.querySelector("video");
        const box = (s) => {
          let b = document.querySelector(s).getBoundingClientRect();
          return [b.x, b.y, b.width, b.height].map(Math.round);
        };
        return {
          frame: Math.floor(v.currentTime * 24),
          width: document.documentElement.scrollWidth,
          stage: box("#stage"),
          poses: box(".poses"),
          play: box("#play"),
          paused: v.paused,
          rate: v.playbackRate,
          text: document.querySelector("figcaption").textContent,
        };
      });
    console.log("main", await snapshot());
    assert.equal((await snapshot()).frame, 92);
    assert.equal(
      await page
        .locator("video")
        .evaluate((v) => v.videoWidth + "x" + v.videoHeight),
      "1440x960",
    );
    await page.screenshot({ path: dir + "/main.png" });
    const tile = () =>
      page.evaluate(() =>
        Array.from(
          document.querySelectorAll("canvas"),
          (c) => c.toDataURL("image/png").length,
        ),
      );
    const original = await tile();
    await page.locator('nav button[value="2"]').tap();
    const changed = await tile();
    assert.notEqual(original[0], changed[0]);
    assert.equal(original[1], changed[1]);
    await page.locator("#mode").tap();
    await page.locator("#zoom").tap();
    await page.locator("#divider").fill("64");
    assert.equal(
      await page
        .locator("#stage")
        .evaluate((el) => el.style.getPropertyValue("--split")),
      "64%",
    );
    assert.equal((await snapshot()).text, "V4");
    await page.screenshot({ path: dir + "/wipe.png" });
    await page.locator("#mode").tap();
    await page.locator("#zoom").tap();
    await page.locator('nav button[value="3"]').tap();
    for (let f of [67, 151, 92]) {
      await page.locator('[data-frame="' + f + '"]').tap();
      await ready();
      assert.equal((await snapshot()).frame, f);
    }
    await page.locator("#rate").tap();
    await page.locator("#play").tap();
    await page.waitForFunction(
      () => document.querySelector("video").currentTime > 4.04,
    );
    await page.locator("#play").tap();
    const shot = await snapshot();
    assert.equal(shot.rate, 0.5);
    assert.equal(shot.paused, true);
    await page.locator("#frame").fill("111");
    await ready();
    assert.equal((await snapshot()).frame, 111);
    for (let [width, height] of [
      [844, 390],
      [667, 375],
      [568, 320],
      [320, 568],
      [375, 667],
      [412, 915],
      [1024, 768],
    ]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(90);
      let layout = await snapshot();
      assert.ok(layout.play[1] + layout.play[3] <= height);
      assert.equal(layout.width, width);
      assert.equal(layout.frame, 111);
      if (width === 844 || width === 320)
        await page.screenshot({ path: dir + "/" + width + ".png" });
    }
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(link + "?compare=v5&wipe=1");
    await ready();
    assert.equal((await snapshot()).frame, 92);
    assert.equal((await snapshot()).text, "V5");
    assert.equal((await snapshot()).paused, true);
    await page.emulateMedia({ reducedMotion: "no-preference" });
    await page.goto(link);
    await ready();
    await page.waitForFunction(
      () => document.querySelector("video").currentTime > 0.25,
    );
    assert.deepEqual(errors, []);
    console.log("passed");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
