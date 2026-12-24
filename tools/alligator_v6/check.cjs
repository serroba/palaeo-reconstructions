const { chromium } = require("@playwright/test"),
  assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 390, height: 844 },
      isMobile: true,
      hasTouch: true,
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (e) => {
      if (e.type() == "error") console.log(e.text());
    });
    await page.goto(process.argv[2]);
    await page.waitForSelector("#problem", { state: "hidden", timeout: 13000 });
    const snap = async (name) => {
      await page.waitForTimeout(300);
      await page.screenshot({ path: name + ".png" });
    };
    const click = async (s) =>
      page.getByRole("button", { name: s, exact: true }).click();
    console.log(browser.version());
    await click("Reset");
    await snap("portrait");
    await click("Play");
    await page.waitForTimeout(480);
    await click("Pause");
    assert.notEqual(await page.locator("#pose").inputValue(), "40");
    await page.locator("#pose").press("Home");
    assert.equal(await page.locator("#frame").textContent(), "1 / 81");
    assert.match(await page.locator("#v6detail").textContent(), /^-9\.1%/);
    assert.match(await page.locator("#v5gap").textContent(), /^1\.[34] mm$/);
    assert.equal(await page.locator("#v6gap").textContent(), "2.1 mm");
    await click("Section");
    assert(await page.locator("#v6read").isHidden());
    await click("Section");
    await snap("forward");
    await page.locator("#pose").fill("40");
    assert.match(await page.locator("#v6detail").textContent(), /^-3\.1%/);
    assert.equal(await page.locator("#v6gap").textContent(), "3.0 mm");
    for (const [width, height] of [
      [320, 568],
      [568, 320],
      [844, 390],
      [1280, 760],
      [390, 844],
    ]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(150);
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      );
      await click("Reset");
      if (width == 844 || width == 320) await snap("layout" + width);
      await click("Side");
      await click("Angle");
      await page.locator("#part").selectOption("brevis");
      assert.match(await page.locator("#v6detail").textContent(), /^-5\.2%/);
      await click("Zoom in");
      await click("Zoom out");
      if (width === 844) await snap("hip");
      await page.locator("#part").selectOption("longus");
      await page.locator("#focus").selectOption("whole");
      await click("Underside");
      await click("Head-on");
      if (width === 390 || width === 844) {
        await click("▶ Video");
        await page.waitForFunction(
          () => document.querySelector("video").currentTime > 0.05,
        );
        const size = await page.locator("video").evaluate((v) => v.videoWidth);
        assert.equal(size, width === 390 ? 960 : 1920);
        await click("Close");
      }
    }
    assert.deepEqual(errors, []);
    console.log("PASS");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
