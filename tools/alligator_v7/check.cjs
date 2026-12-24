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
    const text = (id) => page.locator(id).textContent();
    // Frame 1 is the right foot landing. V6 holds the femur above level.
    assert.match(await text("#v7detail"), /^[-+]?\d+\.\d% vs V6$/);
    assert.match(await text("#v6gap"), /^\d+\.\d mm$/);
    assert.match(await text("#v7gap"), /^\d+\.\d mm$/);
    assert(parseFloat(await text("#v6below")) < 0);
    assert(parseFloat(await text("#v7below")) > 15);
    await click("Section");
    assert(await page.locator("#v7read").isHidden());
    await click("Section");
    await snap("forward");
    // Mid-stance: Reilly et al. 2005 report 51 to 60 degrees in a high walk.
    await page.locator("#pose").fill("20");
    const low = parseFloat(await text("#v7below"));
    assert(low > 45 && low < 65, "mid-stance femur " + low);
    await snap("midstance");
    await page.locator("#pose").fill("40");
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
      await click("Right side");
      await click("Angle");
      await page.locator("#part").selectOption("brevis");
      assert.match(await text("#v7detail"), /^[-+]?\d+\.\d% vs V6$/);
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
