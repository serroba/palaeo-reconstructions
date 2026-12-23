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
    await snap("portrait");
    await click("Muscles");
    await snap("tissue");
    await page.locator("#muscle").selectOption("Iliotibialis");
    await page.locator("#pose").press("Home");
    assert.equal(await page.locator("#percent").textContent(), "0%");
    await click("Play");
    await page.waitForTimeout(600);
    await click("Pause");
    assert.notEqual(await page.locator("#percent").textContent(), "0%");
    await page.locator("#muscle").selectOption("Caudofemoralis longus");
    await click("Reset");
    for (const [width, height] of [
      [320, 568],
      [568, 320],
      [844, 390],
      [1280, 760],
      [390, 844],
    ]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(200);
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      );
      await click("Side");
      await click("Angle");
      if (width == 844 || width == 1280) await snap("layout" + width);
      await click("Muscles");
      await click("Pelvis");
      await click("Wipe");
      await page.locator("#split").press("ArrowRight");
      assert.equal(
        await page.locator("#split").getAttribute("aria-valuenow"),
        "54",
      );
      if (width === 390) await snap("muscleWipe");
      await click("Wipe");
      await click("V2 / CT");
      await click("Tail base");
      await click("Outer tail");
      await click("Whole");
      await click("V3 / CT");
      if (width === 390) {
        await click("Outer tail");
        await snap("fit");
      }
      await click("Thigh");
      await click("Zoom in");
      assert.equal(await page.locator("#delta").textContent(), "0%");
      await click("Reset");
      assert.equal(await page.locator("#delta").textContent(), "87%");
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
