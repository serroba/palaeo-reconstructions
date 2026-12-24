// What V7's page must read. tools/gator/web/check.cjs drives the page and
// calls each of these at the moment its comment names.
const assert = require("node:assert/strict");
module.exports = {
  // The later of the two versions shown. Section must hide its readout.
  later: "v7",
  // The button for the side view.
  side: "Right side",
  // Frame 1 is the right foot landing. V6 holds the femur above level.
  async first({ text }) {
    assert.match(await text("#v7detail"), /^[-+]?\d+\.\d% vs V6$/);
    assert.match(await text("#v6gap"), /^\d+\.\d mm$/);
    assert.match(await text("#v7gap"), /^\d+\.\d mm$/);
    assert(parseFloat(await text("#v6below")) < 0);
    assert(parseFloat(await text("#v7below")) > 15);
  },
  // After frame 1 and before the check returns to frame 41.
  // Mid-stance: Reilly et al. 2005 report 51 to 60 degrees in a high walk.
  async stroke({ page, text, snap }) {
    await page.locator("#pose").fill("20");
    const low = parseFloat(await text("#v7below"));
    assert(low > 45 && low < 65, "mid-stance femur " + low);
    await snap("midstance");
  },
  // Frame 41 at each size, from the right then at an angle, brevis alone.
  async brevis({ text }) {
    assert.match(await text("#v7detail"), /^[-+]?\d+\.\d% vs V6$/);
  },
};
