// What V6's page must read. tools/gator/web/check.cjs drives the page and
// calls each of these at the moment its comment names.
const assert = require("node:assert/strict");
module.exports = {
  // The later of the two versions shown. Section must hide its readout.
  later: "v6",
  // The button for the side view.
  side: "Side",
  // Frame 1.
  async first({ text }) {
    assert.match(await text("#v6detail"), /^-9\.1%/);
    assert.match(await text("#v5gap"), /^1\.[34] mm$/);
    assert.equal(await text("#v6gap"), "2.1 mm");
  },
  // Frame 41.
  async middle({ text }) {
    assert.match(await text("#v6detail"), /^-3\.1%/);
    assert.equal(await text("#v6gap"), "3.0 mm");
  },
  // Frame 41 at each size, from the side then at an angle, brevis alone.
  async brevis({ text }) {
    assert.match(await text("#v6detail"), /^-5\.2%/);
  },
};
