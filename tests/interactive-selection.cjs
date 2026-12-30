// A cleared menu must keep the last chosen case and coordinate.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { chromium } = require("playwright");

async function clear(menu, expected) {
  await menu.evaluate(select => {
    select.selectedIndex = -1;
    select.dispatchEvent(new Event("change"));
  });
  assert.equal(await menu.inputValue(), expected);
}

(async () => {
  const html = readFileSync("docs/_static/plots/orders.html", "utf8");
  const script = readFileSync("src/gana/plotting/assets/view.js", "utf8");
  assert.ok(html.includes(`<script>${script}</script>`), "Refresh the orders example");
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH,
  });
  try {
    const page = await browser.newPage({ offline: true });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.setContent(html);
    const period = page.locator("section select");
    const schedule = page.locator("header select");
    await period.selectOption("1");
    await clear(period, "1");
    const values = () => page.locator("tbody td").allTextContents();
    assert.deepEqual(await values(), ["1.000", "4.000", "+3.000"]);
    await page.getByRole("button", { name: "Unpin" }).click();
    await schedule.selectOption("0");
    await clear(schedule, "0");
    assert.deepEqual(await values(), ["1.000"]);
    await schedule.selectOption("1");
    assert.deepEqual(await values(), ["4.000"]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})();
