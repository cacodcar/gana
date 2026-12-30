// Exercise the public HTML export in an offline browser at both reading widths.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright");

const html = execFileSync("python", [
  "-c",
  "from tests.plotting_interactive_test import example; print(example().to_html())",
], { encoding: "utf8", maxBuffer: 4 * 1024 * 1024 });

async function inspect(browser, width) {
  const page = await browser.newPage({
    offline: true,
    viewport: { width, height: 800 },
    hasTouch: width === 390,
  });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.setContent(html);
  const visible = page.locator("figure:visible");
  const row = page.locator("tbody tr").filter({ hasText: "Grid" });
  const values = () => row.locator("td").allTextContents();
  const hour = page.locator("section select");
  const control = name => page.getByRole("button", { name, exact: true });
  assert.equal(await visible.count(), 2);
  assert.deepEqual(await values(), ["0.000", "4.667", "+4.667"]);
  await hour.press("ArrowDown");
  assert.deepEqual(await values(), ["0.000", "2.556", "+2.556"]);
  assert.equal(await page.locator(".graph i").count(), 4);
  await control("Swap reference").click();
  assert.deepEqual(await values(), ["2.556", "0.000", "−2.556"]);
  await control("Full precision").click();
  assert.deepEqual(await values(), ["2.555556", "0", "−2.555556"]);
  await control("Unpin").click();
  const select = page.locator("header select");
  assert.equal(await visible.count(), 1);
  await select.press("ArrowDown");
  assert.deepEqual(await values(), ["2.555556"]);
  await select.press("ArrowUp");
  assert.deepEqual(await values(), ["0"]);
  await control("Pin and compare").click();
  const graph = visible.first().locator(".graph");
  const { x, y, width: w, height: h } = await graph.boundingBox();
  if (width === 390) await page.touchscreen.tap(x + w*0.25, y + h*0.24);
  else await page.mouse.click(x + w*0.25, y + h*0.24);
  assert.equal(await hour.inputValue(), "0");
  assert.deepEqual(await values(), ["0", "4.666667", "+4.666667"]);
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH,
  });
  try {
    await inspect(browser, 1280);
    await inspect(browser, 390);
    const fallback = await browser.newPage({javaScriptEnabled: false, offline: true});
    await fallback.setContent(html);
    assert.equal(await fallback.locator("img:visible").count(), 2);
    assert.ok(await fallback.evaluate(() => [...document.images].every(img => img.naturalWidth)));
  } finally {
    await browser.close();
  }
})();
