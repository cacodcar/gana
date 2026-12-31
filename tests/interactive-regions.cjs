// Use the real two-parameter solution and its final SVG at both reading widths.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {chromium} = require("playwright");

const html = execFileSync("python", ["-c", [
  "from tests.interactive_regions_test import example",
  "from gana.plotting import interactive",
  "print(interactive(example()).to_html())",
].join("\n")], {encoding: "utf8", maxBuffer: 4 * 1024 * 1024});
const documentText = html.slice(html.indexOf("<!doctype html>"));

async function inspect(browser, width) {
  const page = await browser.newPage({offline: true, hasTouch: width < 500, viewport: {width, height: 880}});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.setContent(documentText);
  await page.locator("img").evaluate(img => img.decode());
  const output = page.locator("output");
  const second = page.getByLabel("Second");
  assert.equal(await output.textContent(), "Region 2");
  await second.fill("2");
  assert.equal(await output.textContent(), "Region 1 · Region 2");
  await second.fill("3.1");
  assert.equal(await output.textContent(), "Outside plotted regions");
  await page.getByRole("button", {name: "2.000, 2.500"}).click();
  assert.equal(await output.textContent(), "Region 1");
  const graph = page.locator(".graph");
  const {x,y,width:w,height:h} = await graph.boundingBox();
  const [left,top,dx,dy] = await page.locator('script[type="application/json"]').evaluate(
    el => JSON.parse(el.textContent).cases[0].rows[0].bounds
  );
  const position = [x + (left + dx/2)*w, y + (top + 0.75*dy)*h];
  if (width < 500) await page.touchscreen.tap(...position);
  else {
    await page.mouse.move(...position);
    assert.match(await page.locator("aside").innerText(), /Region 2/);
    assert.equal(await output.textContent(), "Region 1");
    await page.mouse.click(...position);
  }
  assert.equal(await second.inputValue(), "1");
  assert.equal(await output.textContent(), "Region 2");
  await page.getByRole("button", {name: "Full precision"}).click();
  assert.equal(await second.inputValue(), "1");
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_EXECUTABLE_PATH});
  try {
    for (const width of [1280, 390]) await inspect(browser, width);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
