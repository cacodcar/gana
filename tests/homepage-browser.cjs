// Exercise the Sphinx homepage with the same server as the documentation tests.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const url = "http://127.0.0.1:8765/index.html";

async function open(browser, options = {}, blocked = false) {
  const page = await browser.newPage(options);
  page.setDefaultTimeout(7500);
  await page.route("**/*", route => {
    const target = new URL(route.request().url());
    if (blocked && target.pathname.endsWith("transport.html")) return route.abort();
    if (target.protocol === "https:") return route.abort();
    return route.continue();
  });
  await page.goto(url);
  await page.evaluate(() => document.fonts.ready);
  return page;
}

async function opening(page) {
  assert.equal(await page.locator("h1").innerText(), "Write multiscale models\nOptimize under uncertainty");
  const lines = await page.locator("h1").evaluate(el =>
    el.clientHeight / parseFloat(getComputedStyle(el).lineHeight));
  assert.ok(Math.abs(lines - 2) < .1, "Both headline lines should fit");
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.getByRole("button", {name: "Copy install command"}).click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), "pip install gana");
  const badges = await page.locator(".g-badges a").evaluateAll(links => links.map(a => a.href));
  assert.equal(badges.length, 9);
  for (const site of ["pypi.org", "pepy.tech", "readthedocs.io", "python-package.yml",
    "native.yml", "codecov.io", "codacy.com", "license.html"]) {
    assert.ok(badges.some(link => link.includes(site)), site);
  }
  assert.equal(await page.locator(".g-first").getAttribute("href"), "tutorials/elements.html");
  assert.match(await page.locator(".g-first").innerText(), /Start Formulating/);
  assert.equal(await page.locator(".g-install code").innerText(), "pip install gana");
  assert.equal(await page.locator('.g-opening a[href="examples/transport.html"]').count(), 1);
  assert.equal(await page.locator('.g-opening a[href*="interactive.html"]').count(), 1);
}

async function map(page) {
  const view = page.frameLocator('iframe[title="Interactive transportation region map"]');
  const first = view.getByLabel("First demand");
  const second = view.getByLabel("Second demand");
  const output = view.locator("output");
  await first.waitFor();
  assert.equal(await first.inputValue(), "400");
  assert.equal(await second.inputValue(), "300");
  assert.equal(await output.innerText(), "Region 3");
  await first.fill("350");
  assert.equal(await output.innerText(), "Region 1 · Region 3");
  await first.fill("700");
  await second.fill("400");
  assert.equal(await output.innerText(), "Outside plotted regions");
  assert.match(await page.locator(".g-worked").innerText(), /400 and 300.*50/);
  await view.getByRole("button", {name:/400.*300/}).click();
  assert.equal(await first.inputValue(), "400");
  const plot = view.locator(".graph");
  const bounds = await view.locator('script[type="application/json"]').evaluate(
    el => JSON.parse(el.textContent).cases[0].rows[0].bounds
  );
  const [left,top,width,height] = bounds;
  const box = await plot.boundingBox();
  const position = {x: (left+width*.15)*box.width, y: (top+height*.25)*box.height};
  if (await page.evaluate(() => navigator.maxTouchPoints)) await plot.tap({position});
  else {
    await plot.hover({position});
    assert.match(await view.locator("aside").innerText(), /Region 2/);
    await plot.click({position});
  }
  assert.equal(await output.innerText(), "Region 2");
  assert.ok(await view.locator("body").evaluate(el => el.scrollWidth <= el.clientWidth));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
}

async function fallback(page) {
  const picture = page.locator(".g-map img");
  await picture.evaluate(img => img.decode());
  assert.ok(await picture.isVisible());
  assert.ok(!await page.locator(".g-map iframe").isVisible());
  assert.match(await page.locator(".g-worked").innerText(), /400 and 300.*50/);
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
  try {
    for (const width of [1440, 1024, 390, 320]) {
      const page = await open(browser, {viewport: {width, height: 900}, hasTouch: width < 500});
      await opening(page);
      await map(page);
      await page.emulateMedia({media: "print"});
      await fallback(page);
      await page.close();
    }
    for (const javaScriptEnabled of [true, false]) {
      const page = await open(browser, {javaScriptEnabled}, javaScriptEnabled);
      await fallback(page);
      await page.close();
    }
    console.log("Passed homepage map, selection, navigation and fallback checks.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
