// Check the generated homepage against the same local server as docs-browser.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const home = "http://127.0.0.1:8765/index.html";
const controls = ".battery-controls button";
const answer = ".battery-result:visible";
const snippet = ".battery-code pre:visible";

async function typography(page, mode) {
  const heading = mode === "light" ? "rgb(80, 0, 0)" : "rgb(255, 248, 238)";
  const objectRed = mode === "light" ? "rgb(146, 28, 57)" : "rgb(228, 138, 156)";
  const css = (selector, property) => page.locator(selector).first()
    .evaluate((el, key) => getComputedStyle(el)[key], property);
  const colors = selector => page.locator(selector).evaluateAll(
    nodes => [...new Set(nodes.map(el => getComputedStyle(el).color))]
  );
  assert.equal(await css(".g-header", "backgroundColor"), await css("body", "backgroundColor"));
  assert.equal(await css(".g-bar nav a", "fontWeight"), "700");
  assert.match(await css(".g-intro p", "fontFamily"), /Latin Modern Roman/);
  assert.match(await css(snippet, "fontFamily"), /DM Mono/);
  assert.deepEqual(await colors(".g-page h2"), [heading]);
  const letters = ".g-page dt b, #programs h2 b";
  assert.deepEqual(await page.locator(letters).allTextContents(), [..."PVTIFCO", "Pr", "g"]);
  assert.deepEqual(await colors(letters), [objectRed]);
  assert.ok(!(await colors(".g-page dt a, #programs h2 a")).includes(objectRed));

  const symbols = ".battery-code .nc-Gana";
  const names = new Set(await page.locator(symbols).allTextContents());
  assert.deepEqual(names, new Set(["I", "P", "Prg", "V", "T"]));
  assert.deepEqual(await colors(symbols), [objectRed]);
}

async function desktop(page) {
  const buttons = page.locator(controls);
  const active = page.locator(answer);
  const python = page.locator(snippet);
  const original = await python.textContent();
  const status = page.locator(".battery [role=status]");
  await buttons.nth(5).hover();
  await page.locator('[data-view="reoptimization"]').waitFor();
  assert.equal(await status.textContent(), "");
  assert.equal(await buttons.first().getAttribute("aria-pressed"), "true");
  await active.locator("a").hover();
  assert.match(await active.innerText(), /\$560/);
  await page.mouse.move(0, 0);
  assert.equal(await python.textContent(), original);

  await buttons.first().focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Tab");
  assert.equal(await page.locator(":focus").getAttribute("href"), "tutorials/display.html");
  await page.keyboard.press("Escape");
  assert.equal(await python.textContent(), original);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  assert.match(await status.textContent(), /Set notation/);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Space");
  assert.match(await status.textContent(), /Mixed integers/);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Escape");
  assert.equal(await buttons.nth(2).getAttribute("aria-pressed"), "true");
  assert.equal(await active.getAttribute("data-view"), "variables");

  const resultTop = () => active.evaluate(el => el.getBoundingClientRect().top + scrollY);
  const top = await resultTop();
  for (const i of [1, 2, 3, 4, 5, 6, 7, 8, 0]) {
    await buttons.nth(i).click();
    assert.equal(await active.count(), 1);
    assert.equal(await python.count(), 1);
    assert.equal(await resultTop(), top);
    assert.equal(await python.innerText(), await python.textContent());
    assert.ok(await python.locator(".battery-focus").count());
  }
  assert.equal(await python.textContent(), original);
  await buttons.nth(7).click();
  assert.equal(await active.locator("a").count(), 2);
  await page.emulateMedia({ media: "print" });
  assert.equal(await python.textContent(), original);
  assert.equal(await page.locator(controls).first().isVisible(), false);
  await page.emulateMedia({ media: "screen" });
  assert.equal(await active.getAttribute("data-view"), "plotting");
}

async function mobile(page) {
  const buttons = page.locator(controls);
  for (const width of [320, 375, 390, 430, 768]) {
    await page.setViewportSize({ width, height: 844 });
    for (let i = 0; i < 9; i++) {
      const button = buttons.nth(i);
      assert.ok((await button.boundingBox()).height >= 44);
      await button.tap();
      assert.equal(await button.getAttribute("aria-pressed"), "true");
      const result = page.locator(answer);
      assert.ok((await result.boundingBox()).y < (await page.locator(snippet).boundingBox()).y);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
  }
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
  try {
    for (const colorScheme of ["light", "dark"]) {
      const page = await browser.newPage({ colorScheme, hasTouch: true, reducedMotion: "reduce" });
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      await page.goto(home);
      await page.evaluate(() => document.fonts.ready);
      await typography(page, colorScheme);
      await desktop(page);
      await mobile(page);
      await page.goto("about:blank");
      await page.goto(home + "#programs");
      await page.waitForURL("**/programs/index.html");
      assert.equal(await page.locator("script[src*='gana-battery']").count(), 0);
      assert.deepEqual(errors, []);
      await page.close();
    }
    for (const javaScriptEnabled of [false, true]) {
      const page = await browser.newPage({ javaScriptEnabled });
      await page.route("**/gana-battery.js*", route => route.abort());
      await page.goto(home);
      assert.equal(await page.locator(controls).first().isVisible(), false);
      assert.match(await page.locator(answer).innerText(), /\$180/);
      assert.match(await page.locator(snippet).innerText(), /print\(p.obj\(\)\)/);
      assert.equal(await page.locator(".battery a:visible").count(), 11);
      await page.close();
    }
    console.log("Passed battery navigation, selection, layout, print and fallback checks.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
