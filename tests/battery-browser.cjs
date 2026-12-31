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

const features = {
  multiscale: "Multiscale", variables: "Mixed Integer", multiparametric: "Multiparametric",
  "symbolic-parameters": "Symbolic", reoptimization: "Mutable", reduction: "Reduced"
};

async function sharedNote(page) {
  const note = page.locator(".g-native-note");
  assert.equal(await note.count(), 1);
  assert.equal((await note.innerText()).replace(/\s+/g, " ").trim(),
    "The set notation, LaTeX equations and interactive visualizations throughout this page are generated natively by Gana.");
  const panel = await page.locator(".battery").boundingBox();
  const box = await note.boundingBox();
  assert.ok(box.y >= panel.y + panel.height - 1);
  assert.ok(Math.abs(box.x - panel.x) <= 1 && Math.abs(box.width - panel.width) <= 2);
  assert.equal(await note.evaluate(el => getComputedStyle(el).fontStyle), "italic");
  assert.equal(await note.locator("a").count(), 3);
}

async function desktop(page) {
  const buttons = page.locator(controls);
  const active = page.locator(answer);
  const python = page.locator(snippet);
  const original = await python.textContent();
  const status = page.locator(".battery [role=status]");
  const pick = key => buttons.and(page.locator('[data-key="'+key+'"]'));
  assert.deepEqual(await buttons.allInnerTexts(), Object.values(features));
  // A real pointer stays at the same coordinate between preview and click.
  const mixed = pick("variables");
  await mixed.scrollIntoViewIfNeeded();
  const box = await mixed.boundingBox();
  const xy = [box.x + 30, box.y + 22];
  await page.mouse.move(...xy);
  await mixed.and(page.locator(".preview")).waitFor();
  assert.equal((await mixed.boundingBox()).y, box.y);
  await page.mouse.click(...xy);
  assert.equal(await mixed.getAttribute("aria-pressed"), "true");
  await buttons.first().click();
  await pick("reoptimization").hover();
  const preview = page.locator('.battery-preview-guide[href="tutorials/reoptimization.html"]');
  await preview.waitFor();
  assert.equal(await active.locator("a").getAttribute("href"), "tutorials/multiscale.html");
  assert.equal(await status.textContent(), "Multiscale selected");
  assert.equal(await buttons.first().getAttribute("aria-pressed"), "true");
  await preview.hover();
  assert.match(await python.textContent(), /_=100/);
  await page.mouse.move(0, 0);
  assert.equal(await python.textContent(), original);

  await buttons.first().focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Tab");
  assert.equal(await page.locator(":focus").getAttribute("href"), "tutorials/variables.html");
  await page.keyboard.press("Escape");
  assert.equal(await python.textContent(), original);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  assert.match(await status.textContent(), /Mixed Integer/);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Space");
  assert.match(await status.textContent(), /Multiparametric/);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Escape");
  assert.equal(await pick("multiparametric").getAttribute("aria-pressed"), "true");

  const top = () => python.evaluate(el => el.getBoundingClientRect().top + scrollY);
  const initial = await top();
  const toggle = page.locator(".battery-toggle:visible");
  const output = page.locator(".battery-output:visible");
  for (const key of Object.keys(features)) {
    await pick(key).click();
    assert.equal(await active.count(), 1);
    assert.equal(await python.count(), 1);
    assert.equal(await top(), initial);
    assert.equal(await python.innerText(), await python.textContent());
    assert.ok(await python.locator(".battery-focus").count());
    assert.equal(await active.locator("a").getAttribute("href"), "tutorials/"+key+".html");
    assert.equal(await output.count(), 0);
    await sharedNote(page);
    await toggle.click();
    assert.equal(await toggle.getAttribute("aria-expanded"), "true");
    assert.equal(await output.getAttribute("data-view"), key);
    assert.match(await output.innerText(), /\$(620|465|560)/);
    assert.ok(await output.locator("math, mjx-container").count());
    await sharedNote(page);
  }
  await toggle.click();
  assert.equal(await output.count(), 0);
  await page.emulateMedia({ media: "print" });
  assert.equal(await python.textContent(), original);
  assert.equal(await buttons.first().isVisible(), false);
  await sharedNote(page);
  await page.emulateMedia({ media: "screen" });
  assert.equal(await pick("reduction").getAttribute("aria-pressed"), "true");
}

async function mobile(page) {
  const buttons = page.locator(controls);
  for (const width of [320, 375, 390, 430, 768]) {
    await page.setViewportSize({ width, height: 844 });
    for (const button of await buttons.all()) {
      assert.ok((await button.boundingBox()).height >= 44);
      await button.tap();
      assert.equal(await button.getAttribute("aria-pressed"), "true");
      const result = page.locator(answer);
      assert.ok((await result.boundingBox()).y < (await page.locator(snippet).boundingBox()).y);
      await page.locator(".battery-toggle:visible").tap();
      await sharedNote(page);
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
      assert.match(await page.locator(".battery-output:visible").innerText(), /\$180/);
      assert.match(await page.locator(snippet).innerText(), /p\.flow\.show\(\)/);
      const hrefs = await page.locator(".g-intro a:visible").evaluateAll(links => links.map(a => a.getAttribute("href").split("#")[0]));
      for (const guide of [...Object.keys(features), "plotting", "interactive", "display", "solver", "export"]) {
        assert.ok(hrefs.includes("tutorials/"+guide+".html"), guide);
      }
      await sharedNote(page);
      await page.close();
    }
    console.log("Passed battery navigation, selection, layout, print and fallback checks.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
