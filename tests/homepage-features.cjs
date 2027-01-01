// Keep the feature list readable as one sentence and the example together.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function checkFlow(page) {
  // The map above the section resizes asynchronously after viewport changes.
  await page.waitForFunction(() => {
    const frame = document.querySelector(".g-map iframe");
    const main = frame?.contentDocument?.querySelector("main");
    return main && !frame.hidden && Number(frame.height) === Math.ceil(main.getBoundingClientRect().height);
  });
  const section = page.locator(".g-intro");
  const heading = section.getByRole("heading", { name: "Write models that are" });
  const choices = section.locator(".battery-controls button");
  const question = section.locator(".battery-question");
  const positions = () => choices.evaluateAll(buttons =>
    buttons.map(button => [button.offsetLeft, button.offsetTop]));
  const original = await positions();
  const first = await choices.first().boundingBox();
  const title = await heading.boundingBox();
  assert.ok(first.y >= title.y + title.height - 1);
  assert.ok(first.y - title.y - title.height < 24, "The heading leads straight into the choices");
  const last = await choices.last().boundingBox();
  assert.ok((await question.boundingBox()).y >= last.y + last.height);
  assert.match(await question.innerText(), /^Can renting batteries cut the factory/);

  for (const button of await choices.all()) {
    await button.click();
    assert.deepEqual(await positions(), original, "Selecting a feature must not move the list");
    const explanation = section.locator(".battery-explanation:visible");
    const code = section.locator("pre:visible");
    assert.equal(await code.getAttribute("aria-label"), (await button.textContent()) + " Python");
    const intro = await explanation.boundingBox();
    const gap = (await code.boundingBox()).y - intro.y - intro.height;
    assert.ok(gap >= 0 && gap < 100, "Keep the explanation next to the matching code");
  }
  assert.match(await section.locator(".battery-explanation:visible").innerText(), /redundant constraints/);
  assert.ok(await section.evaluate(el => el.scrollWidth <= el.clientWidth));
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
  try {
    for (const colorScheme of ["light", "dark"]) {
      const page = await browser.newPage({ colorScheme, viewport: { width: 1280, height: 900 } });
      page.setDefaultTimeout(7500);
      await page.route("https://**", route => route.abort());
      await page.goto("http://127.0.0.1:8765/index.html");
      await page.evaluate(() => document.fonts.ready);
      const theta = page.locator('dt a[href$="#gana.sets.theta.T"]');
      assert.equal(await theta.textContent(), "ParameTric Variable");
      assert.equal(await theta.locator("b").textContent(), "T");
      await checkFlow(page);
      await page.locator('[data-key="multiscale"]').hover();
      await page.locator('[data-key="multiscale"].preview').waitFor();
      assert.match(await page.locator(".battery-explanation:visible").innerText(), /every two hours/);

      for (const width of [390, 320]) {
        await page.setViewportSize({ width, height: 844 });
        await checkFlow(page);
        const choices = page.locator(".battery-controls button");
        const columns = await choices.evaluateAll(buttons =>
          new Set(buttons.map(button => button.offsetLeft)).size);
        assert.equal(columns, 2);
        await choices.first().press("ArrowDown");
        assert.equal(await page.locator(":focus").textContent(), "Multiparametric");
        await page.keyboard.press("ArrowRight");
        assert.equal(await page.locator(":focus").textContent(), "Symbolic");
        await page.keyboard.press("Escape");
      }
      await page.addStyleTag({ content: "html { font-size: 150% !important; }" });
      await checkFlow(page);
      await page.close();
    }
    console.log("Passed feature order, mobile grouping, enlarged text and inline T checks.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
