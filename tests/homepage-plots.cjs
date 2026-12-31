// Check the actual rasterized exports as well as the surrounding Sphinx styles.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function checkPixels(image) {
  const pixels = await image.evaluate(async img => {
    img.loading = "eager";
    await img.decode();
    const canvas = document.createElement("canvas");
    const w = canvas.width = img.naturalWidth;
    const h = canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);
    // Count pixels containing ink in a rectangle, including antialiased lines.
    function ink(x, y, width, height, color) {
      const {data} = ctx.getImageData(x * w, y * h, width * w, height * h);
      let count = 0;
      for (let i = 0; i < data.length; i += 4) {
        if (!data[i + 3]) continue;
        if (color === "blue" && data[i + 2] <= data[i + 1]) continue;
        if (color === "green" && data[i + 1] <= data[i + 2]) continue;
        count++;
      }
      return count / (data.length / 4);
    }
    const samples = {margin: ink(0, 0, .02, .02), chart: ink(.1, .1, .8, .7)};
    if (img.src.endsWith("hydrogen_regions.svg")) {
      samples.solar = ink(.25, .25, .1, .1, "blue");
      samples.wind = ink(.7, .25, .1, .1, "green");
      samples.infeasible = ink(.5, .73, .1, .1);
    }
    return samples;
  });
  const name = await image.getAttribute("alt");
  assert.equal(pixels.margin, 0, name);
  assert.ok(pixels.chart > 0 && pixels.chart < .5, name);
  if ("solar" in pixels) {
    assert.ok(pixels.solar > .05 && pixels.solar < .95, "Solar stripes");
    assert.ok(pixels.wind > .05 && pixels.wind < .95, "Solar and wind dots");
    assert.equal(pixels.infeasible, 0, "Leave the water shortage area clear");
  }
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
  try {
    const page = await browser.newPage({colorScheme: "light"});
    await page.route("https://**", route => route.abort());
    await page.goto("http://127.0.0.1:8765/index.html");
    const frame = page.frameLocator(".g-map iframe");
    const map = frame.locator(".graph img");
    await map.waitFor();
    const plots = [map, page.locator(".g-map img"), page.locator(".g-backend figure img"),
      ...await page.locator("#case-studies img").all()];
    for (const image of plots) await checkPixels(image);
    for (const el of [...plots, page.locator(".g-map"), frame.locator("body")]) {
      assert.equal(await el.evaluate(node => getComputedStyle(node).backgroundColor), "rgba(0, 0, 0, 0)");
    }
    const filter = img => img.evaluate(el => getComputedStyle(el).filter);
    await frame.locator("input").first().fill("350");
    for (const mode of ["dark", "light", "auto"]) {
      if (mode === "auto") await page.emulateMedia({colorScheme: "dark"});
      await page.locator(".theme-switch-button").click();
      await page.locator(`.theme-change-button[data-mode="${mode}"]`).click();
      const scheme = mode === "auto" ? "dark" : mode;
      assert.equal(await frame.locator("html").evaluate(el => getComputedStyle(el).colorScheme), scheme);
      const expected = await filter(map);
      assert.equal(expected === "none", scheme === "light");
      for (const image of plots) assert.equal(await filter(image), expected);
      assert.equal(await frame.locator("input").first().inputValue(), "350");
    }
    await page.emulateMedia({media: "print"});
    assert.ok(await page.locator(".g-map img").isVisible());
    for (const image of plots.slice(1)) assert.equal(await filter(image), "none");
    console.log("Passed transparent plots, hydrogen patterns, theme changes and print.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
