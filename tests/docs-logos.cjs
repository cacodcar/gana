// Without theme initialization the homepage keeps its light background.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
  try {
    const page = await browser.newPage({ javaScriptEnabled: false, colorScheme: 'dark' });
    await page.goto('http://127.0.0.1:8765/index.html');
    const logo = page.locator('.g-energia img:visible');
    assert.equal(await logo.count(), 1, 'Show one Energia logo without JavaScript');
    assert.equal(await page.getByRole('link', { name: 'Energia', exact: true }).count(), 1);
    assert.ok(await logo.evaluate(img => img.complete && img.naturalWidth > 0));
    assert.ok((await logo.getAttribute('src')).endsWith('energia-logo-light.png'));
  } finally {
    await browser.close();
  }
})();
