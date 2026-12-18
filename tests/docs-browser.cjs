// Gana has direct mobile navigation. The other packages retain their shared sidebar.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, colorScheme: 'dark' });
    const base = 'http://127.0.0.1:8765/';
    await page.goto(base + 'index.html');
    const theme = () => page.locator('html').getAttribute('data-theme');
    const select = async mode => {
      await page.locator('.theme-switch-button').click();
      await page.locator(`.theme-change-button[data-mode="${mode}"]`).click();
    };
    const checkEnergia = async mode => {
      assert.equal(await page.locator('.family-nav').count(), 0);
      const heading = page.getByRole('heading', { name: 'Gana Makes a Mean Backend:', exact: true });
      assert.equal(await heading.isVisible(), true);
      const link = page.getByRole('link', { name: 'Energia', exact: true });
      assert.equal(await link.getAttribute('href'), 'https://energiapy.readthedocs.io/en/latest/');
      const logo = link.locator('img:visible');
      assert.equal(await logo.count(), 1);
      assert.equal(await logo.evaluate(img => img.complete && img.naturalWidth > 0), true);
      assert.ok((await logo.getAttribute('src')).endsWith(`energia-logo-${mode}.png`));
    };
    assert.equal(await theme(), 'dark');
    await checkEnergia('dark');
    await select('light');
    assert.equal(await theme(), 'light');
    await page.reload();
    assert.equal(await theme(), 'light');
    await checkEnergia('light');
    await select('dark');
    assert.equal(await theme(), 'dark');
    await select('auto');
    await page.emulateMedia({ colorScheme: 'light' });
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
    await page.emulateMedia({ colorScheme: 'dark' });
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
    // Native keyboard activation must work for the appearance menu too.
    await page.locator('.theme-switch-button').focus();
    await page.keyboard.press('Enter');
    assert.equal(await page.locator('.theme-change-button[data-mode="auto"]').isVisible(), true);
    await page.keyboard.press('Escape');
    const header = page.locator('.g-bar');
    const search = header.getByRole('button', { name: 'Search' });
    assert.equal(await search.isVisible(), true);
    for (const width of [390, 768]) {
      await page.setViewportSize({ width, height: 844 });
      await page.goto(base + 'index.html');
      await checkEnergia('dark');
      await page.goto(base + 'tutorials/installation.html');
      for (const [name, path] of [
        ['How To', 'how-to/index.html'],
        ['Programs', 'programs/index.html'],
        ['API', 'api.html'],
      ]) {
        assert.equal(await page.locator('.primary-toggle').count(), 0);
        assert.equal(await page.locator('#pst-primary-sidebar').isVisible(), false);
        const link = header.getByRole('link', { name, exact: true });
        assert.equal(await link.isVisible(), true);
        await link.press('Enter');
        await page.waitForURL(base + path);
        assert.equal(await page.locator('.family-nav, .g-energia').count(), 0);
      }
      assert.equal(await search.isVisible(), true);
      await search.press('Enter');
      const field = page.locator('input[name="q"]:visible');
      await field.fill('Symbolic Programs');
      await field.press('Enter');
      await page.waitForURL(base + 'search.html?q=*');
      const guide = page.locator('#search-results a[href*="tutorials/symbolic-parameters.html"]').first();
      await guide.click();
      await page.waitForURL(base + 'tutorials/symbolic-parameters.html*');
    }
    console.log('Passed appearance, persistence, keyboard, direct mobile navigation, Energia link and search.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
