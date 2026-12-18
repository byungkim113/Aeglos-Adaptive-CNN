// Run with Playwright and Chrome after generating the default showcase.
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch({channel:'chrome', headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:900}, offline:true});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(pathToFileURL('build/showcase.html').href);
    assert.equal(await page.locator('.path').count(), 3);
    assert.equal(await page.locator('#photo').evaluate(img => img.naturalWidth), 32);
    assert.match(await page.innerText('#count'), /\/ 64$/);
    await page.screenshot({path:'build/showcase-preview.png',fullPage:true});
    const first = await page.innerText('#filename');
    await page.click('#next');
    assert.notEqual(await page.innerText('#filename'), first);
    await page.keyboard.press('ArrowLeft');
    assert.equal(await page.innerText('#filename'), first);
    await page.selectOption('#filter','2');
    assert.match(await page.innerText('#count'), /1 \/ 16$/);
    await page.getByRole('button',{name:'CIFAR-10'}).click();
    assert.match(await page.innerText('#takeaway'), /3,662/);
    await page.setViewportSize({width:375,height:812});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({path:'build/showcase-mobile.png',fullPage:true});
    assert.deepEqual(errors,[]);
    console.log('PASS: offline photos, keyboard, filters, benchmark switch and mobile width');
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
