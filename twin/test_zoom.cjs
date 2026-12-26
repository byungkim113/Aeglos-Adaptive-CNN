// Offline browser check for the archived, curated demo. Requires Playwright and Chrome.
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");
const path = require("node:path");

(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:900},offline:true});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(pathToFileURL(path.resolve(__dirname, "../docs/zoom.html")).href);
    assert.equal(await page.locator("#table tr").count(), 6);
    assert.equal(await page.locator("#traffic").count(), 1);
    await page.click("#traffic");
    for (const m of ["released","candidate"]) {
      await page.selectOption("#model",m);
      for (const rate of ["250","800","900","950","bursts","busy"]) {
        await page.selectOption("#rate",rate);
        assert.equal(await page.locator("#table tr").count(),6);
        const text = await page.innerText("#route");
        if (rate==="250") assert.match(text, /mirror/i);
        if (rate==="800") assert.match(text, /layer 6/i);
        if (rate==="950") assert.match(text, /layer [34]/i);
        const current = await page.innerText("#verdict");
        const active = await page.locator("tr.active td").nth(1).innerText();
        assert.equal(current.toLowerCase(),active.toLowerCase());
      }
    }
    assert.equal(await page.locator("#strip button").count(),20);
    await page.locator("#strip button").nth(7).click();
    assert.match(await page.innerText("#route"),/layer [34]/i);
    await page.click("#changed");
    assert.match(await page.innerText("#route"),/layer [346]/i);
    await page.locator("#strip button").first().click();
    await page.setViewportSize({width:375,height:812});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), true);
    await page.setViewportSize({width:1280,height:900});
    await page.selectOption("#rate","950");
    await page.screenshot({path:"build/zoom-traffic.png",fullPage:true});
    await page.click("#individual");
    assert.equal(await page.locator("#center").evaluate(img => img.naturalWidth), 32);
    assert.equal(await page.locator("#enlarged").evaluate(img => img.naturalWidth), 32);
    assert.match(await page.innerText("#verdict"), /horse/i);
    await page.selectOption("#policy", "normal");
    assert.match(await page.innerText("#verdict"), /dog/i);
    assert.equal(await page.isDisabled("#changed"), true);
    await page.selectOption("#policy", "selective");
    await page.click("#changed");
    assert.match(await page.innerText("#verdict"), /cat/i);
    await page.click("#prev");
    assert.match(await page.innerText("#verdict"), /horse/i);
    for (const model of ["candidate", "released"]) {
      await page.selectOption("#model", model);
      for (const policy of ["normal", "selective", "always"]) {
        await page.selectOption("#policy", policy);
        for (let i = 0; i < 20; i++) {
          const decision = await page.innerText("#verdict");
          const cell = await page.locator("tr.active td").nth(1).innerText();
          assert.equal(decision.toLowerCase(), cell.toLowerCase());
          await page.click("#next");
        }
      }
    }
    for (const width of [1280, 768, 375]) {
      await page.setViewportSize({width, height:812});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    }
    assert.deepEqual(errors, []);
    console.log("PASS: 120 photo decisions, 12 traffic scenarios, examples and three viewport widths");
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e); process.exitCode = 1;});
