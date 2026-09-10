/** Capture the project's real HTML viewer; requires Playwright and Google Chrome.
 * First generate workspace/readme_preview/{case9,case5}.html as documented.
 * No external pages or generated imagery are used.
 */
const { chromium } = require('playwright');
const { mkdir, readFile, writeFile } = require('node:fs/promises');
const { createHash } = require('node:crypto');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const root = path.resolve(__dirname, '..');

(async () => {
  const assets = path.join(root, 'docs/assets');
  await mkdir(assets, { recursive: true });
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const provenance = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1.5 });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    for (const name of ['case9', 'case5']) {
      const input = path.join(root, `workspace/readme_preview/${name}.html`);
      const html = await readFile(input);
      await page.goto(pathToFileURL(input).href);
      await page.waitForFunction(() => document.querySelector('#dimension').textContent !== '');
      await page.locator('#frameSlider').evaluate(el => {
        el.value = el.max;
        el.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      await page.screenshot({ path: path.join(assets, `${name}-viewer.png`), fullPage: true });
      const metadata = await page.evaluate(() => {
        const data = JSON.parse(document.querySelector('#payload').textContent);
        return { title: data.title, source: data.source, field: data.field,
          frames: data.frames.length, time: data.frames[data.frames.length - 1].time,
          readout: document.querySelector('#readout').textContent };
      });
      metadata.source = path.relative(root, metadata.source);
      provenance.push({ image: `docs/assets/${name}-viewer.png`,
        html: path.relative(root, input), html_sha256: createHash('sha256').update(html).digest('hex'),
        ...metadata });
      if (name === 'case9') {
        await page.locator('#edges').check();
        await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
        await page.screenshot({ path: path.join(assets, 'case9-mesh.png'), fullPage: true });
        provenance.push({ ...provenance[provenance.length - 1], image: 'docs/assets/case9-mesh.png', mesh_edges: true });
      }
    }
    if (errors.length) throw new Error(errors.join('\n'));
    await writeFile(path.join(root, 'docs/results/viewer_screenshots.json'), JSON.stringify(provenance, null, 2) + '\n');
    console.log('Saved three real viewer screenshots; no page errors.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });
