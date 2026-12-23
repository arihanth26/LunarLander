import { chromium } from '@playwright/test'
const base = 'https://arihanth26.github.io/LunarLander/'
const b = await chromium.launch()
const issues = []
for (const [w, h] of [[1440, 900], [390, 844]]) {
  const p = await b.newPage({ viewport: { width: w, height: h } })
  p.on('pageerror', (e) => issues.push(`${w}: ${e.message}`))
  p.on('console', (m) => { if (m.type() === 'error') issues.push(`${w}: ${m.text()}`) })
  for (const hash of ['#/', '#/arena', '#/results', '#/failures', '#/research', '#/about']) {
    await p.goto(base + hash, { waitUntil: 'networkidle' })
    await p.waitForTimeout(1500)
    const txt = await p.evaluate(() => document.body.innerText)
    if (/failed to load|Loading/.test(txt)) issues.push(`${w} ${hash}: still loading or failed`)
    if (await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)) issues.push(`${w} ${hash}: overflow`)
  }
  if (w === 1440) {
    await p.goto(base, { waitUntil: 'networkidle' })
    const ok = await p.evaluate(async () => { const v = document.querySelector('video'); return v ? (await fetch(v.src, { method: 'HEAD' })).status : 0 })
    console.log('video HTTP', ok)
    await p.waitForTimeout(3000)
    await p.screenshot({ path: '../assets/images/screens/live-home.png' })
  }
}
await b.close()
console.log(issues.length ? issues.join('\n') : 'live site: all 6 pages render with data, no errors, no overflow (desktop + mobile)')
