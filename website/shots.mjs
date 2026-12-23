import { chromium } from '@playwright/test'
const out = process.argv[2]
const pages = [['home', '#/'], ['arena', '#/arena'], ['results', '#/results'], ['failures', '#/failures'], ['research', '#/research']]
const b = await chromium.launch()
const errors = []
for (const [w, h, tag] of [[1440, 900, 'desktop'], [390, 844, 'mobile']]) {
  const p = await b.newPage({ viewport: { width: w, height: h } })
  p.on('console', (m) => { if (m.type() === 'error') errors.push(`${tag}: ${m.text()}`) })
  p.on('pageerror', (e) => errors.push(`${tag}: ${e.message}`))
  for (const [name, hash] of pages) {
    await p.goto(`http://localhost:4173/LunarLander/${hash}`)
    await p.waitForTimeout(name === 'home' ? 4500 : 2500)
    await p.screenshot({ path: `${out}/${name}-${tag}.png`, fullPage: name !== 'home' })
    const overflow = await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
    if (overflow) errors.push(`${tag}/${name}: horizontal overflow ${await p.evaluate(() => document.documentElement.scrollWidth)}`)
  }
}
await b.close()
console.log(errors.length ? errors.join('\n') : 'no console errors, no horizontal overflow')
