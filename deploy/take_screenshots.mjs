// Takes the three UI screenshots that changed in v3 (synthetic banner, "estimate only", staff key on the feedback form).
//
//   cd <a folder with playwright installed>   (npm i playwright; uses the system Microsoft Edge, no browser download)
//   OPD_STAFF_KEY=<the key whose sha256 is in .env> node <repo>/deploy/take_screenshots.mjs <output folder>
//
// Needs the stack running: `docker compose up -d --build` (web on :8080, api on :8000).
import { chromium } from 'playwright'
import fs from 'node:fs'

const OUT = process.argv[2]
const KEY = process.env.OPD_STAFF_KEY
const WEB = 'http://localhost:8080'
if (!OUT || !KEY) throw new Error('usage: OPD_STAFF_KEY=... node take_screenshots.mjs <output folder>')
fs.mkdirSync(OUT, { recursive: true })

const browser = await chromium.launch({ channel: 'msedge', headless: true })
const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1.5 })
const page = await context.newPage()
const shot = async (name) => {
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: true })
  console.log('saved', name)
}
const setNumber = async (labelText, value) => {
  await page.locator('label', { hasText: labelText }).locator('input').first().fill(String(value))
}

// 01: the user screen, API online, synthetic-data banner at the top
// Since v4 the app opens on a two-card chooser at "/"; the prediction screen these screenshots (and selectors) describe lives at "/user".
await page.goto(`${WEB}/user`)
await page.waitForSelector('.status-online', { timeout: 30000 })
await page.waitForSelector('.synthetic-banner')
await shot('01_frontend_landing')

// 02: prediction with the 80% range, "estimate only", and the drivers
await page.getByRole('button', { name: /Predict waiting time/ }).click()
await page.waitForSelector('.drivers-card')
await shot('02_prediction_range_and_drivers')

// 04: a high-queue prediction (95 patients, 3 doctors), the staff key typed (kept in memory only), and the real wait reported back
await setNumber('Patients ahead', 95)
await setNumber('Doctors on duty', 3)
await page.getByRole('button', { name: /Predict waiting time/ }).click()
await page.waitForSelector('.feedback-card')
await page.waitForTimeout(300)
await page.locator('.feedback-card input[type=number]').fill('150')
await page.locator('.feedback-card input[type=password]').fill(KEY)
await page.locator('.feedback-card button[type=submit]').click()
await page.waitForSelector('.feedback-note')
await shot('04_feedback_recorded')

await browser.close()
