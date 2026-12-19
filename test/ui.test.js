import { test } from 'node:test'
import assert from 'node:assert/strict'
import { JSDOM } from 'jsdom'
import { readFile } from 'node:fs/promises'
import { setTimeout as pause } from 'node:timers/promises'

const trains = [
  { number: '22436', name: 'Vande Bharat Express', from: 'New Delhi', to: 'Varanasi Jn', delay: 18 },
  { number: '12951', name: 'Mumbai Rajdhani', from: 'Mumbai Central', to: 'New Delhi', delay: 0 },
  { number: '12002', name: 'Shatabdi Express', from: 'New Delhi', to: 'Rani Kamlapati', delay: 7 },
]

const sampleStats = {
  avg: 14,
  late: 7,
  count: 10,
  percent: 70,
  date_range: { start: '2026-11-07', end: '2026-11-16' },
  arrivals: Array.from({ length: 10 }, (_, i) => ({
    date: '2026-11-' + String(16 - i).padStart(2, '0'),
    delay: i % 3 === 0 ? 0 : 18,
  })),
  stations: [
    { label: 'Prayagraj Jn', count: 10, late: 8, avg: 17.5, percent: 80 },
    { label: 'Varanasi Jn', count: 10, late: 7, avg: 14, percent: 70 },
  ],
  segments: [
    { label: 'New Delhi → Kanpur Central', count: 10, worsened: 7, avg: 10.2, percent: 70 },
    { label: 'Prayagraj Jn → Varanasi Jn', count: 10, worsened: 1, avg: -3.5, percent: 10 },
  ],
  days: [
    { label: 'Weekend', count: 3, late: 2, avg: 16, percent: 67 },
    { label: 'Weekday', count: 7, late: 5, avg: 13.1, percent: 71 },
  ],
  weekdays: [{ label: 'Saturday', count: 2, late: 2, avg: 20, percent: 100 }],
  hours: [{ label: 'Afternoon (12–18)', count: 20, late: 15, avg: 15.8, percent: 75 }],
}

const samplePrediction = {
  expected_delay_min: 15.4,
  late_probability: 82,
  risk_level: 'High',
  grounded_on_live: true,
  top_drivers: [{ feature: 'current_delay', label: 'Current running delay', value: 18, impact_min: 9.2 }],
  model_info: { regressor: 'LightGBM Regressor', mae_minutes: 8.55, roc_auc: 0.845 },
}

test('production UI renders summary badges, segment/ML tabs, saved trains and history replay', async () => {
  const html = await readFile(new URL('../dist/index.html', import.meta.url), 'utf8')
  const { window } = new JSDOM(html, { url: 'http://localhost/' })
  const { document, localStorage, MutationObserver } = window
  Object.assign(globalThis, { window, document, localStorage, MutationObserver })
  window.HTMLElement.prototype.scrollIntoView = window.scrollTo = () => {}
  window.HTMLDialogElement.prototype.showModal = function () {
    this.open = true
  }
  window.HTMLDialogElement.prototype.close = function () {
    this.open = false
  }
  globalThis.fetch = async (path, init) => {
    if (path === '/api/config') return Response.json({ demo: true, trains, metrics: {} })
    assert.equal(path, '/api/chat')
    const body = JSON.parse(init.body)
    const isWeekend = /weekend/i.test(body.message)
    const isRaj = body.selected === '12951'
    return Response.json({
      demo: true,
      train: isRaj ? trains[1] : trains[0],
      status: { state: 'Running', delay: isRaj ? 0 : 18, location: 'Kanpur Central', next: 'Prayagraj Jn' },
      stats: sampleStats,
      prediction: samplePrediction,
      intent: isWeekend ? 'time' : 'status',
      text: isWeekend
        ? 'Weekend departures averaged 16 min late at the destination.'
        : 'Currently running 18 min late near Kanpur Central.',
    })
  }

  const select = (s) => document.querySelector(s)
  const click = async (s) => {
    assert.ok(select(s), s)
    select(s).click()
    await pause(30)
  }

  await import('../dist' + select('script[type=module]').getAttribute('src'))
  for (let i = 0; i < 50 && !select('.home'); i++) await pause(10)
  assert.equal(document.querySelectorAll('.train-card').length, 3)

  await click('.save')
  await click('nav button:nth-child(2)')
  assert.equal(document.querySelectorAll('.train-card').length, 1)

  await click('.open-train')
  assert.match(select('.report').textContent, /18 min late/)
  assert.match(select('.stats').textContent, /7 of 10/)
  assert.match(select('.stats').textContent, /Prayagraj Jn/)
  assert.match(select('.stats').textContent, /New Delhi → Kanpur Central/)
  assert.match(select('.stats').textContent, /ML forecast/)
  assert.equal(document.querySelectorAll('.columns>div').length, 10)

  await click('.tabs button:nth-child(2)')
  assert.match(select('.bars').textContent, /New Delhi → Kanpur Central/)
  await click('.tabs button:nth-child(3)')
  assert.match(select('.bars').textContent, /Prayagraj/)
  await click('.tabs button:nth-child(5)')
  assert.match(select('.ml-panel').textContent, /LightGBM Regressor/)

  const field = select('.composer input')
  Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set.call(
    field,
    'What about weekends?',
  )
  field.dispatchEvent(new window.Event('input', { bubbles: true }))
  await pause(20)
  await click('.send')
  assert.match(select('.turn:last-of-type').textContent, /Weekend/)

  await click('nav button:last-child')
  assert.equal(document.querySelectorAll('.history button').length, 2)
  await click('.history button')
  assert.match(select('.report').textContent, /Weekend/)

  await click('.chat-title .link')
  await click('.prompts button:nth-child(2)')
  await click('dialog .train-list button:nth-child(2)')
  assert.match(select('.report').textContent, /Mumbai Rajdhani/)
  window.close()
})
