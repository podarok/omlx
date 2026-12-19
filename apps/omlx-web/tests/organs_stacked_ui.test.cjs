// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const source = fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8');
const en = JSON.parse(fs.readFileSync(path.join(__dirname, '../omlx_web/i18n/en.json'), 'utf8'));
const app = vm.runInNewContext(source + '\n dashboard;', {
    localStorage: { getItem: () => null }, window: { t: key => en[key] ?? key }, console: { error() {} }, URL,
})();

test('each stacked organ shows its own fire share, gate colour and requests', () => {
    const o1 = { run: 'o1', mode: 'apply', positions_seen: 1000, positions_fired: 30, fire_rate: 0.03, requests_with_fire: 3 };
    const o2 = { run: 'o2', mode: 'apply', positions_seen: 1000, positions_fired: 5, fire_rate: 0.005, requests_with_fire: 1 };
    assert.equal(app.organRowText(o1), '3.00% of positions · 3 requests with its fire');
    assert.equal(app.organRowClass(o1), 'text-red-600');
    assert.equal(app.organRowText(o2), '0.50% of positions · 1 requests with its fire');
    assert.equal(app.organRowClass(o2), 'text-green-700');
    assert.equal(app.organRowRaw(o2), '5 / ' + (1000).toLocaleString() + ' · gate ≤ 2%');
});

test('an organ with no positions since Clear shows a dash, grey', () => {
    const o = { run: 'o1', mode: 'apply', positions_seen: 0, positions_fired: 0, fire_rate: null, requests_with_fire: 0 };
    assert.equal(app.organRowText(o), '— of positions · 0 requests with its fire');
    assert.equal(app.organRowClass(o), 'text-neutral-500');
});

test('the headline share still reads the totals', () => {
    app.organsLive = { positions_seen: 200, positions_fired: 3, organs: [] };
    assert.equal(app.organFirePctText(), '1.50%');
});
