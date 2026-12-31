// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const web = file => fs.readFileSync(path.join(__dirname, '../omlx_web', file), 'utf8');
const en = JSON.parse(web('i18n/en.json'));
const app = vm.runInNewContext(web('static/js/dashboard.js') + '\n dashboard;', {
    localStorage: { getItem: () => null }, window: { t: key => en[key] ?? key }, console: { error() {} }, URL,
})();

const counts = (judged, accepted, blocks) => ({
    judged, accepted, blocks, rate: judged ? accepted / judged : null, in_a_row: blocks ? accepted / blocks : null });
const live = (corrected, plain, modules) => ({ organs: [], drafter: { rank: 8, tokens: 9, file: 'a', corrected, plain, modules } });

test('two modules: drafts in a row of 6 and a named row for each', () => {
    app.organsLive = live(counts(3900, 2314, 1650), counts(0, 0, 0),
        [{ name: 'uk', ...counts(1480, 814, 700) }, { name: 'other', ...counts(2420, 1500, 950) }]);
    assert.equal(app.cortexState().text, 'Working');
    assert.deepEqual([app.draftHead().text, app.draftHead().of, app.draftHead().slots], ['1.4', 'of 6', 6]);
    assert.deepEqual(Array.from(app.draftRows(), r => [r.name, r.rateText, r.countText]), [
        ['After Ukrainian words', '55.0%', '1,480 guesses · 38%'],
        ['After code, English and the rest', '62.0%', '2,420 guesses · 62%']]);
});

test('few drafts are marked, and drafts without a module get a row of their own', () => {
    app.organsLive = live(counts(96, 51, 47), counts(60, 33, 30), [{ name: null, ...counts(96, 51, 47) }]);
    assert.equal(app.cortexState().text, 'Few data yet');
    assert.equal(app.draftHead().text, '~1.1');
    assert.deepEqual(Array.from(app.draftRows(), r => r.name), ['All modules together', 'Without a module']);
});

test('an engine that counts neither blocks nor modules shows the share alone', () => {
    app.organsLive = live({ judged: 1000, accepted: 610, blocks: null, rate: 0.61, in_a_row: null }, counts(0, 0, null), []);
    assert.deepEqual([app.draftHead().text, app.draftHead().slots, app.draftRows().length], ['61.0%', 0, 1]);
});

test('an unknown module keeps the name its file gives', () => {
    app.organsLive = live(counts(300, 150, 100), counts(0, 0, 0), [{ name: 'verse', ...counts(300, 150, 100) }]);
    assert.equal(app.draftRows()[0].name, 'verse');
});

test('without figures the block says why', () => {
    app.organsLive = live(counts(0, 0, 0), counts(0, 0, 0), []);
    assert.equal(app.cortexState().text, 'Waiting for requests');
    app.organsLive = { organs: [], drafter: null };
    app.stats = { active_models: { models: [] } };
    assert.equal(app.cortexState().text, 'No model loaded');
    app.stats = { active_models: { models: [{ id: 'm' }] } };
    assert.equal(app.cortexState().text, 'No module');
    app.organsLive = null;
    app.organsFailed = true;
    assert.equal(app.cortexState().text, 'No connection');
});
