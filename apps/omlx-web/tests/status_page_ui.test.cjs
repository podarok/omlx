// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const web = file => fs.readFileSync(path.join(__dirname, '../omlx_web', file), 'utf8');
const make = lang => {
    const texts = JSON.parse(web(`i18n/${lang}.json`));
    const window = { t: key => texts[key] ?? key, asked: [] };
    window.confirm = text => { window.asked.push(text); return window.answer; };
    const app = vm.runInNewContext(web('static/js/dashboard.js') + '\n dashboard;', {
        localStorage: { getItem: () => null }, window, document: { documentElement: { lang } }, console: { error() {} }, URL })();
    return { app, window };
};
const GB = 1024 ** 3;

test('figures follow the language of the page', () => {
    const { app: en } = make('en'), { app: uk } = make('uk');
    assert.deepEqual([en.formatSizeBytes(21.9 * GB), en.formatTokenCount(1500), en.formatDurationShort(125)], ['21.9 GB', '1.5k', '2m 5s']);
    assert.deepEqual([uk.formatSizeBytes(21.9 * GB), uk.formatTokenCount(1500), uk.formatDurationShort(125)], ['21,9 ГБ', '1,5 тис.', '2 хв 5 с']);
    assert.equal(uk.modelSizeLabel({ is_loading: true, estimated_size_formatted: '24.92GB' }), '24,9 ГБ');
});

test('memory is judged against the soft and the hard limit', () => {
    const { app } = make('en');
    const at = current => {
        app.stats.active_models = { models: [], memory_pressure: { enabled: true, current_bytes: current * GB, soft_bytes: 25 * GB, hard_bytes: 27 * GB } };
        return app.memoryState();
    };
    assert.deepEqual([at(20).tone, at(26).tone, at(27).tone], ['ok', 'warn', 'bad']);
    assert.equal(at(20).note, '5.0 GB left to the soft limit');
    app.stats.active_models.memory_pressure.enabled = false;
    assert.equal(app.memoryState(), null);
});

test('a speed gets a word only where one is known to fit', () => {
    const { app } = make('en');
    const word = v => { app.statsScope = 'session'; app.stats.avg_generation_tps = v; return app.servingSpeed().state?.text ?? null; };
    assert.deepEqual([word(0), word(14), word(41.5), word(55)], [null, 'GPU busy', null, 'Normal']);
});

test('reading a prompt and waiting for memory are told apart', () => {
    const { app } = make('en');
    const values = () => Array.from(app.readingRows(), r => r.value);
    app.stats.avg_prefill_tps = 150.3;
    assert.deepEqual(values(), ['—', '—', '—']);
    app.organsLive = { first_token: { read_tps: 432.6, memory_wait_seconds: 5.03, memory_wait_share: 0.54 },
        experts: { load_ms_a_cycle: 11.96, load_share: 0.14, hit_rate: 0.982 } };
    assert.deepEqual(values(), ['433 tok/s', '5.0s', '12.0 ms']);
    assert.match(app.readingRows()[1].note, /54%/);
    assert.match(app.readingRows()[2].note, /14%.*98\.2%/);
    app.organsLive = { first_token: null };
    assert.deepEqual(values(), ['150 tok/s']);
});

test('each request has a row,and an uncounted prompt has no share', () => {
    const { app } = make('en');
    const rows = app.requestRows({
        prefilling: [{ request_id: 'a', processed: 30, total: 120, speed: 310, elapsed: 5, eta: 9 }, { request_id: 'b', processed: 0, total: 0, elapsed: 2 }],
        generating: [{ request_id: 'c', generated_tokens: 812, tokens_per_second: 31.4, elapsed_seconds: 26 }],
        waiting: [{ request_id: 'd', queue_position: 1, elapsed_seconds: 12, prompt_tokens: 0 }] });
    assert.deepEqual(Array.from(rows, r => r.id), ['a', 'b', 'c', 'd']);
    assert.equal(rows[0].title, 'Reads the prompt · 25%');
    assert.deepEqual([rows[1].title, rows[1].share], ['Reads the prompt', null]);
    assert.equal(rows[2].title, 'Writes the answer · 31.4 tok/s');
});

test('no answer for five seconds is shown as no connection', () => {
    const { app } = make('en');
    app.statsAge = 4;
    assert.equal(app.serverState().text, 'Running');
    app.statsAge = 5;
    assert.equal(app.serverState().text, 'No connection');
});

test('unloading a model and stopping a request ask first', () => {
    const { app, window } = make('en'), done = [];
    app.unloadModel = id => done.push(id);
    app.abortRequest = (id, request) => done.push(request);
    window.answer = false;
    app.askUnloadModel('m'); app.askAbortRequest('m', 'r');
    assert.deepEqual([done.length, window.asked.length], [0, 2]);
    window.answer = true;
    app.askUnloadModel('m'); app.askAbortRequest('m', 'r');
    assert.deepEqual(done, ['m', 'r']);
});
