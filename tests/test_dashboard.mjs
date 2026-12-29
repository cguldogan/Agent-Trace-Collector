import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DASHBOARD_PATH = path.join(ROOT, 'src', 'dashboard.html');
const CHANGELOG_PATH = path.join(ROOT, 'src', 'changelog.json');
const DOCS_HTML_PATH = path.join(ROOT, 'docs', 'index.html');
const CARGO_TOML_PATH = path.join(ROOT, 'rust', 'Cargo.toml');

const DASHBOARD_HTML = fs.readFileSync(DASHBOARD_PATH, 'utf8');
const SCRIPT_MATCHES = [...DASHBOARD_HTML.matchAll(/<script>([\s\S]*?)<\/script>/g)];

test('changelog.json is valid and in sync with Cargo.toml and docs/index.html', () => {
  const changelog = JSON.parse(fs.readFileSync(CHANGELOG_PATH, 'utf8'));
  assert.equal(typeof changelog.version, 'string');
  assert.match(changelog.version, /^\d+\.\d+\.\d+$/);
  assert.match(changelog.released_at, /^\d{4}-\d{2}-\d{2}$/);
  assert.ok(Array.isArray(changelog.releases) && changelog.releases.length > 0);
  assert.equal(changelog.releases[0].version, changelog.version);
  assert.equal(changelog.releases[0].date, changelog.released_at);

  const cargoToml = fs.readFileSync(CARGO_TOML_PATH, 'utf8');
  const cargoVerMatch = cargoToml.match(/\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"/m);
  assert.ok(cargoVerMatch, 'workspace.package.version must be set in rust/Cargo.toml');
  assert.equal(cargoVerMatch[1], changelog.version, 'rust/Cargo.toml version must match changelog.json');

  const docsHtml = fs.readFileSync(DOCS_HTML_PATH, 'utf8');
  assert.ok(
    docsHtml.includes(`Agent Trace Collector v${changelog.version}`),
    `docs/index.html og:title must include v${changelog.version}`,
  );
  assert.ok(
    docsHtml.includes(`v${changelog.version}`),
    `docs/index.html must mention v${changelog.version}`,
  );
});

test('dashboard.html has single <script> tag, favicons, and valid JS syntax', () => {
  assert.equal(SCRIPT_MATCHES.length, 1, 'dashboard.html must contain exactly one <script> block');
  for (const marker of [
    'href="/favicon.svg"',
    'href="/favicon.ico"',
    'href="/apple-touch-icon.png"',
    'id="dFormatAllBtn"',
    'toggleTurnFormat(',
    'toggleFormatAllTurns()',
    'renderFormattedTurnInnerHtml(',
    'renderFormattedToolCall(',
    'renderFormattedToolResult(',
    '.tech-hit-mark',
    '.tech-hit-mark.is-current',
    'drawer-tech-lens-btn',
    'onDrawerTechPinClick',
    'id="tab-external"',
    'EXTERNAL · ISOLATED',
    'id="extImportBackdrop"',
    'id="extDrawerBackdrop"',
    'id="extExportBackdrop"',
    'id="exBlendDetails"',
    'id="exExcludeInfraErrors"',
    'id="exExcludeRepetitionLoops"',
    'id="exReasoningFidelity"',
    'id="exDecontamLockbox"',
    'openExtImportModal',
    'renderExternalRecordsTable',
    'openExternalRecordDrawer',
    'renderExternalDrawerBody',
    'triggerExternalExport',
    'collectExternalBlendPayload',
  ]) {
    assert.ok(DASHBOARD_HTML.includes(marker), `dashboard.html missing expected marker: ${marker}`);
  }

  // Compile with Node vm.Script & syntax check via node --check
  new vm.Script(SCRIPT_MATCHES[0][1]);
  const tmpJs = path.join(ROOT, 'tests', '.dashboard-syntax-check.tmp.js');
  fs.writeFileSync(tmpJs, SCRIPT_MATCHES[0][1], 'utf8');
  try {
    execFileSync(process.execPath, ['--check', tmpJs], { stdio: 'pipe' });
  } finally {
    fs.rmSync(tmpJs, { force: true });
  }
});

test('dashboard turn formatter & XSS safety', () => {
  const js = SCRIPT_MATCHES[0][1];
  const els = {};
  const sb = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    encodeURIComponent,
    decodeURIComponent,
    URLSearchParams,
    Option: function () {},
    navigator: {},
    localStorage: { getItem: () => '', setItem() {} },
    window: {
      innerWidth: 1280,
      location: {
        protocol: 'http:',
        host: '127.0.0.1:8430',
        pathname: '/',
        search: '',
        origin: 'http://127.0.0.1:8430',
      },
      isSecureContext: false,
    },
    fetch: async () => ({ ok: true, json: async () => ({}) }),
    document: {
      visibilityState: 'visible',
      body: { style: {}, appendChild() {}, removeChild() {} },
      activeElement: null,
      addEventListener() {},
      querySelectorAll: () => [],
      querySelector: () => ({ innerHTML: '' }),
      createElement: () => {
        let t = '';
        return {
          set textContent(v) {
            t = String(v || '');
          },
          get innerHTML() {
            return t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
          },
          style: {},
          setAttribute() {},
          select() {},
        };
      },
      getElementById: (id) =>
        els[id] ||
        (els[id] = {
          id,
          innerHTML: '',
          textContent: '',
          value: 'archive',
          classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
          options: [],
          add() {},
          style: {},
        }),
    },
  };
  vm.createContext(sb);
  vm.runInContext(js, sb);

  const md = sb.renderFormattedMarkdown('# Hi <script>alert(1)</script>\n[x](javascript:alert(1)) `foo_bar` a_b_c');
  assert.ok(!md.includes('<script>'), 'XSS script tag must be escaped');
  assert.ok(!md.includes('href="javascript:'), 'javascript: URL must be blocked');
  assert.ok(!md.includes('<em>b</em>'), 'snake_case identifiers must not italicize');

  const tc = sb.renderFormattedToolCall({
    id: 'c1',
    function: { name: 'Edit', arguments: JSON.stringify({ file_path: 'a.py', old_string: 'x=1', new_string: 'x=2' }) },
  });
  assert.ok(tc.includes('fmt-diff-add') && tc.includes('fmt-diff-del'));

  const tr = sb.renderFormattedToolResult(
    JSON.stringify([{ type: 'input_text', text: 'Showing lines 1-3 of 3\n1: a\n2: b\n3: c' }]),
    { name: 'Read' },
  );
  assert.ok(tr.includes('fmt-gutter-table'));

  const xmlCard = sb.renderFormattedTurnInnerHtml({
    role: 'user',
    content:
      '<task-notification>\n<task-id>t1</task-id>\n<status>completed</status>\n<summary>Done &lt;img src=x onerror=alert(1)&gt;</summary>\n</task-notification>',
  });
  assert.ok(xmlCard.includes('fmt-xml-card'));
  assert.ok(xmlCard.includes('task-id:'));
  assert.ok(xmlCard.includes('✓ completed'));
  assert.ok(!xmlCard.includes('<img'));

  const mixed = sb.renderFormattedTurnInnerHtml({
    role: 'tool',
    content: '<system-reminder>Note</system-reminder>\n1\tlet a = 1\n2\tlet b = 2\n3\tlet c = 3',
  });
  assert.ok(mixed.includes('fmt-xml-card') && mixed.includes('fmt-gutter-table'));
});

test('drawer tech lens, minimap beacons, heatmap mode, and TreeWalker DOM highlight', () => {
  const script = SCRIPT_MATCHES[0][1];
  const els = {};
  const drawOps = [];
  const ctxMock = {
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    globalAlpha: 1,
    save() {},
    scale() {},
    restore() {},
    clearRect() {},
    strokeRect() {},
    fillRect(x, y, w, h) {
      drawOps.push({ x, y, w, h, fillStyle: this.fillStyle, globalAlpha: this.globalAlpha });
    },
  };
  function mkEl(id) {
    const cls = new Set();
    return {
      id: id || '',
      style: { setProperty() {}, removeProperty() {} },
      classList: {
        add(c) {
          cls.add(c);
        },
        remove(c) {
          cls.delete(c);
        },
        toggle(c, b) {
          if (b === undefined) {
            if (cls.has(c)) cls.delete(c);
            else cls.add(c);
          } else if (b) cls.add(c);
          else cls.delete(c);
        },
        contains(c) {
          return cls.has(c);
        },
      },
      addEventListener() {},
      removeEventListener() {},
      querySelector() {
        return mkEl();
      },
      querySelectorAll() {
        return [];
      },
      closest() {
        return null;
      },
      getContext() {
        return ctxMock;
      },
      getBoundingClientRect() {
        return { width: 600, height: 44, top: 100, left: 0 };
      },
      scrollIntoView() {},
      scrollTo() {},
      setAttribute() {},
      appendChild() {},
      insertAdjacentHTML() {},
      scrollTop: 0,
      scrollLeft: 0,
      scrollWidth: 600,
      clientHeight: 500,
      offsetHeight: 80,
      offsetWidth: 600,
      clientWidth: 600,
      width: 600,
      height: 44,
      innerHTML: '',
      outerHTML: '',
      textContent: '',
      value: '',
      options: [],
      dataset: {},
      disabled: false,
    };
  }

  const sandbox = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: () => 1,
    clearInterval() {},
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
    URLSearchParams,
    encodeURIComponent,
    decodeURIComponent,
    Math,
    Date,
    JSON,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    RegExp,
    Promise,
    localStorage: { getItem: () => null, setItem() {} },
    history: { replaceState() {} },
    navigator: { userAgent: 'Mozilla/5.0', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
    window: {
      innerWidth: 1280,
      devicePixelRatio: 1,
      location: { search: '', hash: '', protocol: 'http:', host: 'localhost:8430', pathname: '/', origin: 'http://localhost:8430' },
      addEventListener() {},
    },
    document: {
      cookie: '',
      body: mkEl('body'),
      documentElement: mkEl('html'),
      activeElement: null,
      getElementById: (id) => (els[id] = els[id] || mkEl(id)),
      querySelector: () => mkEl(),
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: (tag) => mkEl(tag),
    },
  };

  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);

  const cases = [
    ['.NET', 'Run dotnet test on MyApp.csproj for .NET 8', true],
    ['dotnet', 'plain python script only', false],
    ['Go', 'Edited main.go and ran go test ./...', true],
    ['cpp-c', 'Updated CMakeLists.txt and renderer.cpp', true],
    ['React', 'Built Dashboard.tsx with React hooks', true],
    ['Python', 'Ran pytest on src/collector.py', true],
    ['blazor', 'Rendered Blazor WebAssembly component', true],
    ['<img src=x>', 'safe fallback <img src=x> test', true],
  ];
  for (const [slug, sample, expected] of cases) {
    const rx = sandbox.getTechStackMatchRegex(slug);
    assert.ok(rx, `Null regex for slug: ${slug}`);
    assert.equal(rx.test(sample), expected, `Regex mismatch for ${slug}`);
  }

  const bigPyDump = Array.from({ length: 200 }, (_, i) => `file_${i}.py`).join('\n');
  const sampleMsgs = [
    { role: 'user', content: 'Fix app.py and check main.go' },
    { role: 'assistant', reasoning_content: 'Need to inspect src/db.py', content: 'Line 1 ok\nRunning pytest now\nAnd python3 script.py' },
    { role: 'assistant', content: 'Listing files', tool_calls: [{ id: 'tc1', function: { name: 'Bash', arguments: JSON.stringify({ cmd: 'go test ./...' }) } }] },
    { role: 'tool', content: bigPyDump },
  ];
  const pyHits = sandbox.computeDrawerTechHits(sampleMsgs, 'python');
  assert.equal(pyHits.turnSet.size, 3);
  assert.equal(pyHits.hits.filter((h) => h.turnIdx === 3).length, 3);

  vm.runInContext(
    `
    activeSessionId = 'cc%3Adeep-tech';
    activeDrawerSession = { id: 'cc:deep-tech', tech_tags: ['go', 'python'], metadata: { pinned_tech_tags: ['blazor'] } };
    activeDrawerMsgs = Array.from({ length: 5000 }, (_, i) => {
      if (i === 5) return { role: 'assistant', content: 'Intro line\\nCheck server.go\\nDone' };
      if (i === 3200) return { role: 'tool', content: 'line1\\nline2\\nline3\\nRunning go test ./...\\nline5' };
      return { role: i % 2 === 0 ? 'user' : 'assistant', content: 'plain turn ' + i };
    });
    renderedTurnStart = 0;
    renderedTurnLimit = 120;
    drawerTechIndexCache = null;
    drawerTechIndexMsgsRef = null;
    activeDrawerTechSlug = '';
    activeDrawerTechCursor = -1;
    drawerHeatmapMode = false;
    buildDrawerTurnMeta(activeDrawerMsgs, {});

    onDrawerTechPinClick('go');
    if (activeDrawerTechSlug !== 'go' || activeDrawerTechCursor !== 0 || activeJumpTurnIdx !== 5) {
      throw new Error('Click 1 expected turn 5 cursor 0');
    }
    onDrawerTechPinClick('go');
    if (activeDrawerTechCursor !== 1 || activeJumpTurnIdx !== 3200) {
      throw new Error('Click 2 expected turn 3200 cursor 1');
    }
    stepDrawerSearch(-1);
    if (activeDrawerTechCursor !== 0 || activeJumpTurnIdx !== 5) {
      throw new Error('stepDrawerSearch(-1) expected turn 5 cursor 0');
    }
  `,
    sandbox,
  );

  const goColor = sandbox.getTechPinMeta('go').color;
  for (const hm of [false, true]) {
    drawOps.length = 0;
    vm.runInContext(`drawerHeatmapMode = ${hm}; drawDrawerMinimap();`, sandbox);
    assert.ok(drawOps.filter((op) => op.globalAlpha === 0.24).length >= 10);
    assert.ok(drawOps.filter((op) => op.y === 0 && op.h === 4.5 && op.fillStyle === goColor && op.globalAlpha === 1).length >= 2);
  }

  const collapsedDetails = { tagName: 'DETAILS', open: false, parentElement: null };
  const preNode = { tagName: 'PRE', parentElement: collapsedDetails, closest: () => null, replaceChild() {} };
  const textNode = { nodeValue: 'First check server.go then run go test ./...', parentElement: preNode, parentNode: preNode };
  const turnCard5 = (els['turn-card-5'] = mkEl('turn-card-5'));
  collapsedDetails.parentElement = turnCard5;
  const createdMarks = [];
  sandbox.document.createTreeWalker = () => {
    let idx = 0;
    const nodes = [textNode];
    return { nextNode: () => (idx < nodes.length ? nodes[idx++] : null) };
  };
  sandbox.document.createDocumentFragment = () => ({ children: [], appendChild(ch) { this.children.push(ch); } });
  sandbox.document.createTextNode = (txt) => ({ nodeType: 3, textContent: txt });
  sandbox.document.createElement = (tag) => {
    const el = mkEl(tag);
    el.tagName = String(tag || '').toUpperCase();
    el.parentElement = preNode;
    if (tag === 'mark') createdMarks.push(el);
    return el;
  };
  const curMark = sandbox.highlightTurnTechMatch(5, 'go', 1);
  assert.ok(curMark && createdMarks.length === 2);
  assert.equal(createdMarks[1].classList.contains('is-current'), true);
  assert.equal(collapsedDetails.open, true);
});

test('SSL setup popup auto-open and Don\'t Ask Again rejection', async () => {
  const script = SCRIPT_MATCHES[0][1];
  const els = {};
  function mkClassList(initialHidden) {
    const set = new Set(initialHidden ? ['hidden'] : []);
    return {
      add(c) { set.add(c); },
      remove(c) { set.delete(c); },
      toggle(c, b) {
        if (b === undefined) { if (set.has(c)) set.delete(c); else set.add(c); }
        else if (b) set.add(c);
        else set.delete(c);
      },
      contains(c) { return set.has(c); },
    };
  }
  function mkEl(id) {
    const startHidden = id === 'sslModalBackdrop' || id === 'whatsNewBackdrop' || id === 'exportInspectorBackdrop' || id === 'miniToast';
    return {
      id: id || '',
      style: { setProperty() {}, removeProperty() {} },
      classList: mkClassList(startHidden),
      addEventListener() {},
      removeEventListener() {},
      querySelector() { return mkEl(''); },
      querySelectorAll() { return []; },
      getContext() { return { save() {}, scale() {}, restore() {}, clearRect() {}, fillRect() {}, strokeRect() {} }; },
      getBoundingClientRect() { return { width: 1200, height: 44, top: 0, left: 0 }; },
      scrollIntoView() {},
      scrollTo() {},
      setAttribute() {},
      appendChild() {},
      insertAdjacentHTML() {},
      innerHTML: '',
      textContent: '',
      value: '',
      options: [],
      dataset: {},
    };
  }
  const lsMap = new Map([['atc_seen_version', '2.0.0']]);
  const ssMap = new Map();
  const postCalls = [];
  const mockTlsStatus = {
    present: true,
    mode: 'local_ca',
    auto_fallback: true,
    ssl_configured: false,
    https_redirect: false,
    ssl_prompt_rejected: false,
    host_covered_by_san: true,
    apple_398d_compliant: true,
    validity_days: 365,
    sans: ['DNS:localhost', 'IP:127.0.0.1'],
  };
  const sandbox = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: () => 1,
    clearInterval() {},
    fetch: (url, opts) => {
      if (String(url).includes('/api/tls/prompt-preference')) {
        postCalls.push(JSON.parse(opts.body));
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ ok: true }) });
      }
      if (String(url).includes('/api/tls/status')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ ...mockTlsStatus }) });
      }
      if (String(url).includes('/api/version')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ version: '2.0.0', seen_version: '2.0.0', releases: [] }) });
      }
      return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
    },
    URLSearchParams,
    encodeURIComponent,
    decodeURIComponent,
    Math,
    Date,
    JSON,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    RegExp,
    Promise,
    localStorage: {
      getItem: (k) => (lsMap.has(k) ? lsMap.get(k) : null),
      setItem: (k, v) => lsMap.set(k, String(v)),
      removeItem: (k) => lsMap.delete(k),
    },
    sessionStorage: {
      getItem: (k) => (ssMap.has(k) ? ssMap.get(k) : null),
      setItem: (k, v) => ssMap.set(k, String(v)),
      removeItem: (k) => ssMap.delete(k),
    },
    history: { replaceState() {} },
    screen: { width: 1440, height: 900 },
    navigator: { userAgent: 'Mozilla/5.0 Macintosh', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
    window: {
      innerWidth: 1440,
      devicePixelRatio: 2,
      location: { search: '', hash: '', protocol: 'http:', hostname: 'localhost', port: '8430', host: 'localhost:8430', pathname: '/', origin: 'http://localhost:8430' },
      addEventListener() {},
    },
    document: {
      cookie: '',
      body: mkEl('body'),
      documentElement: mkEl('html'),
      activeElement: null,
      getElementById: (id) => (els[id] = els[id] || mkEl(id)),
      querySelector: () => mkEl(''),
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: () => mkEl(''),
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);

  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const sslBd = els['sslModalBackdrop'];
  assert.ok(sslBd && !sslBd.classList.contains('hidden'), 'sslModalBackdrop should auto-open');
  assert.ok(els['sslModalFootLeft'].innerHTML.includes("Don't Ask Again"));
  assert.ok(els['sslModalBody'].innerHTML.includes('ssl-prompt-callout'));

  sandbox.rejectSslSetupPrompt();
  assert.equal(sslBd.classList.contains('hidden'), true);
  assert.equal(lsMap.get('atc_ssl_prompt_rejected'), '1');
  assert.equal(postCalls[0].rejected, true);
  assert.equal(sandbox.isSslPromptRejected(mockTlsStatus), true);

  sandbox.enableSslSetupPrompt();
  assert.equal(sandbox.isSslPromptRejected({ ssl_prompt_rejected: false }), false);
});

test('Heuristic-Only Mode UI disables LLM actions and sets score_source', () => {
  const script = SCRIPT_MATCHES[0][1];
  const els = {};
  const actionBtns = [{ disabled: false, title: '' }, { disabled: false, title: '' }];
  function mkClassList() {
    const s = new Set(['hidden']);
    return {
      add(c) { s.add(c); },
      remove(c) { s.delete(c); },
      toggle(c, b) {
        if (b === undefined) { if (s.has(c)) s.delete(c); else s.add(c); }
        else if (b) s.add(c);
        else s.delete(c);
      },
      contains(c) { return s.has(c); },
    };
  }
  function mkEl(id) {
    const el = {
      id: id || '',
      style: { setProperty() {}, removeProperty() {} },
      classList: mkClassList(),
      addEventListener() {},
      removeEventListener() {},
      setAttribute() {},
      querySelector() { return mkEl(''); },
      querySelectorAll() { return []; },
      getContext() { return { save() {}, scale() {}, restore() {}, clearRect() {}, fillRect() {}, strokeRect() {} }; },
      getBoundingClientRect() { return { width: 1200, height: 44, top: 0, left: 0 }; },
      scrollIntoView() {},
      scrollTo() {},
      appendChild() {},
      insertAdjacentHTML() {},
      innerHTML: '',
      textContent: '',
      value: '',
      checked: true,
      disabled: false,
      options: [],
      dataset: {},
    };
    if (id === 'exScoreSource') el.value = 'heuristic';
    if (id === 'exMinScore') el.value = '4';
    if (id === 'exAgent' || id === 'exTaskType') el.value = 'all';
    return el;
  }
  const sandbox = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: () => 1,
    clearInterval() {},
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({ llm_config: { enabled: false, model: '' } }) }),
    URLSearchParams,
    encodeURIComponent,
    decodeURIComponent,
    Math,
    Date,
    JSON,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    RegExp,
    Promise,
    localStorage: { getItem: () => '2.0.0', setItem() {}, removeItem() {} },
    sessionStorage: { getItem: () => '1', setItem() {}, removeItem() {} },
    history: { replaceState() {} },
    screen: { width: 1440, height: 900 },
    navigator: { userAgent: 'Mozilla/5.0 Macintosh', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
    window: {
      innerWidth: 1440,
      devicePixelRatio: 2,
      location: { search: '', hash: '', protocol: 'https:', hostname: 'localhost', port: '8430', host: 'localhost:8430', pathname: '/', origin: 'https://localhost:8430' },
      addEventListener() {},
    },
    document: {
      cookie: '',
      body: mkEl('body'),
      documentElement: mkEl('html'),
      activeElement: null,
      getElementById: (id) => (els[id] = els[id] || mkEl(id)),
      querySelector: () => mkEl(''),
      querySelectorAll: (sel) => (sel === '.llm-action-only' ? actionBtns : []),
      addEventListener() {},
      createElement: () => mkEl(''),
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);

  els['llmEnabled'] = mkEl('llmEnabled');
  els['llmEnabled'].checked = false;
  sandbox.syncCurationModeUi();
  assert.equal(els['modeCardHeuristic'].classList.contains('active-heur'), true);
  assert.equal(els['heuristicModeInfoBanner'].classList.contains('hidden'), false);
  assert.ok(actionBtns.every((b) => b.disabled === true));
  assert.equal(sandbox.getBuilderFilters().score_source, 'heuristic');
});

test('External Dataset Explorer drawer renders SFT/DPO/GRPO safely and enforces opt-in blending', () => {
  const script = SCRIPT_MATCHES[0][1];
  const els = {};
  let mockBlendRows = [];

  function mkClassList() {
    const s = new Set(['hidden']);
    return {
      add(c) { s.add(c); },
      remove(c) { s.delete(c); },
      toggle(c, b) {
        if (b === undefined) { if (s.has(c)) s.delete(c); else s.add(c); }
        else if (b) s.add(c);
        else s.delete(c);
      },
      contains(c) { return s.has(c); },
    };
  }
  function mkEl(id) {
    return {
      id: id || '',
      style: { setProperty() {}, removeProperty() {} },
      classList: mkClassList(),
      addEventListener() {},
      removeEventListener() {},
      setAttribute() {},
      querySelector() { return mkEl(''); },
      querySelectorAll() { return []; },
      getContext() { return { save() {}, scale() {}, restore() {}, clearRect() {}, fillRect() {}, strokeRect() {} }; },
      getBoundingClientRect() { return { width: 1200, height: 44, top: 0, left: 0 }; },
      scrollIntoView() {},
      scrollTo() {},
      appendChild() {},
      insertAdjacentHTML() {},
      innerHTML: '',
      textContent: '',
      value: '',
      checked: false,
      disabled: false,
      options: [],
      dataset: {},
    };
  }

  const extTbody = mkEl('extRecordsTbody');
  const sandbox = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: () => 1,
    clearInterval() {},
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
    URLSearchParams,
    encodeURIComponent,
    decodeURIComponent,
    Math,
    Date,
    JSON,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    RegExp,
    Promise,
    localStorage: { getItem: () => '2.0.0', setItem() {}, removeItem() {} },
    sessionStorage: { getItem: () => '1', setItem() {}, removeItem() {} },
    history: { replaceState() {} },
    screen: { width: 1440, height: 900 },
    navigator: { userAgent: 'Mozilla/5.0 Macintosh', maxTouchPoints: 0, clipboard: { writeText: () => Promise.resolve() } },
    window: {
      innerWidth: 1440,
      devicePixelRatio: 2,
      location: { search: '', hash: '', protocol: 'https:', hostname: 'localhost', port: '8430', host: 'localhost:8430', pathname: '/', origin: 'https://localhost:8430' },
      addEventListener() {},
    },
    document: {
      cookie: '',
      body: mkEl('body'),
      documentElement: mkEl('html'),
      activeElement: null,
      getElementById: (id) => (els[id] = els[id] || mkEl(id)),
      querySelector: (sel) => (sel === '#extRecordsTable tbody' ? extTbody : mkEl('')),
      querySelectorAll: (sel) => (sel === '.ext-blend-row' ? mockBlendRows : []),
      addEventListener() {},
      createElement: () => {
        let t = '';
        return {
          set textContent(v) { t = String(v || ''); },
          get innerHTML() { return t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); },
          style: {},
          setAttribute() {},
        };
      },
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);

  // Verify functions exist
  for (const fnName of [
    'openExtImportModal',
    'renderExternalRecordsTable',
    'openExternalRecordDrawer',
    'renderExternalDrawerBody',
    'triggerExternalExport',
    'collectExternalBlendPayload',
  ]) {
    assert.equal(typeof sandbox[fnName], 'function', `Expected global function ${fnName}`);
  }

  // 1. SFT Drawer Rendering + <think> accordion + XSS escape
  const sftHtml = sandbox.renderExternalDrawerBody({
    id: 'ext:sft:1',
    record_kind: 'sft',
    domain: 'kernel',
    model: 'gemini-4-neon',
    reasoning_fidelity: 'full_cot',
    privacy_status: 'scrubbed',
    privacy_audit: { emails: 1 },
    tech_tags: ['python', 'shaders-gpu'],
    messages: [
      { role: 'user', content: 'Write a Triton softmax kernel <script>alert(1)</script>' },
      { role: 'assistant', content: '<think>Analyze shared memory tiles & <img src=x onerror=alert(2)></think>\nHere is the kernel:\n```python\n@triton.jit\ndef softmax(): pass\n```' },
    ],
  }, false);
  assert.ok(sftHtml.includes('fmt-think'), 'SFT drawer must render collapsible <think> accordion');
  assert.ok(sftHtml.includes('Full CoT'), 'SFT drawer must show Full CoT fidelity badge');
  assert.ok(sftHtml.includes('Scrubbed'), 'SFT drawer must show privacy status');
  assert.ok(!sftHtml.includes('<script>'), 'SFT drawer must escape <script> XSS');
  assert.ok(!sftHtml.includes('<img src=x'), 'SFT drawer must escape <img> XSS inside <think>');

  // 2. DPO Side-by-Side Chosen vs Rejected + infra_error + rejected_reason + loop badges
  const dpoHtml = sandbox.renderExternalDrawerBody({
    id: 'ext:dpo:2',
    record_kind: 'dpo',
    domain: 'terminal_code',
    chosen_model: 'claude-opus-4',
    rejected_model: 'qwen-32b',
    rejected_reason: 'loop_detected',
    is_infra_error: true,
    infra_error_kind: 'module_not_found',
    has_repetition_loop: true,
    reasoning_fidelity: 'summarized',
    privacy_status: 'clean',
    chosen: [
      { role: 'user', content: 'Fix failing pytest suite' },
      { role: 'assistant', content: '<think>Check imports first.</think>\nFixed the import cleanly.' },
    ],
    rejected: [
      { role: 'user', content: 'Fix failing pytest suite' },
      { role: 'assistant', content: '<think>Wait wait wait...</think>\nModuleNotFoundError: No module named foo' },
    ],
  }, false);
  assert.ok(dpoHtml.includes('ext-dpo-grid'), 'DPO drawer must render side-by-side grid');
  assert.ok(dpoHtml.includes('is-chosen') && dpoHtml.includes('is-rejected'), 'DPO drawer must render Chosen and Rejected columns');
  assert.ok(dpoHtml.includes('claude-opus-4') && dpoHtml.includes('qwen-32b'), 'DPO drawer must display chosen_model and rejected_model');
  assert.ok(dpoHtml.includes('loop_detected'), 'DPO drawer must display rejected_reason');
  assert.ok(dpoHtml.includes('Infra Error') && dpoHtml.includes('module_not_found'), 'DPO drawer must display is_infra_error badge');
  assert.ok(dpoHtml.includes('Repetition Loop'), 'DPO drawer must display has_repetition_loop badge');
  assert.ok((dpoHtml.match(/fmt-think/g) || []).length >= 2, 'DPO drawer must render collapsible <think> in both chosen and rejected');

  // 3. GRPO Rollout Group Viewer sorted by reward (+1.0 / 0.0 / -0.5) + advantage bars
  const grpoHtml = sandbox.renderExternalDrawerBody({
    id: 'ext:grpo:r1',
    record_kind: 'grpo',
    group_id: 'grp_42',
    domain: 'math',
    model: 'deepseek-r1',
    privacy_status: 'clean',
    messages: [{ role: 'user', content: 'Solve x^2 = 9' }],
    group_rollouts: [
      { id: 'ext:grpo:r3', external_id: 'r3', reward: -0.5, advantage: -1.12, passed: false, has_repetition_loop: true, messages: [{ role: 'assistant', content: '<think>loop</think>bad' }] },
      { id: 'ext:grpo:r1', external_id: 'r1', reward: 1.0, advantage: 1.34, passed: true, messages: [{ role: 'assistant', content: '<think>x=3 or -3</think>x = ±3' }] },
      { id: 'ext:grpo:r2', external_id: 'r2', reward: 0.0, advantage: -0.22, passed: false, messages: [{ role: 'assistant', content: 'x = 3 only' }] },
    ],
  }, false);
  assert.ok(grpoHtml.includes('grp_42'), 'GRPO drawer must display group_id');
  assert.ok(grpoHtml.includes('+1.0') && grpoHtml.includes('ext-reward-pos'), 'GRPO drawer must render +1.0 green reward badge');
  assert.ok(grpoHtml.includes('0.0') && grpoHtml.includes('ext-reward-zero'), 'GRPO drawer must render 0.0 muted reward badge');
  assert.ok(grpoHtml.includes('-0.5') && grpoHtml.includes('ext-reward-neg'), 'GRPO drawer must render -0.5 red reward badge');
  assert.ok(grpoHtml.includes('ext-adv-bar pos') && grpoHtml.includes('ext-adv-bar neg'), 'GRPO drawer must render visual advantage bars');
  assert.ok(grpoHtml.indexOf('+1.0') < grpoHtml.indexOf('0.0') && grpoHtml.indexOf('0.0') < grpoHtml.indexOf('-0.5'), 'GRPO rollouts must be sorted by reward descending');

  // 4. Table renderer smoke check
  sandbox.renderExternalRecordsTable([
    {
      id: 'ext:row:1',
      external_id: 'of10k_000001',
      title: 'Kernel <script>x</script>',
      subset: 'default',
      record_kind: 'sft',
      domain: 'kernel',
      model: 'gemini-4-neon',
      reasoning_fidelity: 'full_cot',
      tech_tags: ['python', 'shaders-gpu'],
      privacy_status: 'scrubbed',
      has_repetition_loop: true,
      is_infra_error: false,
      output_tokens: 2400,
    },
  ], 1, 0);
  assert.ok(extTbody.innerHTML.includes('of10k_000001'));
  assert.ok(extTbody.innerHTML.includes('Full CoT'));
  assert.ok(extTbody.innerHTML.includes('Loop'));
  assert.ok(!extTbody.innerHTML.includes('<script>'));

  // 5. collectExternalBlendPayload(): strictly opt-in (empty by default, populated only when checked)
  const makeBlendRow = ({ id, checked, maxRows, subset, cleanOnly }) => ({
    dataset: { datasetId: id },
    querySelector(sel) {
      if (sel === '.ext-blend-chk') return { checked, dataset: { datasetId: id } };
      if (sel === '.ext-blend-max') return { value: String(maxRows) };
      if (sel === '.ext-blend-subset') return { value: subset };
      if (sel === '.ext-blend-clean') return { checked: cleanOnly };
      return null;
    },
  });

  // Unchecked by default -> returns []
  mockBlendRows = [
    makeBlendRow({ id: 'ds_openfrontier', checked: false, maxRows: 1000, subset: 'default', cleanOnly: true }),
    makeBlendRow({ id: 'ds_other', checked: false, maxRows: 500, subset: 'all', cleanOnly: true }),
  ];
  assert.deepEqual(
    JSON.parse(JSON.stringify(sandbox.collectExternalBlendPayload())),
    [],
    'collectExternalBlendPayload must return [] when no datasets are checked',
  );

  // Explicitly checking one dataset -> returns only that dataset's formatted blend entry
  mockBlendRows = [
    makeBlendRow({ id: 'ds_openfrontier', checked: true, maxRows: 2000, subset: 'default', cleanOnly: true }),
    makeBlendRow({ id: 'ds_other', checked: false, maxRows: 500, subset: 'all', cleanOnly: false }),
  ];
  const blend = sandbox.collectExternalBlendPayload();
  assert.equal(blend.length, 1);
  assert.equal(blend[0].dataset_id, 'ds_openfrontier');
  assert.equal(blend[0].max_rows, 2000);
  assert.equal(blend[0].subset, 'default');
  assert.equal(blend[0].filters.exclude_loops, true);
  assert.equal(blend[0].filters.exclude_infra_errors, true);
  assert.equal(blend[0].filters.exclude_quarantined, true);
});

test('all 19 coding-agent harnesses are present in filter selects, styled, and XSS-safe', () => {
  const EXPECTED_AGENTS = {
    'claude-code': 'Claude Code',
    'codex': 'Codex',
    'opencode': 'OpenCode',
    'kilo': 'Kilo',
    'antigravity': 'Antigravity',
    'omp': 'OMP',
    'copilot-cli': 'Copilot CLI',
    'hermes': 'Hermes',
    'zcode': 'ZCode',
    'cline': 'Cline',
    'pi': 'Pi',
    'gemini-cli': 'Gemini CLI',
    'goose': 'Goose',
    'crush': 'Crush',
    'kimi-code': 'Kimi Code',
    'qwen-code': 'Qwen Code',
    'mistral-vibe': 'Mistral Vibe',
    'openhands': 'OpenHands',
    'openclaw': 'OpenClaw',
  };
  const allSlugs = Object.keys(EXPECTED_AGENTS);
  assert.equal(allSlugs.length, 19);

  // 1. Both Explorer (fAgent) and Dataset Builder (exAgent) <select> filters enumerate all 19 slugs + "all"
  for (const selectId of ['fAgent', 'exAgent']) {
    const selRe = new RegExp(`<select[^>]*id="${selectId}"[^>]*>([\\s\\S]*?)<\\/select>`);
    const selMatch = DASHBOARD_HTML.match(selRe);
    assert.ok(selMatch, `dashboard.html must contain <select id="${selectId}">`);
    const optMap = new Map();
    for (const m of selMatch[1].matchAll(/<option\s+value="([^"]+)">([^<]+)<\/option>/g)) {
      optMap.set(m[1], m[2].trim());
    }
    assert.equal(optMap.get('all'), 'All Agents', `${selectId} must include "all" option`);
    for (const [slug, label] of Object.entries(EXPECTED_AGENTS)) {
      assert.equal(
        optMap.get(slug),
        label,
        `${selectId} must include <option value="${slug}">${label}</option>`,
      );
    }
  }

  // 2. Fallback badge CSS rule exists for unknown future agents
  assert.ok(
    DASHBOARD_HTML.includes('.b-agent-fallback {'),
    'dashboard.html must define .b-agent-fallback CSS rule',
  );

  // 3. Evaluate dashboard script in VM and verify AGENT_LABELS, AGENT_COLORS, agentLabel, agentColor, agentBadge
  const script = SCRIPT_MATCHES[0][1];
  const els = {};
  const sandbox = {
    console,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: () => 1,
    clearInterval() {},
    encodeURIComponent,
    decodeURIComponent,
    URLSearchParams,
    Option: function (text, value) {
      this.text = text;
      this.value = value;
    },
    localStorage: { getItem: () => '2.0.0', setItem() {}, removeItem() {} },
    sessionStorage: { getItem: () => '1', setItem() {}, removeItem() {} },
    navigator: { userAgent: 'Mozilla/5.0', maxTouchPoints: 0 },
    window: {
      innerWidth: 1280,
      location: { protocol: 'https:', host: 'localhost:8430', pathname: '/', search: '', origin: 'https://localhost:8430' },
      addEventListener() {},
    },
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
    document: {
      visibilityState: 'visible',
      body: { style: {}, classList: { add() {}, remove() {}, toggle() {}, contains: () => false }, appendChild() {}, removeChild() {} },
      documentElement: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
      activeElement: null,
      addEventListener() {},
      querySelectorAll: () => [],
      querySelector: () => ({ innerHTML: '' }),
      createElement: () => ({ style: {}, setAttribute() {}, classList: { add() {}, remove() {}, toggle() {}, contains: () => false } }),
      getElementById: (id) =>
        els[id] ||
        (els[id] = {
          id,
          innerHTML: '',
          textContent: '',
          value: 'all',
          options: [],
          add(o) {
            this.options.push(o);
          },
          classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
          style: {},
        }),
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);

  const labels = vm.runInContext('AGENT_LABELS', sandbox);
  const colors = vm.runInContext('AGENT_COLORS', sandbox);
  const seenClasses = new Set();

  for (const [slug, expectedLabel] of Object.entries(EXPECTED_AGENTS)) {
    assert.equal(labels[slug], expectedLabel, `AGENT_LABELS['${slug}'] mismatch`);
    assert.equal(sandbox.agentLabel(slug), expectedLabel, `agentLabel('${slug}') mismatch`);
    const meta = colors[slug];
    assert.ok(meta && meta.cls && meta.color && meta.bg, `AGENT_COLORS['${slug}'] must define cls/color/bg`);
    assert.ok(!seenClasses.has(meta.cls), `Duplicate CSS badge class ${meta.cls} for ${slug}`);
    seenClasses.add(meta.cls);
    assert.ok(
      DASHBOARD_HTML.includes(`.${meta.cls} {`),
      `dashboard.html missing CSS class .${meta.cls} for ${slug}`,
    );

    const html = sandbox.agentBadge(slug);
    assert.ok(html.includes(`class="badge ${meta.cls}"`), `agentBadge('${slug}') must use class ${meta.cls}`);
    assert.ok(html.includes(`>${expectedLabel}</span>`), `agentBadge('${slug}') must render label ${expectedLabel}`);
  }

  // 4. Graceful fallback for unknown future agents & prototype-key safety
  const futureBadge = sandbox.agentBadge('future-agent-x');
  assert.ok(futureBadge.includes('class="badge b-agent-fallback"'), 'Unknown agent must use .b-agent-fallback');
  assert.ok(futureBadge.includes('>future-agent-x</span>'));

  const protoBadge = sandbox.agentBadge('constructor');
  assert.ok(protoBadge.includes('class="badge b-agent-fallback"'), 'Prototype key must not match Object.prototype');
  assert.ok(protoBadge.includes('>constructor</span>'));

  const emptyBadge = sandbox.agentBadge('');
  assert.ok(emptyBadge.includes('class="badge b-agent-fallback"'));
  assert.ok(emptyBadge.includes('>Unknown</span>'));

  // 5. XSS injection attempts in agent slug are escaped and never leak into class attribute or HTML
  const xss1 = sandbox.agentBadge('<script>alert(1)</script>');
  assert.ok(xss1.includes('class="badge b-agent-fallback"'));
  assert.ok(!xss1.includes('<script>'), 'XSS <script> must be escaped');

  const xss2 = sandbox.agentBadge('evil" onclick="alert(1)');
  assert.ok(xss2.includes('class="badge b-agent-fallback"'), 'XSS must never break out of class attribute');
  assert.ok(!xss2.includes('onclick="alert(1)"'), 'XSS event handler must be escaped');
});
