/* Tochka веб-демо: только показ артефактов CLI, ничего не вычисляется в браузере. */
'use strict';

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const unknown = (v, text) => (v === null || v === undefined) ? `<span class="unknown">${text || 'неизвестно'}</span>` : esc(v);

/* ---------- вкладки ---------- */
document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  $('#' + btn.dataset.tab).classList.add('active');
  if (btn.dataset.tab === 'runs') loadRuns();
}));

/* ---------- демо-поток ---------- */
let pollTimer = null;

async function jget(url) { const r = await fetch(url); return r.json(); }
async function jpost(url, body) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  return {status: r.status, data: await r.json()};
}

async function loadCards() {
  const data = await jget('/api/cards');
  const select = $('#card-select');
  select.innerHTML = '';
  (data.cards || []).forEach(c => {
    const opt = document.createElement('option');
    opt.value = c.path; opt.textContent = c.name;
    select.appendChild(opt);
  });
}

$('#run-btn').addEventListener('click', async () => {
  const card = $('#card-select').value;
  let name = $('#run-name').value.trim() || ('demo_' + new Date().toISOString().slice(0,16).replace(/[-:T]/g,'').toLowerCase());
  $('#demo-error').classList.add('hidden');
  $('#run-btn').disabled = true;
  const outcome = await jpost('/api/run', {card, output: name});
  if (outcome.status !== 200) {
    $('#demo-error').textContent = outcome.data.error || 'Не удалось запустить демо';
    $('#demo-error').classList.remove('hidden');
    $('#run-btn').disabled = false;
    return;
  }
  name = outcome.data.name;
  $('#live').classList.remove('hidden');
  $('#live-title').textContent = 'Прогон: ' + name;
  pollTimer = setInterval(() => pollStatus(name), 800);
});

async function pollStatus(name) {
  const info = await jget('/api/run/status?name=' + encodeURIComponent(name));
  const plan = info.execution_plan || {};
  $('#state-line').innerHTML =
    `Состояние: <b>${esc(info.state)}</b>` +
    (info.validation_only ? ' · <span class="demo-badge badge">демо без сети</span>' : '') +
    ` · слотов solver: ${unknown(plan.solver_attempt_slots)} · вызовов оркестратора к API: ${unknown(plan.max_orchestrator_api_calls)}`
    ;
  $('#console').textContent = (info.console_tail || []).join('\n');
  renderTimeline(info.decisions || []);
  if (info.result && info.state && info.state !== 'running') {
    clearInterval(pollTimer);
    $('#run-btn').disabled = false;
    renderResult(name, info.result);
  }
}

const TOOL_LABELS = {
  validate_and_forward: 'validate_and_forward — проверка и передача',
  search_knowledge: 'search_knowledge — «решалось ли раньше?»',
  run_selection: 'run_selection — детерминированный отбор',
  recover: 'recover — разбор сбоя',
  finish: 'finish — итог',
};

function renderTimeline(decisions) {
  $('#timeline').innerHTML = decisions.map(d => {
    const call = d.tool_call || {};
    const res = d.result || {};
    const cls = res.ok ? 'ok' : 'bad';
    const code = res.code ? `code: ${esc(res.code)}` : '';
    const route = res.route ? ` · маршрут: ${esc(res.route)}` : '';
    return `<div class="step ${cls}">
      <div class="n">шаг ${esc(d.step)}</div>
      <div><div class="tool">${esc(TOOL_LABELS[call.name] || call.name || '—')}</div>
      <div class="res">${code}${route} · llm-попыток: ${esc(d.llm_calls)}</div></div>
      <div class="res">${res.ok ? '✓' : '✗'}</div>
    </div>`;
  }).join('') || '<p class="hint">Журнал появится после запуска.</p>';
}

function renderResult(name, result) {
  const sel = result.selection || {};
  $('#result-card').classList.remove('hidden');
  $('#result-card').innerHTML = `
    <div class="card" style="margin-top:14px">
      <h3>Итог прогона</h3>
      <table>
        <tr><td>Статус потока</td><td><b>${esc(result.status)}</b></td></tr>
        <tr><td>Отбор (selection)</td><td>${unknown(sel.status)}</td></tr>
        <tr><td>Победитель</td><td>${sel.selected ? `${esc(sel.selected.model)} / ${esc(sel.selected.configuration)}` : (sel.status === 'tied_configurations' ? 'равенство — не назначен' : 'не выбран')}</td></tr>
        <tr><td>Модельных вызовов оркестратора</td><td>${unknown(result.model_calls, '0 (демо)')}</td></tr>
      </table>
      <div class="result-links" style="margin-top:12px">
        <a href="/api/artifact?name=${encodeURIComponent(name)}&file=result.json" target="_blank">result.json</a>
        <a href="/api/artifact?name=${encodeURIComponent(name)}&file=comparison.json" target="_blank">comparison.json</a>
        <a href="/api/artifact?name=${encodeURIComponent(name)}&file=matrix/solver-000/report.html" target="_blank">отчёт движка (HTML)</a>
      </div>
    </div>`;
}

/* ---------- прогоны ---------- */
async function loadRuns() {
  const data = await jget('/api/runs');
  const tbody = $('#runs-table tbody');
  tbody.innerHTML = (data.runs || []).map(r => `
    <tr class="clickable" data-name="${esc(r.name)}">
      <td>${esc(r.name)}</td>
      <td>${esc(r.state)}</td>
      <td>${r.validation_only ? '<span class="demo-badge badge">демо</span>' : ''}</td>
      <td>${unknown(r.selection_status)}</td>
      <td>${unknown(r.steps)}</td>
      <td>${unknown(r.model_calls)}</td>
      <td>${unknown(r.created_utc)}</td>
    </tr>`).join('');
  tbody.querySelectorAll('tr').forEach(tr => tr.addEventListener('click', () => loadDetail(tr.dataset.name)));
}

async function loadDetail(name) {
  const info = await jget('/api/run/detail?name=' + encodeURIComponent(name));
  const box = $('#run-detail');
  box.classList.remove('hidden');
  const comp = info.comparison || {};
  const candidates = comp.candidates || [];
  const policy = comp.policy || {};
  box.innerHTML = `
    <h2>Прогон: ${esc(name)}</h2>
    <table style="margin-bottom:12px">
      <tr><td>Состояние</td><td>${esc(info.state)}</td></tr>
      <tr><td>Политика (пороги из карточки)</td><td style="font-size:12px">${esc(JSON.stringify(policy))}</td></tr>
    </table>
    <h4>Кандидаты после отбора</h4>
    <table>
      <thead><tr><th>Модель / конфигурация</th><th>Качество</th><th>Покрытие</th><th>Pass</th><th>Критич. ошибки</th><th>Solver, с</th><th>Solver+судья, с</th><th>Цена</th><th>Причина исключения</th></tr></thead>
      <tbody>
      ${candidates.map(c => `
        <tr>
          <td>${esc(c.model)} / ${esc(c.configuration)}</td>
          <td>${unknown(c.mean_judge_score)}</td>
          <td>${unknown(c.judge_coverage)}</td>
          <td>${unknown(c.judge_pass_rate_among_evaluated)}</td>
          <td>${unknown(c.judge_critical_error_rate_among_evaluated)}</td>
          <td>${unknown(c.mean_solver_latency_seconds)}</td>
          <td>${unknown(c.mean_total_latency_seconds)}</td>
          <td>${unknown(c.mean_cost_usd)}</td>
          <td>${(c.rejection_reasons || []).length ? `<span class="tag-bad">${esc(c.rejection_reasons.join(', '))}</span>` : '<span class="tag-ok">допустима</span>'}</td>
        </tr>`).join('')}
      </tbody>
    </table>
    <h4>Артефакты</h4>
    <div class="artifacts">
      ${(info.artifacts || []).map(a => `<a href="/api/artifact?name=${encodeURIComponent(name)}&file=${encodeURIComponent(a.file)}" target="_blank">${esc(a.label)}</a>`).join('')}
    </div>`;
}

/* ---------- старт ---------- */
loadCards();
