"use strict";
// agentstorm web UI (dashboard / start / live / result).
// Vanilla JS, no build. F11d adds mindmap (cytoscape), quality scorecard, Markdown export.

const appEl = () => document.getElementById("app");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

// ---- router ---------------------------------------------------------------
function route() {
  const h = location.hash || "#/";
  const m = h.match(/^#\/session\/(.+)$/) || h.match(/^#\/result\/(.+)$/);
  if (h === "#/" || h === "") return renderDashboard();
  if (h.startsWith("#/new")) return renderSetup();
  if (h.startsWith("#/session/")) return renderLive(m[1]);
  if (h.startsWith("#/result/")) return renderResult(m[1]);
  location.hash = "#/";
}
window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", route);

// ---- Screen 1: dashboard --------------------------------------------------
async function renderDashboard() {
  appEl().innerHTML = `<h2>ブレスト一覧 <button class="secondary" style="margin:0" onclick="renderDashboard()">更新</button></h2><div id='list'>読み込み中…</div>`;
  let sessions = [];
  try { sessions = await api("/api/sessions"); } catch (e) { /* empty */ }
  const list = document.getElementById("list");
  if (!sessions.length) { list.innerHTML = "<p class='muted'>まだセッションはありません。「＋ 新規ブレスト」から開始できます。</p>"; return; }
  list.innerHTML = sessions.map((s) => {
    const dest = s.status === "running" ? `#/session/${s.id}` : `#/result/${s.id}`;
    const prog = s.status === "running" ? `／ turn ${s.current_turn}${s.current_phase ? " (" + s.current_phase + ")" : ""}` : `／ ${s.total_turns} turns`;
    return `<div class="row" onclick="location.hash='${dest}'">
      <div><span class="badge status-${esc(s.status)}">${esc(s.status)}</span> <b>${esc(s.theme)}</b></div>
      <div class="meta">${esc((s.personas || []).join(", "))} ${prog} ／ ${esc(s.created_at || "")}</div>
    </div>`;
  }).join("");
}

// ---- Screen 2: setup (theme -> recommend -> personas + model + options) ---
async function renderSetup() {
  const params = new URLSearchParams((location.hash.split("?")[1]) || "");
  const theme = params.get("theme") || "";
  let personas = [];
  // Show all presets incl. the critic personas (P-17..P-19) -- previously the
  // list filtered them out so only P-01..P-16 appeared.
  try { personas = await api("/api/personas"); } catch (e) { /* ignore */ }
  appEl().innerHTML = `<h2>新規ブレスト</h2>
    <form id="f">
      <label>テーマ</label>
      <input name="theme" id="theme" value="${esc(theme)}" required />
      <button type="button" class="secondary" id="rec">このテーマで4名を推薦</button>
      <div class="notice" id="notice"></div>
      <label>参加ペルソナ（チェックで選択／P-17〜は批評専用）</label>
      <div id="personas">${personas.map((p) => `
        <label class="persona-opt"><input type="checkbox" name="pid" value="${esc(p.id)}" style="width:auto"/>
        <span>${esc(p.id)} ${esc(p.name)}${p.critic_mode ? ' <span class="mm-badge elim">批評</span>' : ""}
        <span class="muted">${esc((p.value_tags || []).join("・"))}</span></span></label>`).join("")}</div>
      <label>モデル（空=サーバ設定/未設定ならFake）</label><input name="model" placeholder="（省略可）" />
      <label><input type="checkbox" name="add_dynamic" style="width:auto"/> 動的に5人目を生成（要LLM）</label>
      <label><input type="checkbox" name="compress" style="width:auto"/> 履歴圧縮を有効化</label>
      <label><input type="checkbox" name="auto_terminate" style="width:auto"/> 自動終了を有効化（既定オフ＝指定ターン完走）</label>
      <label>ターン数</label><input name="turn_limit" type="number" value="16" min="1" max="50" />
      <label>評価ラウンド間隔（0=なし）</label><input name="eval_interval" type="number" value="0" min="0" />
      <label>収束目標（0=なし、要 評価ラウンド）</label><input name="converge" type="number" value="0" min="0" />
      <button type="submit">開始</button>
      <button type="button" class="secondary" onclick="location.hash='#/'">戻る</button>
    </form>`;

  const check = (ids) => document.querySelectorAll("input[name=pid]").forEach((cb) => { cb.checked = ids.includes(cb.value); });
  document.getElementById("rec").addEventListener("click", async (e) => {
    const t = document.getElementById("theme").value.trim();
    if (!t) return;
    const btn = e.target;
    if (btn.disabled) return;
    const label = btn.textContent;
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> 推薦中…';
    const notice = document.getElementById("notice");
    notice.textContent = "";
    try {
      const r = await api("/api/sessions/recommend", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ theme: t }),
      });
      check(r.recommended.map((p) => p.id));
      notice.textContent = r.unmet_notice
        ? `不足視点の候補: ${r.unmet_notice.persona_id} ${r.unmet_notice.name} — ${r.unmet_notice.reason}` : "";
    } catch (err) {
      notice.textContent = "推薦の取得に失敗しました。";
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  });

  document.getElementById("f").addEventListener("submit", async (e) => {
    e.preventDefault();
    const submitBtn = e.target.querySelector("button[type=submit]");
    if (submitBtn.disabled) return;            // guard against double-submit
    const fd = new FormData(e.target);
    const pids = [...document.querySelectorAll("input[name=pid]:checked")].map((cb) => cb.value);
    const body = {
      theme: fd.get("theme"),
      turn_limit: Number(fd.get("turn_limit")),
      eval_interval: Number(fd.get("eval_interval")),
      converge: Number(fd.get("converge")),
      add_dynamic_persona: fd.get("add_dynamic") === "on",
      compress: fd.get("compress") === "on",
      auto_terminate: fd.get("auto_terminate") === "on",
    };
    if (pids.length) body.persona_ids = pids;
    const model = (fd.get("model") || "").trim();
    if (model) body.model = model;
    // Disable while the start request is in flight so a slow transition can't
    // be double-clicked into multiple sessions; re-enable only on failure.
    submitBtn.disabled = true;
    const label = submitBtn.textContent;
    submitBtn.textContent = "開始中…";
    try {
      const res = await api("/api/sessions", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      location.hash = `#/session/${res.session_id}`;
    } catch (err) {
      submitBtn.disabled = false;
      submitBtn.textContent = label;
      document.getElementById("notice").textContent = "開始に失敗しました。もう一度お試しください。";
    }
  });
}

// ---- Screen 3: live -------------------------------------------------------
function renderLive(id) {
  appEl().innerHTML = `<h2>ブレスト実行</h2>
    <div class="phase-bar" id="phase"></div>
    <div id="feed"></div>
    <div id="status" class="status"><span class="spinner"></span><span id="status-text">セッションを準備しています…</span></div>
    <div id="interrupt">
      <div class="intr-intro muted">💬 ファシリテーターへの介入（任意）— 議論は自動で進みます。<b>流れを変えたいときだけ</b>使ってください。</div>
      <label for="itype" style="margin-top:4px">何をする？</label>
      <select id="itype">
        <option value="redirect">話の方向を変えるよう促す</option>
        <option value="nudge">特定の参加者に発言させる</option>
        <option value="inject_persona">新しい参加者を途中から加える</option>
        <option value="slow_down">ペースを落とす</option>
      </select>
      <div id="ihint" class="muted" style="font-size:12px;margin:4px 0"></div>
      <input id="itext" />
      <input id="itarget" />
      <button type="button" id="isend">介入する</button>
    </div>
    <div id="ctrl">
      <button type="button" id="istop" class="secondary">■ このセッションを終了</button>
      <button class="secondary" onclick="location.hash='#/'">一覧へ</button>
    </div>`;
  const feed = document.getElementById("feed");
  const phase = document.getElementById("phase");
  const statusBar = document.getElementById("status");
  const statusText = document.getElementById("status-text");
  const setStatus = (text) => {
    if (text) {
      statusText.textContent = text; statusBar.style.display = "flex";
      // The spinner sits just below the latest bubble (the insertion point), so
      // keep it in view as the log grows.
      statusBar.scrollIntoView({ block: "nearest" });
    } else { statusBar.style.display = "none"; }
  };
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${id}`);

  const send = (m) => { if (ws.readyState === 1) ws.send(JSON.stringify({ type: "interrupt", ...m })); };
  const itype = document.getElementById("itype");
  const itext = document.getElementById("itext");
  const itarget = document.getElementById("itarget");
  const ihint = document.getElementById("ihint");
  const isend = document.getElementById("isend");

  // Each action explains itself: hint + which fields apply + the button verb,
  // so it's obvious what the button does and when you'd press it.
  const ITYPES = {
    redirect: { hint: "議論の方向性をファシリテーターに指示します。例:「もっと突飛なアイデアを」「現実的な実装に寄せて」「反論を増やして」",
      text: "どう変えたい？（例: もっと突飛に / 現実的に）", target: null, send: "この方向に促す" },
    nudge: { hint: "指定した参加者に次の発言を促します。",
      text: "ひとこと添える（任意）", target: "発言させる参加者ID（例: P-09）", send: "この人に発言させる" },
    inject_persona: { hint: "新しい参加者を途中から加えます。",
      text: null, target: "追加するペルソナID（例: P-14）", send: "この参加者を加える" },
    slow_down: { hint: "発言の勢いを落とします（記述不要）。", text: null, target: null, send: "ペースを落とす" },
  };
  const updateInterruptUI = () => {
    const c = ITYPES[itype.value];
    ihint.textContent = c.hint;
    itext.style.display = c.text ? "" : "none";
    if (c.text) itext.placeholder = c.text;
    itarget.style.display = c.target ? "" : "none";
    if (c.target) itarget.placeholder = c.target;
    isend.textContent = c.send;
  };
  itype.onchange = updateInterruptUI;
  updateInterruptUI();

  document.getElementById("istop").onclick = () => {
    if (confirm("このセッションを終了して結果に進みますか？")) send({ interrupt_type: "stop" });
  };
  isend.onclick = () => {
    const t = itype.value;
    const text = itext.value;
    const target = itarget.value.trim();
    const m = { interrupt_type: t, text };
    if (t === "inject_persona") m.persona_id = target;
    else if (target) m.target_agent = target;
    send(m);
    itext.value = "";
    setStatus("介入を送信しました。次のターンで反映されます…");
  };
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "status") { setStatus(ev.text); return; }
    if (ev.type === "phase_change") { phase.textContent = `フェーズ: ${ev.phase}`; }
    else if (ev.type === "turn") {
      phase.textContent = `フェーズ: ${ev.phase}`;
      setStatus("");  // cleared until the next "status" event arrives
      const div = document.createElement("div");
      div.className = "bubble";
      div.innerHTML = `<div class="who">${esc(ev.agent_name)}<span class="turnno">turn ${ev.turn_index} · ${esc(ev.model)}</span>`
        + (ev.stance ? `<span class="stance ${esc(ev.stance)}">${esc(ev.stance)}</span>` : "")
        + `</div><div class="text">${esc(ev.text)}</div>`
        + (ev.facilitator_reason ? `<div class="facilitator">ファシリ: ${esc(ev.facilitator_reason)}</div>` : "");
      feed.appendChild(div);
      div.scrollIntoView({ block: "nearest" });
    } else if (ev.type === "eval_round") {
      addNotice(feed, `評価ラウンド@turn${ev.at_turn}: featured ${JSON.stringify(ev.featured)} / discarded ${JSON.stringify(ev.discarded)}`);
    } else if (ev.type === "convergence_round") {
      addNotice(feed, `収束ラウンド${ev.round_index}@turn${ev.at_turn}: survivors ${JSON.stringify(ev.survivors)}`);
    } else if (ev.type === "closing") {
      addNotice(feed, `クロージング: ${ev.text}`);
    } else if (ev.type === "terminated") {
      setStatus("");
      addNotice(feed, `終了: ${ev.reason}（${ev.total_turns} turns）`);
    } else if (ev.type === "done") {
      setStatus("");
      const btn = document.createElement("button");
      btn.textContent = "結果へ";
      btn.onclick = () => { location.hash = `#/result/${id}`; };
      document.getElementById("ctrl").prepend(btn);
    } else if (ev.type === "error") {
      setStatus("");
      addNotice(feed, `エラー: ${ev.message}`);
    }
  };
  ws.onerror = () => addNotice(feed, "WebSocket接続エラー");
}
function addNotice(feed, text) {
  const d = document.createElement("div");
  d.className = "notice"; d.textContent = text; feed.appendChild(d);
}

// ---- Screen 4: result -----------------------------------------------------
const SPINNER = '<span class="spinner"></span>';

async function renderResult(id) {
  // Render the skeleton immediately; each heavy section (ideas/extraction and the
  // mind map are separate LLM calls) fills in independently with its own spinner,
  // so the page is usable right away instead of blocking on the slowest call.
  appEl().innerHTML = `<h2>結果</h2>
    <div class="toolbar">
      <button id="dl-md" class="secondary" disabled>Markdownで保存</button>
      <button id="load-quality" class="secondary" disabled>品質を評価</button>
    </div>
    <div id="quality"></div>
    <p class="muted" id="meta-line"></p>
    <h2>参加ペルソナ</h2>
    <div id="participants-box" class="muted">…</div>
    <h2>アイデア <span id="idea-count"></span></h2>
    <div id="ideas-box"><div class="status">${SPINNER}<span>アイデアを抽出中…</span></div></div>
    <h2>マインドマップ</h2>
    <div id="mindmap-panel">
      <div class="mm-toolbar">
        <button id="mm-full" class="secondary" disabled>⛶ 全画面（リスト横並び）</button>
        <button id="mm-dl" class="secondary" disabled>画像を保存</button>
      </div>
      <div id="mindmap-body">
        <div id="mindmap-wrap"><div id="mindmap"><div class="status">${SPINNER}<span>マインドマップを生成中…</span></div></div></div>
        <div id="mindmap-legend"></div>
      </div>
    </div>
    <h2>種 (seeds)</h2><ul id="seeds-box"><li class="muted">…</li></ul>
    <h2>示唆 (insights)</h2><ul id="insights-box"><li class="muted">…</li></ul>
    <div id="log-box"></div>
    <h2>次のテーマ案</h2>
    <p id="next-theme" class="muted">…</p>
    <div id="next-ctrl"><button class="secondary" onclick="location.hash='#/'">一覧へ</button></div>`;

  // Conversation log + participants (fast: from the finished session record).
  api(`/api/sessions/${id}`).then((session) => {
    const parts = session.participants || [];
    document.getElementById("participants-box").innerHTML = parts.length
      ? parts.map((p) => `<div class="participant">
          <b>${esc(p.name)}</b>${p.critic_mode ? ' <span class="mm-badge elim">批評</span>' : ""}
          <span class="muted">${esc(p.occupation || "")}</span>
          <div class="muted">${esc(p.summary || "")} ／ ${esc((p.value_tags || []).join("・"))}</div></div>`).join("")
      : "<span class='muted'>参加ペルソナ情報がありません。</span>";
    const turns = (session.turns || []).concat(session.closing_turns || []);
    const log = turns.map((t) =>
      `<div class="bubble"><div class="who">${esc(t.agent_id)}<span class="turnno">turn ${esc(t.turn_id)}</span></div>
       <div class="text">${esc(t.original_text)}</div></div>`).join("");
    document.getElementById("log-box").innerHTML =
      `<details><summary>会話ログ（全 ${turns.length} 発言）</summary>${log}</details>`;
  }).catch(() => {});

  // Extraction (slow LLM, but cached after first view).
  api(`/api/sessions/${id}/export`).then((ext) => {
    const meta = ext.session_meta || {};
    document.getElementById("meta-line").textContent =
      `最有力ペルソナ: ${meta.most_generative_persona || "-"} ／ stance: ${meta.most_generative_stance || "-"}`;
    document.getElementById("idea-count").textContent = `(${(ext.ideas || []).length})`;
    document.getElementById("ideas-box").innerHTML = (ext.ideas || []).map((i) =>
      `<div class="idea"><b>${esc(i.summary)}</b>
        <span class="stance ${esc(i.origin_stance)}">${esc(i.origin_stance)}</span>
        <div>${esc(i.detail)}</div>
        <div class="axes">novelty=${esc(i.novelty)} / feasibility=${esc(i.feasibility)} / coverage=${esc(i.coverage)}</div></div>`
    ).join("") || "<p class='muted'>なし</p>";
    document.getElementById("seeds-box").innerHTML =
      (ext.seeds || []).map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>なし</li>";
    document.getElementById("insights-box").innerHTML =
      (ext.insights || []).map((i) => `<li><b>${esc(i.summary)}</b> — ${esc(i.implication)} (turn ${esc(i.source_turn)})</li>`).join("")
      || "<li class='muted'>なし</li>";
    const nt = meta.suggested_next_theme || "";
    document.getElementById("next-theme").textContent = nt || "—";
    const ctrl = document.getElementById("next-ctrl");
    const b = document.createElement("button");
    b.textContent = "このテーマで新規ブレスト";
    b.onclick = () => { location.hash = `#/new?theme=${encodeURIComponent(nt)}`; };
    ctrl.prepend(b);
    const dl = document.getElementById("dl-md"); dl.disabled = false;
    dl.onclick = () => downloadMarkdown(id);
    const q = document.getElementById("load-quality"); q.disabled = false;
    q.onclick = (e) => loadQuality(id, e.target);
  }).catch(() => {
    document.getElementById("ideas-box").innerHTML = "<p class='muted'>抽出を取得できませんでした。</p>";
  });

  // Mind map (slow LLM, cached) -- independent of extraction.
  renderMindmap(id);
}

async function downloadMarkdown(id, meta) {
  const res = await fetch(`/api/sessions/${id}/export?format=md`);
  const text = await res.text();
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `brainstorm-${id.slice(0, 8)}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
}

async function loadQuality(id, btn) {
  const box = document.getElementById("quality");
  btn.disabled = true; box.innerHTML = "<p class='muted'>評価中…</p>";
  let q;
  try { q = await api(`/api/sessions/${id}/quality`); }
  catch (e) { box.innerHTML = "<p class='muted'>評価を取得できませんでした。</p>"; btn.disabled = false; return; }
  if (!q.available) {
    box.innerHTML = `<p class="muted">${esc(q.reason || "品質評価は利用できません。")}</p>`;
    btn.disabled = false; return;
  }
  const axes = [
    ["naturalness", "自然さ"], ["idea_generation", "アイデア創出"],
    ["theme_relevance", "テーマ適合"], ["persona_fidelity", "ペルソナ忠実度"],
  ];
  const rows = axes.map(([k, label]) =>
    `<div class="qrow"><span class="qlabel">${label}</span>
     <span class="qbar"><span class="qfill" style="width:${(q[k] || 0) * 20}%"></span></span>
     <span class="qscore">${esc(q[k])}/5</span>
     <div class="qcomment">${esc(q[k + "_comment"] || "")}</div></div>`).join("");
  const sugg = (q.improvement_suggestions || []).map((s) => `<li>${esc(s)}</li>`).join("");
  box.innerHTML = `<div class="scorecard">
    <h3>品質スコア（平均 ${esc(q.average_score)}/5）</h3>${rows}
    <p class="muted">${esc(q.overall_comment || "")}</p>
    ${sugg ? `<details><summary>改善提案</summary><ul>${sugg}</ul></details>` : ""}</div>`;
}

function clip(s, n) { s = String(s || ""); return s.length > n ? s.slice(0, n) + "…" : s; }

async function renderMindmap(id) {
  const el = document.getElementById("mindmap");
  const legend = document.getElementById("mindmap-legend");
  let data;
  try { data = await api(`/api/sessions/${id}/mindmap`); }
  catch (e) { el.innerHTML = "<p class='muted'>マインドマップを取得できませんでした。</p>"; return; }
  const ideaNodes = (data.nodes || []).filter((n) => n.kind === "idea");
  if (!ideaNodes.length) {
    el.innerHTML = "<p class='muted'>アイデアが抽出されませんでした。</p>";
    if (legend) legend.innerHTML = "";
    return;
  }
  // Number each idea: the tree shows a short label per node; the legend below
  // maps the number to the full text so nothing overlaps.
  const num = new Map();
  ideaNodes.forEach((n, i) => num.set(String(n.id), i + 1));

  if (data.mode === "placeholder") {
    addModeHint(el, "（簡易ツリー: 実LLM未設定のため分岐は推定されていません）");
  }

  el.innerHTML = "";
  if (typeof cytoscape === "undefined") {
    el.innerHTML = "<p class='muted'>cytoscape の読み込みに失敗しました。</p>";
  } else {
    const elements = [];
    for (const n of data.nodes) {
      elements.push({ data: {
        id: String(n.id),
        label: n.kind === "root" ? clip(n.label, 16) : `${num.get(String(n.id))}. ${clip(n.label, 14)}`,
        kind: n.kind, status: n.status || "alive",
      } });
    }
    for (const e of data.edges) {
      elements.push({ data: { source: String(e.from), target: String(e.to) } });
    }
    // Prefer dagre (clean layered tree, few edge crossings) laid out LEFT->RIGHT so
    // it reads like a mind map and grows vertically (scrollable) rather than into an
    // unreadable horizontal strip. Fall back to breadthfirst if the plugin is absent.
    let layout;
    const hasDagre = typeof window.cytoscapeDagre !== "undefined" || typeof window.dagre !== "undefined";
    if (hasDagre) {
      try { cytoscape.use(window.cytoscapeDagre); } catch (e) { /* already registered */ }
      layout = { name: "dagre", rankDir: "LR", nodeSep: 16, rankSep: 80, edgeSep: 8, padding: 16 };
    } else {
      layout = { name: "breadthfirst", directed: true, roots: ["__theme__"], spacingFactor: 1.3, padding: 16 };
    }
    try { if (window.cytoscapeSvg) cytoscape.use(window.cytoscapeSvg); } catch (e) { /* registered */ }
    const cy = cytoscape({
      container: el,
      elements,
      layout,
      wheelSensitivity: 0.2,
      style: [
        { selector: "node", style: {
          label: "data(label)", "font-size": 11, color: "#fff", "text-wrap": "wrap",
          "text-max-width": 130, "text-valign": "center", "text-halign": "center",
          "background-color": "#4a90d9", shape: "round-rectangle",
          width: "label", height: "label", padding: 8 } },
        { selector: "node[kind = 'root']", style: {
          "background-color": "#e0913a", "font-size": 13, "font-weight": "bold" } },
        { selector: "node[status = 'eliminated']", style: {
          "background-color": "#666", opacity: 0.5 } },
        { selector: "edge", style: {
          width: 1.5, "line-color": "#9bb7d4", "target-arrow-color": "#9bb7d4",
          "target-arrow-shape": "triangle", "arrow-scale": 0.7,
          "curve-style": "bezier" } },
      ],
    });
    cy.fit(undefined, 20);
    wireMindmapToolbar(cy);
  }

  // Legend: number -> full idea text (+ convergence status when available).
  const hasStatus = ideaNodes.some((n) => n.status);
  legend.innerHTML = ideaNodes.map((n) => {
    const elim = n.status === "eliminated";
    let badge = "";
    if (hasStatus) badge = elim ? `<span class="mm-badge elim">脱落</span>`
                                : `<span class="mm-badge alive">残存</span>`;
    const detail = n.detail ? `<span class="muted"> — ${esc(n.detail)}</span>` : "";
    return `<div class="mm-item${elim ? " elim" : ""}">
      <span class="mm-num">${num.get(String(n.id))}</span>
      <span class="mm-text">${esc(n.label)}${detail}</span> ${badge}</div>`;
  }).join("");
}

function addModeHint(el, text) {
  const hint = document.createElement("div");
  hint.className = "muted"; hint.style.fontSize = "12px"; hint.style.marginBottom = "4px";
  hint.textContent = text;
  el.parentElement.insertBefore(hint, el);
}

function wireMindmapToolbar(cy) {
  const panel = document.getElementById("mindmap-panel");
  const fullBtn = document.getElementById("mm-full");
  const dlBtn = document.getElementById("mm-dl");
  if (!panel || !fullBtn || !dlBtn) return;

  const refit = () => { cy.resize(); cy.fit(undefined, 20); };
  const exit = () => {
    panel.classList.remove("fullscreen");
    fullBtn.textContent = "⛶ 全画面（リスト横並び）";
    setTimeout(refit, 50);
  };
  fullBtn.disabled = false;
  fullBtn.onclick = () => {
    const on = panel.classList.toggle("fullscreen");
    fullBtn.textContent = on ? "× 全画面を閉じる" : "⛶ 全画面（リスト横並び）";
    setTimeout(refit, 50);  // let the layout settle, then re-fit the graph
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && panel.classList.contains("fullscreen")) exit();
  });

  dlBtn.disabled = false;
  dlBtn.onclick = () => {
    if (typeof cy.svg === "function") {
      const svg = cy.svg({ full: true, scale: 1, bg: "#ffffff" });
      const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = "mindmap.svg"; a.click();
      URL.revokeObjectURL(a.href);
    } else {
      // cytoscape-svg unavailable -> fall back to built-in PNG export
      const a = document.createElement("a");
      a.href = cy.png({ full: true, scale: 2, bg: "#ffffff" });
      a.download = "mindmap.png"; a.click();
    }
  };
}
