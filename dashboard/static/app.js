(() => {
  const PALETTE = [
    "#147b6d", "#526eaa", "#af6a35", "#b05468",
    "#8164a4", "#34819b", "#9d5d84", "#677e43",
  ];

  const STATUS_META = {
    running: { label: "进行中", cls: "status-running" },
    planned: { label: "计划中", cls: "status-planned" },
    completed: { label: "已完成", cls: "status-completed" },
    paused: { label: "已暂停", cls: "status-paused" },
    failed: { label: "失败", cls: "status-failed" },
  };

  // 评测集元数据：与 lm-eval 0.4.3 任务名对应（eval_plan.md 三组协议）
  const EVAL_SETS = [
    { key: "hellaswag", name: "HellaSwag", group: "组1 · 0-shot 选择题", format: "4 选 1 句子续写", shot: "0", metric: "acc_norm", n: 10042,
      note: "常识推理续写：给句子前半段选最合理的结尾，负例由对抗式生成，acc_norm 按句子长度归一化。" },
    { key: "arc_challenge", name: "ARC-Challenge", group: "组1 · 0-shot 选择题", format: "4 选 1 科学题", shot: "0", metric: "acc_norm", n: 1172,
      note: "小学科学标准化考试中的难题子集（检索与词共现算法都答不对的题），考察真实推理。" },
    { key: "arc_easy", name: "ARC-Easy", group: "组1 · 0-shot 选择题", format: "4 选 1 科学题", shot: "0", metric: "acc_norm", n: 2376,
      note: "ARC 的基础题子集，作为 Challenge 的对照，base 模型也应拿到较高分数。" },
    { key: "piqa", name: "PIQA", group: "组1 · 0-shot 选择题", format: "2 选 1 物理常识", shot: "0", metric: "acc", n: 1838,
      note: "物理常识目标推理：给定目标选更合理的实现步骤（如“更好地分离蛋黄”），二选一。" },
    { key: "openbookqa", name: "OpenBookQA", group: "组1 · 0-shot 选择题", format: "4 选 1 开卷科学", shot: "0", metric: "acc_norm", n: 500,
      note: "基于开放书本科学事实的推理题，需要把核心科学常识应用到新场景。" },
    { key: "commonsense_qa", name: "CommonsenseQA", group: "组1 · 0-shot 选择题", format: "5 选 1 常识问答", shot: "0", metric: "acc", n: 1221,
      note: "日常常识问答，5 个候选高度混淆（概念图谱 ConceptNet 构建），lm-eval 0.4.3 注册名为 commonsense_qa。" },
    { key: "boolq", name: "BoolQ", group: "组1 · 0-shot 选择题", format: "是/非 阅读理解", shot: "0", metric: "acc", n: 3270,
      note: "给一段维基百科段落回答自然语言是非问题（super_glue 仓库加载），考察段落内隐性推理。" },
    { key: "mmlu", name: "MMLU", group: "组2 · 5-shot 知识问答", format: "4 选 1 · 57 学科", shot: "5", metric: "acc", n: 14042,
      note: "涵盖 STEM/人文/社科等 57 个学科的知识与推理选择题（cais/mmlu all），是知识广度的综合度量。" },
    { key: "triviaqa", name: "TriviaQA", group: "组2 · 5-shot 知识问答", format: "开放式短答案", shot: "5", metric: "exact_match", n: 17944,
      note: "百科知识竞赛问答（rc.nocontext 无上下文配置），答案为实体/短词组，精确匹配判分。" },
    { key: "nq_open", name: "NQ-Open", group: "组2 · 5-shot 知识问答", format: "开放式短答案", shot: "5", metric: "exact_match", n: 3610,
      note: "真实 Google 搜索查询 + 维基百科答案，开放式问答，考察闭卷事实记忆。" },
    { key: "gsm8k", name: "GSM8K", group: "组3 · 数学", format: "CoT 数值答案", shot: "5", metric: "exact_match", n: 1319,
      note: "小学数学应用题（解题需 2–8 步推理），5-shot 思维链模板，最终数值答案精确匹配；strict-match 与 flexible-extract 两种过滤。" },
    { key: "minerva_math", name: "MATH (minerva_math)", group: "组3 · 数学", format: "4-shot 推导答案", shot: "4", metric: "exact_match", n: 5000,
      note: "竞赛数学（EleutherAI/hendrycks_math 7 科目：代数/计数概率/几何/中间代数/数论/预代数/预微积分），Minerva 4-shot 模板，含 LaTeX 推导。" },
  ];

  const state = {
    overview: null,
    activeTab: "home",
    statusFilter: "all",
    selectedRuns: new Set(),
    runSeriesCache: new Map(), // runId -> { series, ... }
    activeTag: "train/loss",
    smooth: 0.6,
    showRaw: true,
    logY: false,
    zoomX: null, // [minStep, maxStep]
    dragStartX: null,
    dragCurrentX: null,
    hoverStep: null,
    plotBox: null,
    countdown: 10,
    refreshInterval: 10,
    timerId: null,
    selectedLog: "",
    rawLogLines: [],
    collapsedGroups: new Set(JSON.parse(localStorage.getItem("pretrain-lab-collapsed-groups") || "[]")),
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function fmtTokens(n) {
    if (!n) return "0";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function fmtParams(n) {
    if (!n) return "—";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    return fmtNum(n);
  }

  function fmtBytes(b) {
    if (!b) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    let v = b;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i++;
    }
    return v.toFixed(v >= 100 || i === 0 ? 0 : 1) + " " + units[i];
  }

  function fmtTime(ts) {
    if (!ts) return "—";
    const d = new Date(ts * 1000);
    const pad = (x) => String(x).padStart(2, "0");
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function fmtMetric(v, tag) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (tag && tag.includes("lr")) return v.toExponential(2);
    if (tag && tag.includes("tokens_per_sec")) return fmtTokens(v) + "/s";
    if (Math.abs(v) < 0.001 && v !== 0) return v.toExponential(2);
    return Number(v).toFixed(4);
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2400);
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiSend(url, method, body) {
    const res = await fetch(url, {
      method,
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function runColor(runId) {
    const runs = state.overview?.runs || [];
    const idx = runs.findIndex((r) => r.id === runId);
    return PALETTE[(idx >= 0 ? idx : 0) % PALETTE.length];
  }

  // ==================== 数据拉取与渲染 ====================
  async function loadOverview(silent = false) {
    try {
      const data = await apiGet("/api/overview");
      state.overview = data;
      state.refreshInterval = Number(data.server?.refresh_interval_sec || 10);
      state.countdown = state.refreshInterval;

      // 初次加载自动勾选有数据点的最新 2 条运行
      if (state.selectedRuns.size === 0 && data.runs.length > 0) {
        const withPoints = data.runs.filter((r) => r.point_count > 0);
        const picks = (withPoints.length > 0 ? withPoints : data.runs).slice(0, 3);
        picks.forEach((r) => state.selectedRuns.add(r.id));
      }

      renderTopbar();
      renderSyncStatus("ready", data.server.timestamp);
      $("btn-new-exp").disabled = false;
      const models = Object.keys(data.eval_results?.models || {}).sort();
      const evalColumns = buildEvalColumns(data.eval_results, models);
      renderKPIs();
      renderLandingActivity(evalColumns);
      renderExperiments();
      renderRunsSidebar();
      renderConfigsAndDatasets();
      renderEvals(models, evalColumns);
      renderGpuAndPaths();
      syncLogSelector();

      if (state.activeTab === "metrics") {
        await refreshSelectedRunSeries();
      } else if (state.activeTab === "logs" && state.selectedLog) {
        await loadLogContent();
      }
      if (!silent) showToast("数据已刷新");
    } catch (err) {
      renderSyncStatus("error");
      if (!silent) showToast("刷新失败：" + err.message);
    }
  }

  function renderSyncStatus(status, timestamp) {
    $("sync-status").dataset.state = status;
    const label = status === "ready" ? "数据已同步" : "刷新失败";
    if ($("sync-label").textContent !== label) $("sync-label").textContent = label;
    if (timestamp) {
      const time = $("sync-time");
      time.dateTime = new Date(timestamp * 1000).toISOString();
      time.textContent = fmtTime(timestamp);
    }
  }

  function renderTopbar() {
    const srv = state.overview.server;
    $("app-title").textContent = srv.title || "GPT-2 Pretrain Lab";
    $("app-subtitle").textContent = srv.subtitle || "预训练实验看板";
    document.title = `${srv.title || "GPT-2 Pretrain Lab"} · 实验看板`;

    const localHost = ["127.0.0.1", "localhost", "[::1]"].includes(window.location.hostname);
    const lanUrl = !localHost && srv.lan_ips?.length
      ? `http://${srv.lan_ips[0]}:${srv.port}`
      : window.location.origin;
    $("lan-url").textContent = lanUrl;
    $("lan-pill").dataset.copy = lanUrl;

    const tbLink = $("tb-external-link");
    if (srv.tensorboard_url) {
      tbLink.href = srv.tensorboard_url;
      tbLink.classList.remove("hidden");
    } else {
      tbLink.classList.add("hidden");
    }
  }

  function renderKPIs() {
    const { experiments, runs, datasets, gpu } = state.overview;
    const running = experiments.filter((e) => e.status === "running").length;
    const done = experiments.filter((e) => e.status === "completed").length;
    $("kpi-exps").textContent = String(experiments.length);
    $("kpi-exps-sub").textContent = `进行中 ${running} · 已完成 ${done}`;

    const activeRuns = runs.filter((r) => r.point_count > 0);
    $("kpi-runs").textContent = `${activeRuns.length} / ${runs.length}`;
    if (activeRuns.length > 0) {
      const top = activeRuns[0];
      const loss = top.latest?.["train/loss"]?.value;
      $("kpi-runs-sub").textContent = `最新 ${top.name} · step ${fmtNum(top.max_step)}${loss !== undefined ? ` · loss ${loss.toFixed(3)}` : ""}`;
    } else {
      $("kpi-runs-sub").textContent = "等待训练写入 tfevents 或 log";
    }
    $("kpi-runs-sub").title = $("kpi-runs-sub").textContent;

    const totalTok = datasets.reduce((acc, d) => acc + (d.train_tokens || 0), 0);
    $("kpi-datasets").textContent = String(datasets.length);
    $("kpi-datasets-sub").textContent = datasets.length > 0
      ? `累计 ${fmtTokens(totalTok)} train tokens`
      : "当前目录未扫描到 meta.json";

    if (gpu.available && gpu.gpus.length > 0) {
      const idle = gpu.gpus.filter((g) => g.mem_used_mb < 2000).length;
      const avgUtil = Math.round(gpu.gpus.reduce((a, g) => a + g.util_pct, 0) / gpu.gpus.length);
      $("kpi-gpu").textContent = `${gpu.gpus.length} GPU`;
      $("kpi-gpu-sub").textContent = `空闲 ${idle} 张 · 平均利用率 ${avgUtil}%`;
    } else {
      $("kpi-gpu").textContent = "无 GPU";
      $("kpi-gpu-sub").textContent = "本地模式或未检测到 nvidia-smi";
    }
  }

  function renderLandingActivity(evalColumns) {
    const active = state.overview.experiments.filter((exp) => exp.status === "running").slice(0, 4);
    $("landing-experiments").innerHTML = active.length > 0 ? active.map((exp) => {
      const run = findMatchingRun(exp);
      const loss = run?.latest?.["train/loss"]?.value;
      const activity = run?.point_count > 0
        ? `Step ${fmtNum(run.max_step)}${Number.isFinite(loss) ? ` · Loss ${loss.toFixed(3)}` : ""}`
        : "暂无训练曲线";
      return `
        <li class="landing-entry">
          <span class="landing-entry-body">
            <strong>${escapeHtml(exp.name)}</strong>
            <span class="muted">${escapeHtml([exp.model_tag, activity].filter(Boolean).join(" · "))}</span>
          </span>
        </li>`;
    }).join("") : `<li class="landing-empty muted">暂无进行中的实验。</li>`;

    const recent = [...evalColumns].sort((a, b) => b.mtime - a.mtime || (b.step ?? 0) - (a.step ?? 0)).slice(0, 3);
    $("landing-evals").innerHTML = recent.length > 0 ? recent.map((col) => `
      <li class="landing-entry">
        <span class="landing-entry-body">
          <strong class="mono">${escapeHtml(col.model)}</strong>
          <span class="muted">${col.text === "latest" ? "最新结果" : escapeHtml(col.text)} · ${fmtNum(col.taskCount)} 项</span>
        </span>
        <span class="landing-time mono muted">${fmtTime(col.mtime)}</span>
      </li>`).join("") : `<li class="landing-empty muted">暂无评测结果。</li>`;
  }

  // ==================== Tab 1: 实验卡片 ====================
  function findMatchingRun(exp) {
    const runs = state.overview.runs || [];
    if (exp.tb_run_id) {
      const exact = runs.find((r) => r.id === exp.tb_run_id);
      if (exact) return exact;
    }
    if (exp.ckpt_group) {
      const candidates = runs.filter((r) => r.name.startsWith(exp.ckpt_group + "/") || r.name === exp.ckpt_group);
      const withPts = candidates.find((r) => r.point_count > 0);
      if (withPts) return withPts;
      if (candidates[0]) return candidates[0];
    }
    if (exp.log_file) {
      const logRun = runs.find((r) => r.id === `log::${exp.log_file}`);
      if (logRun) return logRun;
    }
    return null;
  }

  function renderExperiments() {
    if (!state.overview) return;
    const { experiments, configs, datasets, checkpoints, server } = state.overview;
    $("exp-file-hint").textContent = `持久化文件: ${server.paths.experiments_file}`;

    const cfgMap = Object.fromEntries(configs.map((c) => [c.name, c]));
    const dsMap = Object.fromEntries(datasets.map((d) => [d.name, d]));

    const filtered = state.statusFilter === "all"
      ? experiments
      : experiments.filter((e) => e.status === state.statusFilter);

    const container = $("experiments-list");
    $("experiments-count").textContent = `${filtered.length} 条记录`;
    const expanded = new Set(Array.from(container.querySelectorAll("details[open]"), (el) => el.dataset.expDetail));
    if (filtered.length === 0) {
      container.innerHTML = `
        <div class="card empty-block">
          <p class="empty-title">当前筛选下暂无实验记录</p>
          <p class="empty-desc">可切换筛选条件，或点击「记录实验」添加。</p>
        </div>`;
      return;
    }

    const running = filtered.filter((exp) => exp.status === "running");
    const groupByStatus = state.statusFilter === "all" && running.length > 0;
    const titleTag = groupByStatus ? "h4" : "h3";
    const renderCard = (exp) => {
      const st = STATUS_META[exp.status] || { label: exp.status || "未知", cls: "" };
      const cfg = cfgMap[exp.config_file];
      const ds = dsMap[exp.dataset_pack];
      const run = findMatchingRun(exp);
      const ckpts = (exp.ckpt_group && checkpoints[exp.ckpt_group]) || [];

      const totalSteps = cfg?.train?.total_steps || run?.meta?.total_steps || 0;
      const curStep = run?.max_step || (ckpts[0]?.step || 0);
      const pct = totalSteps > 0 ? Math.min(100, (curStep / totalSteps) * 100) : 0;

      const trainLoss = run?.latest?.["train/loss"]?.value;
      const valLoss = run?.latest?.["val/loss"]?.value;
      const tokPerSec = run?.latest?.["train/tokens_per_sec"]?.value;
      const curLr = run?.latest?.["train/lr"]?.value;

      // 数据配比条：优先用真实 meta.json，否则用实验记录的手填配比
      let mixList = [];
      if (ds && ds.sources && ds.sources.length > 0) {
        mixList = ds.sources.map((s, idx) => ({
          label: s.name,
          title: `${s.name} ${fmtTokens(s.tokens)} token`,
          pct: +(s.ratio * 100).toFixed(1),
          color: PALETTE[idx % PALETTE.length],
        }));
      } else if (Array.isArray(exp.data_mix) && exp.data_mix.length > 0) {
        mixList = exp.data_mix.map((m, idx) => ({
          label: m.label,
          title: m.label,
          pct: Number(m.pct) || 0,
          color: m.color || PALETTE[idx % PALETTE.length],
        }));
      }

      const mixHtml = mixList.length > 0 ? `
        <div class="mix-section">
          <div class="mix-bar">
            ${mixList.map((m) => `<div style="width:${m.pct}%;background:${m.color}" title="${escapeHtml(m.title)}: ${m.pct}%"></div>`).join("")}
          </div>
          <div class="mix-legend">
            ${mixList.map((m) => `<span class="mix-item" title="${escapeHtml(m.title)}"><span class="mix-swatch" style="background:${m.color}"></span>${escapeHtml(m.label)} <b class="mono">${m.pct}%</b></span>`).join("")}
          </div>
        </div>` : "";

      const progressHtml = totalSteps > 0 ? `
        <div class="progress-wrap">
          <div class="progress-meta">
            <span>训练进度</span>
            <span class="mono">${fmtNum(curStep)} / ${fmtNum(totalSteps)} (${pct.toFixed(1)}%)</span>
          </div>
          <div class="progress-bar"><div class="progress-fill" style="width:${pct.toFixed(2)}%"></div></div>
        </div>` : "";

      const modelSummary = cfg
        ? `${fmtParams(cfg.estimated_params)}${cfg.nlayers ? ` · ${cfg.nlayers}L` : ""}`
        : (exp.model_tag || "—");

      const detailMeta = [
        `创建于 ${exp.created_at || "—"}`,
        exp.config_file ? `配置 ${exp.config_file}` : "",
        exp.dataset_pack ? `数据包 ${exp.dataset_pack}` : "",
        exp.target_tokens_b ? `目标 ${exp.target_tokens_b}B token` : "",
        ckpts.length > 0 ? `最新 ckpt ${ckpts[0].file} (${fmtBytes(ckpts[0].size_bytes)})` : "",
        ds ? `实测 ${fmtTokens(ds.train_tokens)} train / ${fmtTokens(ds.val_tokens)} val` : "",
      ].filter(Boolean).join(" · ");

      return `
        <article class="exp-card ${st.cls}">
          <div class="exp-card-content">
            <div class="exp-head">
              <div class="exp-meta">
                <span class="badge ${st.cls}">${escapeHtml(st.label)}</span>
                <span class="exp-date mono" title="创建日期">${escapeHtml(exp.created_at || "")}</span>
              </div>
              <${titleTag} class="exp-title">${escapeHtml(exp.name)}</${titleTag}>
            </div>

            <div class="exp-stats">
              <div>
                <div class="mini-stat-label">模型</div>
                <div class="mini-stat-val mono">${escapeHtml(modelSummary)}</div>
              </div>
              <div>
                <div class="mini-stat-label">Train Loss</div>
                <div class="mini-stat-val mono">${trainLoss !== undefined ? trainLoss.toFixed(3) : "—"}</div>
              </div>
              <div>
                <div class="mini-stat-label">Val Loss</div>
                <div class="mini-stat-val mono">${valLoss !== undefined ? valLoss.toFixed(3) : "—"}</div>
              </div>
              <div>
                <div class="mini-stat-label">${tokPerSec ? "吞吐" : "LR"}</div>
                <div class="mini-stat-val mono">${tokPerSec ? fmtTokens(tokPerSec) + "/s" : (curLr !== undefined ? curLr.toExponential(1) : "—")}</div>
              </div>
            </div>

            ${progressHtml}
            ${mixHtml}
          </div>

          <details class="exp-more" data-exp-detail="${escapeHtml(exp.id)}"${expanded.has(String(exp.id)) ? " open" : ""}>
            <summary>实验详情</summary>
            <div class="exp-detail-meta muted mono">${escapeHtml(detailMeta)}</div>
            ${exp.notes ? `<p class="exp-notes">${escapeHtml(exp.notes)}</p>` : ""}
            ${exp.command ? `
              <div class="cmd-box mono">
                <span class="cmd-text">${escapeHtml(exp.command)}</span>
                <button class="btn btn-ghost cmd-copy-btn" data-copy-text="${escapeHtml(exp.command)}">复制</button>
              </div>` : ""}
          </details>

          <div class="exp-foot">
            ${run ? `<button class="btn btn-sm btn-ghost" data-jump-run="${escapeHtml(run.id)}">查看曲线</button>` : ""}
            ${exp.log_file ? `<button class="btn btn-sm btn-ghost" data-jump-log="${escapeHtml(exp.log_file)}">看日志</button>` : ""}
            <span class="exp-foot-spacer"></span>
            <button class="btn btn-sm btn-ghost" data-edit-exp="${escapeHtml(exp.id)}">编辑</button>
            <button class="btn btn-sm btn-danger-ghost" data-del-exp="${escapeHtml(exp.id)}">删除</button>
          </div>
        </article>`;
    };

    if (!groupByStatus) {
      const gridClass = state.statusFilter === "running" ? "exp-grid exp-grid-running" : "exp-grid";
      container.innerHTML = `<div class="${gridClass}">${filtered.map(renderCard).join("")}</div>`;
      return;
    }

    const groups = [
      { key: "running", label: "进行中", items: running },
      { key: "other", label: "其他实验", items: filtered.filter((exp) => exp.status !== "running") },
    ];
    container.innerHTML = groups.filter(({ items }) => items.length > 0).map(({ key, label, items }) => `
      <section class="experiment-group" aria-labelledby="exp-group-${key}">
        <div class="experiment-group-head">
          <h3 id="exp-group-${key}">${label}</h3>
          <span class="muted mono">${items.length} 条</span>
        </div>
        <div class="exp-grid${key === "running" ? " exp-grid-running" : ""}">${items.map(renderCard).join("")}</div>
      </section>`).join("");
  }

  // ==================== Tab 2: 实时曲线与 Canvas 绘图 ====================
  function deriveRunGroups(runs) {
    // 按实验/模型分组曲线源：TB 目录取 ckpt 子目录名，日志按 train-<name>.log 命名推断，
    // 并用 experiments.json 的 ckpt_group / log_file 绑定补充展示名与状态
    const exps = state.overview?.experiments || [];
    const expByGroup = new Map();
    const logToGroup = new Map();
    exps.forEach((e) => {
      if (e.ckpt_group) expByGroup.set(String(e.ckpt_group).toLowerCase(), e);
    });
    exps.forEach((e) => {
      if (e.ckpt_group && e.log_file) logToGroup.set(e.log_file, String(e.ckpt_group).toLowerCase());
    });
    const expOrder = new Map(exps.map((e, i) => [e.id, i]));

    const specialMeta = {
      "data-prep": { sub: "prepare_mixture / decontaminate 输出", order: 900 },
      root: { sub: "直接位于 ckpt 根目录", order: 910 },
      other: { sub: "未识别归属的日志", order: 990 },
    };

    const groupKeyOf = (r) => {
      if (r.source_type === "tensorboard") {
        if (!r.name.includes("/")) return "root";
        const seg = r.name.split("/tb/")[0];
        return (seg.includes("/") ? seg.split("/")[0] : seg).toLowerCase() || "root";
      }
      if (logToGroup.has(r.name)) return logToGroup.get(r.name);
      const m = r.name.match(/^train[-_](.+)\.log$/i);
      if (m) return m[1].toLowerCase();
      if (/^prepare/i.test(r.name)) return "data-prep";
      return "other";
    };

    const groups = new Map();
    runs.forEach((r) => {
      const key = groupKeyOf(r);
      if (!groups.has(key)) {
        const exp = expByGroup.get(key);
        let sub = "", order = 950, status = "";
        if (exp) {
          sub = exp.model_tag || exp.name;
          order = expOrder.has(exp.id) ? expOrder.get(exp.id) : 950;
          status = exp.status;
        } else if (specialMeta[key]) {
          sub = specialMeta[key].sub;
          order = specialMeta[key].order;
        }
        groups.set(key, { key, label: key, sub, order, status, runs: [] });
      }
      groups.get(key).runs.push(r);
    });

    return Array.from(groups.values()).sort(
      (a, b) => a.order - b.order || a.key.localeCompare(b.key)
    );
  }

  function renderRunsSidebar() {
    const runs = state.overview?.runs || [];
    const q = ($("run-search").value || "").trim().toLowerCase();
    const filtered = q ? runs.filter((r) => r.name.toLowerCase().includes(q)) : runs;
    $("runs-count").textContent = String(runs.length);

    if (filtered.length === 0) {
      $("runs-list").innerHTML = `<p class="inline-empty muted">${q ? "没有匹配的数据源。" : "未扫描到 tfevents 或训练日志。"}</p>`;
      return;
    }

    const groups = deriveRunGroups(filtered);
    $("runs-list").innerHTML = groups.map((g) => {
      const collapsed = state.collapsedGroups.has(g.key);
      const allSel = g.runs.every((r) => state.selectedRuns.has(r.id));
      const st = g.status ? (STATUS_META[g.status] || null) : null;

      const items = g.runs.map((r) => {
        const checked = state.selectedRuns.has(r.id);
        const color = runColor(r.id);
        const loss = r.latest?.["train/loss"]?.value;
        const typeLabel = r.source_type === "tensorboard" ? "TB" : "LOG";
        return `
          <button class="run-item ${checked ? "selected" : ""}" aria-pressed="${checked}" data-toggle-run="${escapeHtml(r.id)}">
            <span class="run-color" style="background:${color}"></span>
            <span class="run-info">
              <span class="run-name">${escapeHtml(r.name)}</span>
              <span class="run-meta mono">
                [${typeLabel}] ${r.point_count > 0 ? `step ${fmtNum(r.max_step)} · ${r.point_count} pts` : "暂无标量"}
                ${loss !== undefined ? `<br/>loss ${loss.toFixed(4)} · ${fmtTime(r.updated_at)}` : `<br/>${fmtTime(r.updated_at)}`}
              </span>
            </span>
          </button>`;
      }).join("");

      return `
        <div class="run-group ${collapsed ? "collapsed" : ""}">
          <div class="run-group-head">
            <button class="chevron" data-group-collapse="${escapeHtml(g.key)}" title="展开 / 折叠">▼</button>
            <div class="run-group-title" data-group-collapse="${escapeHtml(g.key)}">
              <span class="run-group-name mono">${escapeHtml(g.label)}</span>
              ${g.sub ? `<span class="run-group-sub">${escapeHtml(g.sub)}</span>` : ""}
            </div>
            ${st ? `<span class="badge ${st.cls}">${st.label}</span>` : ""}
            <span class="badge mono" title="该分组下曲线源数量">${g.runs.length}</span>
            <button class="btn btn-sm btn-ghost group-toggle-btn" data-group-toggle-all="${escapeHtml(g.key)}">${allSel ? "全不选" : "全选"}</button>
          </div>
          <div class="run-group-body">${items}</div>
        </div>`;
    }).join("");
  }

  async function refreshSelectedRunSeries() {
    const ids = Array.from(state.selectedRuns);
    await Promise.all(ids.map(async (id) => {
      try {
        const res = await apiGet(`/api/run?id=${encodeURIComponent(id)}&max_points=1000`);
        state.runSeriesCache.set(id, res);
      } catch {
        // ignore missing
      }
    }));

    // 收集所有可用 tag
    const tagSet = new Set();
    ids.forEach((id) => {
      const entry = state.runSeriesCache.get(id);
      if (entry && entry.series) {
        Object.keys(entry.series).forEach((t) => tagSet.add(t));
      }
    });
    const preferredOrder = ["train/loss", "val/loss", "train/lr", "train/grad_norm", "train/tokens_per_sec"];
    const tags = Array.from(tagSet).sort((a, b) => {
      const ia = preferredOrder.indexOf(a);
      const ib = preferredOrder.indexOf(b);
      if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      return a.localeCompare(b);
    });

    if (tags.length > 0 && !tags.includes(state.activeTag)) {
      state.activeTag = tags[0];
    }

    $("tag-pills").innerHTML = tags.length > 0
      ? tags.map((t) => `<button class="chip ${t === state.activeTag ? "active" : ""}" data-select-tag="${escapeHtml(t)}">${escapeHtml(t)}</button>`).join("")
      : `<span class="muted" style="font-size:12px;">等待指标数据...</span>`;

    drawChart();
    renderSeriesStats();
  }

  function applyEma(points, weight) {
    if (!weight || weight <= 0) return points.map((p) => p.value);
    let last = points[0].value;
    return points.map((p, idx) => {
      if (idx === 0) return last;
      last = last * weight + (1 - weight) * p.value;
      return last;
    });
  }

  function getActiveSeriesList() {
    const runs = state.overview?.runs || [];
    const out = [];
    for (const id of state.selectedRuns) {
      const cached = state.runSeriesCache.get(id);
      const pts = cached?.series?.[state.activeTag];
      if (!pts || pts.length === 0) continue;
      const meta = runs.find((r) => r.id === id);
      const smoothed = applyEma(pts, state.smooth);
      out.push({
        id,
        name: meta ? meta.name : id,
        color: runColor(id),
        points: pts,
        smoothed,
      });
    }
    return out;
  }

  function showChartEmpty(title, description) {
    $("chart-empty-title").textContent = title;
    $("chart-empty-desc").textContent = description;
    $("chart-empty").classList.remove("hidden");
    $("chart-tooltip").classList.add("hidden");
    $("btn-export-png").disabled = true;
    state.plotBox = null;
  }

  function drawChart() {
    const canvas = $("metrics-canvas");
    const wrap = $("canvas-wrap");
    const emptyEl = $("chart-empty");
    const seriesList = getActiveSeriesList();

    const dpr = window.devicePixelRatio || 1;
    const width = wrap.clientWidth;
    const height = wrap.clientHeight;
    if (!width || !height) return;

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const styles = getComputedStyle(document.documentElement);
    const bgColor = styles.getPropertyValue("--chart-bg").trim();
    const gridColor = styles.getPropertyValue("--chart-grid").trim();
    const textColor = styles.getPropertyValue("--text-muted").trim();

    if (seriesList.length === 0) {
      showChartEmpty("暂无可绘制的标量曲线", "启动训练或勾选已有数据源后，曲线将在这里显示。");
      return;
    }

    const pad = { top: 25, right: 30, bottom: 37, left: 67 };
    const pw = width - pad.left - pad.right;
    const ph = height - pad.top - pad.bottom;

    // 计算坐标范围
    let xMin = Infinity, xMax = -Infinity;
    let yMin = Infinity, yMax = -Infinity;

    for (const s of seriesList) {
      for (let i = 0; i < s.points.length; i++) {
        const step = s.points[i].step;
        if (state.zoomX && (step < state.zoomX[0] || step > state.zoomX[1])) continue;
        if (step < xMin) xMin = step;
        if (step > xMax) xMax = step;
        const vals = state.showRaw ? [s.points[i].value, s.smoothed[i]] : [s.smoothed[i]];
        for (const v of vals) {
          if (state.logY && v <= 0) continue;
          const tv = state.logY ? Math.log10(v) : v;
          if (tv < yMin) yMin = tv;
          if (tv > yMax) yMax = tv;
        }
      }
    }

    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) {
      if (state.zoomX) {
        state.zoomX = null;
        return drawChart();
      }
      showChartEmpty("当前坐标轴下没有可绘制的数据", "对数坐标轴只显示正数，可关闭「对数 Y 轴」查看原始尺度。");
      return;
    }
    emptyEl.classList.add("hidden");
    $("btn-export-png").disabled = false;
    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, width, height);
    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    if (yMin === yMax) { yMin -= 0.5; yMax += 0.5; }
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad;
    yMax += yPad;

    const xToPx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * pw;
    const yToPx = (v) => {
      const tv = state.logY ? Math.log10(Math.max(1e-12, v)) : v;
      return pad.top + ph - ((tv - yMin) / (yMax - yMin)) * ph;
    };

    state.plotBox = { pad, pw, ph, xMin, xMax, yMin, yMax, xToPx, yToPx };

    // 网格与坐标刻度
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.font = `11px ${styles.getPropertyValue("--font-mono").trim() || "monospace"}`;
    ctx.fillStyle = textColor;

    const yTicks = 5;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const t = yMin + (i / yTicks) * (yMax - yMin);
      const py = pad.top + ph - (i / yTicks) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      const rawVal = state.logY ? Math.pow(10, t) : t;
      ctx.fillText(fmtMetric(rawVal, state.activeTag), pad.left - 8, py);
    }

    const xTicks = Math.max(2, Math.min(6, Math.floor(pw / 82)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= xTicks; i++) {
      const xv = xMin + (i / xTicks) * (xMax - xMin);
      const px = pad.left + (i / xTicks) * pw;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      ctx.fillText(fmtNum(Math.round(xv)), px, pad.top + ph + 8);
    }

    // 裁剪绘图区域
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, pw, ph);
    ctx.clip();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    for (const s of seriesList) {
      // 原值浅色折线
      if (state.showRaw && state.smooth > 0) {
        ctx.beginPath();
        ctx.strokeStyle = s.color;
        ctx.globalAlpha = 0.24;
        ctx.lineWidth = 1.2;
        let started = false;
        for (let i = 0; i < s.points.length; i++) {
          const v = s.points[i].value;
          if (state.logY && v <= 0) continue;
          const px = xToPx(s.points[i].step);
          const py = yToPx(v);
          if (!started) { ctx.moveTo(px, py); started = true; }
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      // 平滑主折线
      ctx.beginPath();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      let started = false;
      for (let i = 0; i < s.points.length; i++) {
        const v = s.smoothed[i];
        if (state.logY && v <= 0) continue;
        const px = xToPx(s.points[i].step);
        const py = yToPx(v);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      if (s.points.length === 1 && started) {
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(xToPx(s.points[0].step), yToPx(s.smoothed[0]), 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 拖拽缩放高亮框
    if (state.dragStartX !== null && state.dragCurrentX !== null) {
      const x1 = Math.min(state.dragStartX, state.dragCurrentX);
      const x2 = Math.max(state.dragStartX, state.dragCurrentX);
      ctx.fillStyle = styles.getPropertyValue("--chart-selection").trim();
      ctx.fillRect(x1, pad.top, x2 - x1, ph);
      ctx.strokeStyle = styles.getPropertyValue("--accent").trim();
      ctx.strokeRect(x1, pad.top, x2 - x1, ph);
    }

    // 悬浮十字线与圆点
    if (state.hoverStep !== null) {
      const hx = xToPx(state.hoverStep);
      ctx.strokeStyle = textColor;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      for (const s of seriesList) {
        const idx = findNearestIdx(s.points, state.hoverStep);
        if (idx === -1) continue;
        const py = yToPx(s.smoothed[idx]);
        const px = xToPx(s.points[idx].step);
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  function findNearestIdx(points, targetStep) {
    if (!points.length) return -1;
    let lo = 0, hi = points.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (points[mid].step < targetStep) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(points[lo - 1].step - targetStep) < Math.abs(points[lo].step - targetStep)) {
      return lo - 1;
    }
    return lo;
  }

  function renderSeriesStats() {
    const list = getActiveSeriesList();
    const box = $("series-stats");
    if (list.length === 0) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = list.map((s) => {
      const last = s.points[s.points.length - 1];
      let minVal = Infinity, minStep = 0;
      for (const p of s.points) {
        if (p.value < minVal) { minVal = p.value; minStep = p.step; }
      }
      return `
        <div class="stat-card">
          <div class="stat-card-head">
            <span class="run-color" style="background:${s.color}; margin-top:0"></span>
            <span>${escapeHtml(s.name)}</span>
          </div>
          <div class="stat-kv mono">
            <div><span class="muted" style="display:block;font-size:11px;">最新 Step</span><b>${fmtNum(last.step)}</b></div>
            <div><span class="muted" style="display:block;font-size:11px;">最新值</span><b>${fmtMetric(last.value, state.activeTag)}</b></div>
            <div><span class="muted" style="display:block;font-size:11px;">历史最低</span><b>${fmtMetric(minVal, state.activeTag)}</b> <span class="muted" style="font-size:10px;">@${fmtNum(minStep)}</span></div>
          </div>
        </div>`;
    }).join("");
  }

  // ==================== Tab 3: 配置与数据包 ====================
  function renderConfigsAndDatasets() {
    const { configs, datasets } = state.overview;
    const tbody = $("configs-tbody");
    if (configs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted">未在配置目录找到 *.json 文件。</td></tr>`;
    } else {
      tbody.innerHTML = configs.map((c) => {
        const t = c.train || {};
        return `
          <tr>
            <td>
              <b class="mono">${escapeHtml(c.name)}</b>
              ${c.comment ? `<div class="muted" style="font-size:11.5px; white-space:normal; max-width:300px;">${escapeHtml(c.comment)}</div>` : ""}
            </td>
            <td class="mono">${c.nlayers}L × ${c.d_model}d × ${c.n_head}H</td>
            <td class="mono">${fmtNum(c.vcb_sz)} / ${c.n_ctx}</td>
            <td class="mono"><b>${fmtParams(c.estimated_params)}</b></td>
            <td class="mono">${t.max_lr ? Number(t.max_lr).toExponential(1) : "—"} / ${t.min_lr ? Number(t.min_lr).toExponential(1) : "—"}</td>
            <td class="mono">${fmtNum(t.warmup_steps)} / ${fmtNum(t.total_steps)}</td>
            <td class="mono">${fmtNum(t.batch_tokens)} (mb=${t.micro_batch ?? "—"})</td>
            <td class="mono"><b>${fmtTokens(c.total_tokens)}</b></td>
            <td><span class="badge mono">${escapeHtml(t.dtype || "fp32")}</span></td>
          </tr>`;
      }).join("");
    }

    const dsGrid = $("datasets-grid");
    if (datasets.length === 0) {
      dsGrid.innerHTML = `<p class="inline-empty muted">当前目录未扫描到数据包 <code>meta.json</code>。</p>`;
    } else {
      dsGrid.innerHTML = datasets.map((d) => `
        <div class="dataset-card">
          <div class="dataset-head">
            <span class="dataset-name mono">${escapeHtml(d.name)}</span>
            <span class="badge mono">${fmtBytes(d.train_bytes + d.val_bytes)}</span>
          </div>
          <div class="muted mono" style="font-size:12px; margin-bottom:10px;">
            train ${fmtTokens(d.train_tokens)} · val ${fmtTokens(d.val_tokens)} · ${escapeHtml(d.tokenizer)} · 更新 ${fmtTime(d.updated_at)}
          </div>
          <div class="mix-bar">
            ${d.sources.map((s, idx) => `<div style="width:${(s.ratio * 100).toFixed(1)}%;background:${PALETTE[idx % PALETTE.length]}"></div>`).join("")}
          </div>
          <div class="mix-legend">
            ${d.sources.map((s, idx) => `
              <span class="mix-item">
                <span class="mix-swatch" style="background:${PALETTE[idx % PALETTE.length]}"></span>
                ${escapeHtml(s.name)} <b class="mono">${(s.ratio * 100).toFixed(1)}%</b> (${fmtTokens(s.tokens)})
                ${s.exhausted ? `<span class="badge status-paused">已耗尽</span>` : ""}
              </span>`).join("")}
          </div>
        </div>`).join("");
    }
  }

  // ==================== 评测选项卡 ====================
  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return (v * 100).toFixed(1) + "%";
  }

  function metricLabel(k) {
    return k.replace(",none", "");
  }

  function pickPrimaryMetric(metrics) {
    const pref = ["acc_norm", "exact_match,strict-match", "exact_match", "acc"];
    for (const p of pref) {
      if (p in metrics) return p;
    }
    return Object.keys(metrics)[0];
  }

  function prettyRunLabel(label) {
    const m = label.match(/checkpoint[_-]?(\d+)/i);
    if (m) return { text: `ckpt ${fmtNum(Number(m[1]))}`, step: Number(m[1]) };
    if (label.startsWith("__") || label.length > 28) return { text: "latest", step: null };
    return { text: label, step: null };
  }

  function buildEvalColumns(ev, modelNames) {
    // 列 = 模型 × 运行（checkpoint 等）；同一模型按 step 升序排，无 step 的按时间排最后
    const cols = [];
    modelNames.forEach((m) => {
      const runInfo = new Map();
      const tasks = ev.models[m].tasks || {};
      Object.values(tasks).forEach((tr) => {
        Object.entries(tr.runs || {}).forEach(([run, rec]) => {
          const cur = runInfo.get(run) || { mtime: 0, taskCount: 0 };
          cur.mtime = Math.max(cur.mtime, rec.mtime || 0);
          cur.taskCount += 1;
          runInfo.set(run, cur);
        });
      });
      Array.from(runInfo.entries()).forEach(([run, info]) => {
        const p = prettyRunLabel(run);
        cols.push({ model: m, run, text: p.text, step: p.step, mtime: info.mtime, taskCount: info.taskCount });
      });
    });
    cols.sort(
      (a, b) =>
        a.model.localeCompare(b.model) ||
        (a.step ?? Infinity) - (b.step ?? Infinity) ||
        a.mtime - b.mtime
    );
    return cols;
  }

  function renderEvals(models, cols) {
    // 表 1：评测集说明（静态元数据）
    $("eval-sets-tbody").innerHTML = EVAL_SETS.map((s) => `
      <tr>
        <td><b class="mono">${escapeHtml(s.key)}</b><div class="muted" style="font-size:12px;">${escapeHtml(s.name)}</div></td>
        <td>${escapeHtml(s.group)}</td>
        <td>${escapeHtml(s.format)}</td>
        <td class="mono">${escapeHtml(s.shot)}</td>
        <td class="mono">${escapeHtml(s.metric)}</td>
        <td class="mono">${fmtNum(s.n)}</td>
        <td class="muted" style="white-space:normal; min-width:240px; max-width:360px;">${escapeHtml(s.note)}</td>
      </tr>`).join("");

    // 表 2：模型成绩（自动扫描 lm-eval 结果目录）
    const ev = state.overview?.eval_results || {};

    if (!ev.available) {
      $("eval-results-hint").textContent =
        `未找到评测结果目录（${ev.results_dir || "未配置"}）——lm-eval 跑完后会自动汇总到这里`;
    } else {
      $("eval-results-hint").textContent =
        `结果目录: ${ev.results_dir} · ${models.length} 个模型 · 每列对应一次 checkpoint 评测 · 高亮显示该行最高分`;
    }

    if (models.length === 0) {
      $("eval-scores-thead").innerHTML = "";
      $("eval-scores-tbody").innerHTML = `
        <tr><td class="muted" style="white-space:normal;">
          暂无评测结果。启动 lm-eval 并指定输出目录（例如
          <code>python -m lm_eval ... --output_path /workspace/chenyu/code/handmake/results/&lt;模型名&gt;/&lt;checkpoint_N&gt;</code>）后，
          新建对应子目录存放 <code>results_*.json</code>，刷新即可自动展示。
        </td></tr>`;
      return;
    }

    // 行 = 元数据评测集 + 结果中额外发现的任务（如 minerva_math 子科目）
    const discovered = new Set();
    models.forEach((m) => Object.keys(ev.models[m].tasks || {}).forEach((t) => discovered.add(t)));
    const extra = Array.from(discovered)
      .filter((t) => !EVAL_SETS.some((s) => s.key === t))
      .sort();
    const rows = [
      ...EVAL_SETS.map((s) => ({ key: s.key, meta: s })),
      ...extra.map((k) => ({
        key: k,
        meta: {
          name: k.startsWith("minerva_math_") ? `MATH 子科目 · ${k.replace("minerva_math_", "")}` : "",
          group: k.startsWith("minerva_math_") ? "组3 · 数学" : "其他任务",
          metric: "—", shot: "—",
        },
      })),
    ];

    // 列 = 模型 × checkpoint 运行
    const cellOf = (col, key) => {
      const tr = ev.models[col.model].tasks?.[key];
      const rec = tr?.runs?.[col.run];
      if (!rec) return null;
      const p = pickPrimaryMetric(rec.metrics);
      return { rec, p, v: rec.metrics[p] };
    };

    $("eval-scores-thead").innerHTML = `
      <tr>
        <th>评测集</th>
        ${cols.map((c) => `
          <th>
            ${escapeHtml(c.model)}${cols.some((x) => x.model === c.model && x !== c) || c.text !== "latest" ? `<span class="muted" style="font-weight:400;"> · ${escapeHtml(c.text)}</span>` : ""}
            <div class="muted" style="font-size:11px; font-weight:400;">${fmtTime(c.mtime)} · ${c.taskCount} 项</div>
          </th>`).join("")}
      </tr>`;

    $("eval-scores-tbody").innerHTML = rows.map(({ key, meta }) => {
      const cells = cols.map((c) => {
        const hit = cellOf(c, key);
        if (!hit) return `<td class="muted">—</td>`;
        const others = Object.entries(hit.rec.metrics)
          .filter(([k]) => k !== hit.p)
          .slice(0, 3)
          .map(([k, v]) => `${escapeHtml(metricLabel(k))} ${fmtPct(v)}`)
          .join(" · ");
        return { v: hit.v, html: `
          <td class="mono">
            <div class="score-main">${fmtPct(hit.v)}</div>
            <div class="muted score-sub">${escapeHtml(metricLabel(hit.p))}${others ? `<br/>${others}` : ""}</div>
          </td>` };
      });
      let bestIdx = -1;
      {
        let best = -Infinity;
        cells.forEach((c, i) => {
          if (c && typeof c === "object" && c.v > best) {
            best = c.v;
            bestIdx = i;
          }
        });
        // 只有一列时不需要高亮
        if (cols.length < 2) bestIdx = -1;
      }
      const rendered = cells.map((c, i) =>
        typeof c === "object" ? c.html.replace("score-main", i === bestIdx ? "score-main score-best" : "score-main") : c
      ).join("");
      return `
        <tr>
          <td>
            <b class="mono">${escapeHtml(key)}</b>
            ${meta.name ? `<div class="muted" style="font-size:12px;">${escapeHtml(meta.name)}</div>` : ""}
            <div class="muted" style="font-size:11px;">${escapeHtml(meta.group)}</div>
          </td>
          ${rendered}
        </tr>`;
    }).join("");
  }

  // ==================== Tab 4: GPU、日志与路径 ====================
  function renderGpuAndPaths() {
    const { gpu, server } = state.overview;
    const gpuGrid = $("gpu-grid");
    $("gpu-updated-at").textContent = gpu.available
      ? `最近采样：${fmtTime(gpu.checked_at)} · 主机 ${server.hostname}`
      : `当前主机（${server.hostname}）未检测到 nvidia-smi`;

    if (!gpu.available || gpu.gpus.length === 0) {
      gpuGrid.innerHTML = `<p class="inline-empty muted">暂无 GPU 采样数据。</p>`;
    } else {
      gpuGrid.innerHTML = gpu.gpus.map((g) => {
        const memGb = (g.mem_used_mb / 1024).toFixed(1);
        const totGb = (g.mem_total_mb / 1024).toFixed(0);
        const fillColor = g.mem_pct > 85 ? "var(--danger)" : (g.mem_pct > 40 ? "var(--warn)" : "var(--ok)");
        return `
          <div class="gpu-card">
            <div class="gpu-head">
              <span class="mono">GPU ${g.index} · ${escapeHtml(g.name)}</span>
              <span class="mono">${g.temp_c}°C</span>
            </div>
            <div class="progress-meta mono">
              <span>显存 ${memGb} / ${totGb} GB (${g.mem_pct}%)</span>
              <span>算力 ${g.util_pct}%</span>
            </div>
            <div class="progress-bar">
              <div class="progress-fill" style="width:${g.mem_pct}%; background:${fillColor}"></div>
            </div>
          </div>`;
      }).join("");
    }

    const labels = {
      configs_dir: "模型配置目录 (configs_dir)",
      data_dir: "数据包根目录 (data_dir)",
      ckpt_dir: "Checkpoint & TB 目录 (ckpt_dir)",
      logs_dir: "日志目录 (logs_dir)",
      results_dir: "lm-eval 评测结果目录 (results_dir)",
      experiments_file: "实验记录文件 (experiments_file)",
    };
    $("paths-grid").innerHTML = Object.entries(server.paths || {}).map(([k, v]) => `
      <div class="path-row">
        <span class="path-key">${labels[k] || k}</span>
        <span>${escapeHtml(v)}</span>
      </div>`).join("");
  }

  function syncLogSelector() {
    const logs = state.overview.logs || [];
    const sel = $("log-select");
    const prev = state.selectedLog || sel.value;
    if (logs.length === 0) {
      sel.innerHTML = `<option value="">(未找到 *.log)</option>`;
      state.selectedLog = "";
      return;
    }
    sel.innerHTML = logs.map((l) => `<option value="${escapeHtml(l.name)}">${escapeHtml(l.name)} (${fmtBytes(l.size_bytes)})</option>`).join("");
    if (prev && logs.some((l) => l.name === prev)) {
      sel.value = prev;
      state.selectedLog = prev;
    } else {
      state.selectedLog = logs[0].name;
      sel.value = state.selectedLog;
    }
  }

  async function loadLogContent() {
    if (!state.selectedLog) {
      $("log-viewer").textContent = "未找到日志文件。";
      return;
    }
    const lines = $("log-lines").value || 150;
    try {
      const data = await apiGet(`/api/log?name=${encodeURIComponent(state.selectedLog)}&lines=${lines}`);
      state.rawLogLines = data.lines || [];
      $("log-path-label").textContent = `${data.path} · ${fmtBytes(data.size_bytes)} · 更新于 ${fmtTime(data.updated_at)}`;
      renderFilteredLog();
    } catch (err) {
      $("log-viewer").textContent = "读取日志失败：" + err.message;
    }
  }

  function renderFilteredLog() {
    const kw = ($("log-filter").value || "").trim().toLowerCase();
    const lines = kw
      ? state.rawLogLines.filter((l) => l.toLowerCase().includes(kw))
      : state.rawLogLines;
    const viewer = $("log-viewer");
    viewer.textContent = lines.length > 0 ? lines.join("\n") : "(无匹配日志行)";
    viewer.scrollTop = viewer.scrollHeight;
  }

  // ==================== 实验弹窗 CRUD ====================
  function populateModalSelects(exp) {
    const { configs, datasets, runs, logs } = state.overview;
    const fill = (id, opts, current) => {
      const el = $(id);
      const list = [{ value: "", label: "（不绑定）" }, ...opts];
      if (current && !list.some((o) => o.value === current)) {
        list.push({ value: current, label: `${current}（自定义）` });
      }
      el.innerHTML = list.map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`).join("");
      el.value = current || "";
    };
    fill("f-config", configs.map((c) => ({ value: c.name, label: `${c.name} (${fmtParams(c.estimated_params)})` })), exp?.config_file);
    fill("f-dataset", datasets.map((d) => ({ value: d.name, label: `${d.name} (${fmtTokens(d.train_tokens)})` })), exp?.dataset_pack);
    fill("f-run", runs.map((r) => ({ value: r.id, label: `[${r.source_type === "tensorboard" ? "TB" : "LOG"}] ${r.name}` })), exp?.tb_run_id);
    fill("f-log-file", logs.map((l) => ({ value: l.name, label: l.name })), exp?.log_file);
  }

  function openExpModal(exp = null) {
    populateModalSelects(exp);
    $("modal-title").textContent = exp ? "编辑实验记录" : "记录新实验";
    $("f-id").value = exp?.id || "";
    $("f-name").value = exp?.name || "";
    $("f-status").value = exp?.status || "running";
    $("f-model-tag").value = exp?.model_tag || "";
    $("f-ckpt-group").value = exp?.ckpt_group || "";
    $("f-target-tokens").value = exp?.target_tokens_b ?? "";
    $("f-command").value = exp?.command || "";
    $("f-notes").value = exp?.notes || "";
    $("f-mix").value = (exp?.data_mix || []).map((m) => `${m.label}:${m.pct}`).join("\n");

    document.querySelectorAll("[data-eval]").forEach((inp) => {
      const k = inp.dataset.eval;
      inp.value = exp?.evals?.[k] || "";
    });
    $("exp-modal").classList.remove("hidden");
    $("f-name").focus();
  }

  function closeExpModal() {
    $("exp-modal").classList.add("hidden");
  }

  async function saveExpForm(e) {
    e.preventDefault();
    const mixLines = ($("f-mix").value || "").split("\n").map((s) => s.trim()).filter(Boolean);
    const data_mix = mixLines.map((line, idx) => {
      const parts = line.split(/[:：]/);
      const label = (parts[0] || "").trim();
      const pct = parseFloat(parts[1] || "0") || 0;
      return { label, pct, color: PALETTE[idx % PALETTE.length] };
    }).filter((m) => m.label);

    const evals = {};
    document.querySelectorAll("[data-eval]").forEach((inp) => {
      evals[inp.dataset.eval] = inp.value.trim();
    });

    const existing = (state.overview?.experiments || []).find((x) => x.id === $("f-id").value);
    const payload = {
      id: $("f-id").value || undefined,
      name: $("f-name").value.trim(),
      status: $("f-status").value,
      model_tag: $("f-model-tag").value.trim(),
      config_file: $("f-config").value,
      dataset_pack: $("f-dataset").value,
      tb_run_id: $("f-run").value,
      ckpt_group: $("f-ckpt-group").value.trim(),
      log_file: $("f-log-file").value,
      target_tokens_b: $("f-target-tokens").value ? parseFloat($("f-target-tokens").value) : null,
      data_mix,
      command: $("f-command").value.trim(),
      evals,
      notes: $("f-notes").value.trim(),
      created_at: existing?.created_at || undefined,
    };

    try {
      await apiSend("/api/experiments", "POST", payload);
      closeExpModal();
      await loadOverview(true);
      showToast("实验记录已写入云存储卷");
    } catch (err) {
      showToast("保存失败：" + err.message);
    }
  }

  // ==================== 事件绑定 ====================
  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".tab").forEach((button) => {
      const selected = button.dataset.tab === tab;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-selected", selected);
      button.tabIndex = selected ? 0 : -1;
    });
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tab}`));
    window.scrollTo(0, 0);
    if (tab === "metrics") {
      refreshSelectedRunSeries();
    } else if (tab === "logs") {
      loadLogContent();
    }
  }

  function bindEvents() {
    const tabs = Array.from(document.querySelectorAll(".tab"));
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      btn.addEventListener("keydown", (event) => {
        const index = tabs.indexOf(btn);
        const nextIndex = {
          ArrowLeft: (index + tabs.length - 1) % tabs.length,
          ArrowRight: (index + 1) % tabs.length,
          Home: 0,
          End: tabs.length - 1,
        }[event.key];
        if (nextIndex === undefined) return;
        event.preventDefault();
        tabs[nextIndex].focus();
        switchTab(tabs[nextIndex].dataset.tab);
      });
    });

    document.querySelectorAll("[data-jump-tab]").forEach((button) => {
      button.addEventListener("click", () => {
        const tab = button.dataset.jumpTab;
        switchTab(tab);
        $(`tab-${tab}`).focus();
      });
    });

    $("status-filters").addEventListener("click", (e) => {
      const btn = e.target.closest(".chip");
      if (!btn) return;
      state.statusFilter = btn.dataset.status;
      document.querySelectorAll("#status-filters .chip").forEach((c) => {
        c.classList.toggle("active", c === btn);
        c.setAttribute("aria-pressed", c === btn);
      });
      renderExperiments();
    });

    $("experiments-list").addEventListener("click", async (e) => {
      const copyBtn = e.target.closest("[data-copy-text]");
      if (copyBtn) {
        navigator.clipboard?.writeText(copyBtn.dataset.copyText);
        showToast("已复制启动命令");
        return;
      }
      const jumpRun = e.target.closest("[data-jump-run]");
      if (jumpRun) {
        state.selectedRuns.clear();
        state.selectedRuns.add(jumpRun.dataset.jumpRun);
        renderRunsSidebar();
        switchTab("metrics");
        return;
      }
      const jumpLog = e.target.closest("[data-jump-log]");
      if (jumpLog) {
        state.selectedLog = jumpLog.dataset.jumpLog;
        $("log-select").value = state.selectedLog;
        switchTab("logs");
        return;
      }
      const editBtn = e.target.closest("[data-edit-exp]");
      if (editBtn) {
        const exp = state.overview.experiments.find((x) => x.id === editBtn.dataset.editExp);
        if (exp) openExpModal(exp);
        return;
      }
      const delBtn = e.target.closest("[data-del-exp]");
      if (delBtn) {
        const id = delBtn.dataset.delExp;
        if (!confirm("确定删除这条实验记录？删除会同步更新云存储卷中的 experiments.json。")) return;
        try {
          await apiSend(`/api/experiments/${encodeURIComponent(id)}`, "DELETE");
          await loadOverview(true);
          showToast("已删除实验记录");
        } catch (err) {
          showToast("删除失败：" + err.message);
        }
      }
    });

    $("runs-list").addEventListener("click", (e) => {
      const collapseTarget = e.target.closest("[data-group-collapse]");
      if (collapseTarget) {
        const key = collapseTarget.dataset.groupCollapse;
        if (state.collapsedGroups.has(key)) state.collapsedGroups.delete(key);
        else state.collapsedGroups.add(key);
        localStorage.setItem(
          "pretrain-lab-collapsed-groups",
          JSON.stringify(Array.from(state.collapsedGroups))
        );
        renderRunsSidebar();
        return;
      }

      const allBtn = e.target.closest("[data-group-toggle-all]");
      if (allBtn) {
        const groupEl = allBtn.closest(".run-group");
        const ids = Array.from(groupEl.querySelectorAll("[data-toggle-run]")).map(
          (el) => el.dataset.toggleRun
        );
        const allSel = ids.every((id) => state.selectedRuns.has(id));
        ids.forEach((id) => (allSel ? state.selectedRuns.delete(id) : state.selectedRuns.add(id)));
        state.zoomX = null;
        renderRunsSidebar();
        refreshSelectedRunSeries();
        return;
      }

      const item = e.target.closest("[data-toggle-run]");
      if (!item) return;
      const id = item.dataset.toggleRun;
      if (state.selectedRuns.has(id)) state.selectedRuns.delete(id);
      else state.selectedRuns.add(id);
      state.zoomX = null;
      renderRunsSidebar();
      refreshSelectedRunSeries();
    });

    $("run-search").addEventListener("input", renderRunsSidebar);

    $("tag-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-select-tag]");
      if (!btn) return;
      state.activeTag = btn.dataset.selectTag;
      state.zoomX = null;
      document.querySelectorAll("#tag-pills .chip").forEach((c) => c.classList.toggle("active", c === btn));
      drawChart();
      renderSeriesStats();
    });

    $("smooth-slider").addEventListener("input", (e) => {
      state.smooth = parseFloat(e.target.value);
      $("smooth-val").textContent = state.smooth.toFixed(2);
      drawChart();
    });

    $("toggle-raw").addEventListener("change", (e) => {
      state.showRaw = e.target.checked;
      drawChart();
    });

    $("toggle-log-y").addEventListener("change", (e) => {
      state.logY = e.target.checked;
      drawChart();
    });

    $("btn-reset-zoom").addEventListener("click", () => {
      state.zoomX = null;
      drawChart();
    });

    $("btn-export-png").addEventListener("click", () => {
      const filename = `${state.activeTag.replace(/\W+/g, "_")}.png`;
      $("metrics-canvas").toBlob((png) => {
        if (!png) {
          showToast("无法生成 PNG 图像");
          return;
        }
        const link = document.createElement("a");
        const url = URL.createObjectURL(png);
        link.download = filename;
        link.href = url;
        link.hidden = true;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
      }, "image/png");
    });

    // Canvas 悬浮与拖拽缩放
    const canvas = $("metrics-canvas");
    canvas.addEventListener("mousedown", (e) => {
      if (!state.plotBox) return;
      const rect = canvas.getBoundingClientRect();
      state.dragStartX = e.clientX - rect.left;
      state.dragCurrentX = state.dragStartX;
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!state.plotBox) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const { pad, pw, xMin, xMax } = state.plotBox;

      if (state.dragStartX !== null) {
        state.dragCurrentX = Math.max(pad.left, Math.min(pad.left + pw, mx));
        drawChart();
        return;
      }

      if (mx < pad.left || mx > pad.left + pw) {
        state.hoverStep = null;
        $("chart-tooltip").classList.add("hidden");
        drawChart();
        return;
      }

      const step = xMin + ((mx - pad.left) / pw) * (xMax - xMin);
      state.hoverStep = step;
      drawChart();

      const list = getActiveSeriesList();
      const rows = list.map((s) => {
        const idx = findNearestIdx(s.points, step);
        if (idx === -1) return "";
        const pt = s.points[idx];
        return `<div style="display:flex;align-items:center;gap:6px;margin-top:4px;">
          <span style="width:8px;height:8px;border-radius:2px;background:${s.color};flex-shrink:0"></span>
          <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px;">${escapeHtml(s.name)}</span>
          <b class="mono">${fmtMetric(s.smoothed[idx], state.activeTag)}</b>
          ${state.smooth > 0 ? `<span class="mono" style="opacity:.65;font-size:11px;">(${fmtMetric(pt.value, state.activeTag)})</span>` : ""}
        </div>`;
      }).join("");

      const tip = $("chart-tooltip");
      tip.innerHTML = `<div class="mono" style="font-size:11px;opacity:.75;">Step ~${fmtNum(Math.round(step))} · ${escapeHtml(state.activeTag)}</div>${rows}`;
      tip.classList.remove("hidden");
      const tipW = tip.offsetWidth || 210;
      const left = mx + 14 + tipW > rect.width ? mx - tipW - 14 : mx + 14;
      const top = Math.max(10, Math.min(rect.height - tip.offsetHeight - 10, my - 12));
      tip.style.left = Math.max(8, left) + "px";
      tip.style.top = top + "px";
    });

    window.addEventListener("mouseup", () => {
      if (state.dragStartX !== null && state.dragCurrentX !== null && state.plotBox) {
        const { pad, pw, xMin, xMax } = state.plotBox;
        const x1 = Math.max(pad.left, Math.min(state.dragStartX, state.dragCurrentX));
        const x2 = Math.min(pad.left + pw, Math.max(state.dragStartX, state.dragCurrentX));
        if (x2 - x1 > 16) {
          const s1 = xMin + ((x1 - pad.left) / pw) * (xMax - xMin);
          const s2 = xMin + ((x2 - pad.left) / pw) * (xMax - xMin);
          state.zoomX = [s1, s2];
        }
      }
      state.dragStartX = null;
      state.dragCurrentX = null;
      drawChart();
    });

    canvas.addEventListener("mouseleave", () => {
      state.hoverStep = null;
      $("chart-tooltip").classList.add("hidden");
      drawChart();
    });

    canvas.addEventListener("dblclick", () => {
      state.zoomX = null;
      drawChart();
    });

    window.addEventListener("resize", () => {
      if (state.activeTab === "metrics") drawChart();
    });

    // 日志控件
    $("log-select").addEventListener("change", (e) => {
      state.selectedLog = e.target.value;
      loadLogContent();
    });
    $("log-lines").addEventListener("change", loadLogContent);
    $("log-filter").addEventListener("input", renderFilteredLog);
    $("btn-reload-log").addEventListener("click", loadLogContent);

    // 顶部按钮
    $("btn-refresh").addEventListener("click", () => loadOverview(false));
    $("btn-new-exp").addEventListener("click", () => openExpModal(null));
    $("modal-close").addEventListener("click", closeExpModal);
    $("modal-cancel").addEventListener("click", closeExpModal);
    $("exp-modal").addEventListener("click", (e) => {
      if (e.target === $("exp-modal")) closeExpModal();
    });
    $("exp-modal").addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeExpModal();
    });
    $("exp-form").addEventListener("submit", saveExpForm);

    $("lan-pill").addEventListener("click", () => {
      const url = $("lan-pill").dataset.copy || window.location.origin;
      navigator.clipboard?.writeText(url);
      showToast("已复制访问地址：" + url);
    });

    // 主题切换
    const applyTheme = (theme) => {
      document.documentElement.dataset.theme = theme;
      $("theme-label").textContent = theme === "dark" ? "亮色" : "暗色";
      localStorage.setItem("pretrain-lab-theme", theme);
      if (state.activeTab === "metrics") drawChart();
    };
    const savedTheme = localStorage.getItem("pretrain-lab-theme") || "light";
    applyTheme(savedTheme);
    $("btn-theme").addEventListener("click", () => {
      applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    });

    // 自动刷新倒计时
    state.timerId = setInterval(() => {
      if (!$("auto-refresh").checked) {
        $("refresh-countdown").textContent = "已暂停";
        return;
      }
      state.countdown -= 1;
      if (state.countdown <= 0) {
        state.countdown = state.refreshInterval;
        loadOverview(true);
      }
      $("refresh-countdown").textContent = `${state.countdown}s`;
    }, 1000);
  }

  bindEvents();
  loadOverview(true);
})();
