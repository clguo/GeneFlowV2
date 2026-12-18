/* GeneFlowV2 project page — all interactive bits, no dependencies (KaTeX optional). */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const T = "static/img/tiles/";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const el = (tag, attrs = {}, html) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (html != null) n.innerHTML = html;
    return n;
  };

  /* ------------------------------------------------------------------
     Data (from the paper's tables)
     ------------------------------------------------------------------ */
  const METRICS = [
    { key: "ifid",  name: "Inception FID", dir: -1, group: 0, fmt: 2 },
    { key: "ufid",  name: "UNI2-h FID",    dir: -1, group: 0, fmt: 2 },
    { key: "energy",name: "Spatial Energy",dir: +1, group: 0, fmt: 3 },
    { key: "cos",   name: "UNI2-h Cosine", dir: +1, group: 1, fmt: 3 },
    { key: "lpips", name: "LPIPS",         dir: -1, group: 1, fmt: 3 },
    { key: "feat",  name: "FeatDist",      dir: -1, group: 1, fmt: 2 },
    { key: "top5",  name: "Top-5@32 (%)",  dir: +1, group: 2, fmt: 2, delta: "pp" },
    { key: "mrr",   name: "MRR@32",        dir: +1, group: 2, fmt: 3, delta: "x" },
    { key: "pear",  name: "Gene Pearson",  dir: +1, group: 2, fmt: 3, delta: "abs" },
  ];
  const GROUPS = ["Distributional quality", "Paired morphological fidelity", "Image→RNA cycle consistency"];
  const MAIN = [
    { id: "c1",   label: "Xenium C1", gf: [31.11, 65.71, 0.813, 0.444, 0.409, 15.98, 15.40, 0.125, -0.002], v2: [27.33, 58.84, 0.951, 0.526, 0.409, 14.75, 53.14, 0.318, 0.222] },
    { id: "c2",   label: "Xenium C2", gf: [32.65, 43.50, 0.816, 0.633, 0.453, 15.40, 37.65, 0.246, 0.178],  v2: [32.90, 40.22, 0.836, 0.645, 0.452, 15.26, 48.52, 0.315, 0.255] },
    { id: "p1",   label: "Xenium P1", gf: [12.92, 35.13, 0.851, 0.475, 0.475, 14.47, 15.92, 0.128, 0.000],  v2: [9.94, 31.75, 0.881, 0.513, 0.476, 14.09, 34.18, 0.227, 0.118] },
    { id: "hest", label: "HEST-1K",   gf: [46.47, 148.21, 0.865, 0.320, 0.412, 15.99, 15.61, 0.126, 0.000], v2: [22.87, 73.18, 0.879, 0.479, 0.393, 13.93, 49.19, 0.304, 0.224] },
    { id: "tenx", label: "TENX125", sub: "zero-shot", gf: [92.49, 166.23, 0.420, 0.351, 0.375, 15.36, 16.14, 0.126, -0.001], v2: [18.94, 92.55, 0.932, 0.516, 0.315, 11.98, 24.08, 0.178, 0.085] },
  ];
  // Matched-noise: cFID, RNA Top-1, RNA Alignment | Counterfactual: cFID, RNA Top-1, UNI2-h Top-1, Source SSIM
  const CTRL = [
    { label: "Xenium C1", rows: [["GeneFlow", "–", 163.79, 20.00, -0.001, 158.58, 7.75, 12.75, 0.969], ["GeneFlowV2", "1", 134.20, 46.48, 0.255, 136.43, 26.50, 24.00, 0.941], ["GeneFlowV2", "2", 140.93, 55.39, 0.293, 137.55, 35.25, 33.00, 0.906]] },
    { label: "Xenium C2", rows: [["GeneFlow", "–", 122.76, 41.02, 0.195, 144.77, 14.86, 17.78, 0.985], ["GeneFlowV2", "1", 116.68, 47.36, 0.267, 130.64, 31.94, 26.53, 0.954], ["GeneFlowV2", "2", 113.86, 51.95, 0.295, 121.23, 43.47, 37.08, 0.918]] },
    { label: "Xenium P1", rows: [["GeneFlow", "–", 134.51, 14.34, 0.001, 128.54, 15.08, 20.73, 0.980], ["GeneFlowV2", "1", 111.17, 24.08, 0.107, 130.22, 19.15, 24.01, 0.963], ["GeneFlowV2", "2", 105.86, 29.13, 0.127, 131.21, 20.73, 25.40, 0.947]] },
    { label: "HEST-1K",   rows: [["GeneFlow", "–", 312.91, 25.00, -0.000, 390.29, 10.62, 0.21, 0.996], ["GeneFlowV2", "1", 228.53, 47.46, 0.204, 358.26, 17.50, 5.62, 0.969], ["GeneFlowV2", "2", 210.38, 53.17, 0.244, 339.76, 31.04, 12.08, 0.936]] },
  ];
  const CTRL_COLS = [
    { name: "cFID", dir: -1, fmt: 2 }, { name: "RNA Top-1 (%)", dir: 1, fmt: 2 }, { name: "RNA Alignment", dir: 1, fmt: 3 },
    { name: "cFID", dir: -1, fmt: 2 }, { name: "RNA Top-1 (%)", dir: 1, fmt: 2 }, { name: "UNI2-h Top-1 (%)", dir: 1, fmt: 2 }, { name: "Source SSIM", dir: 0, fmt: 3 },
  ];

  const fmt = (v, d) => (Object.is(v, -0) ? "0" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);

  /* ------------------------------------------------------------------
     Nav, reveal, counters
     ------------------------------------------------------------------ */
  const nav = $("#topnav");
  const hero = $(".hero");
  new IntersectionObserver(([e]) => nav.classList.toggle("show", !e.isIntersecting), { rootMargin: "-80px 0px 0px 0px" }).observe(hero);

  const navLinks = $$(".navlinks a");
  const secObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  ["problem", "method", "results", "control", "beyond", "bibtex"].forEach((id) => { const s = document.getElementById(id); if (s) secObs.observe(s); });

  const countUp = (node) => {
    const target = parseFloat(node.dataset.count), dec = +node.dataset.decimals || 0;
    const pre = node.dataset.prefix || "", suf = node.dataset.suffix || "";
    if (reduceMotion) return;
    const t0 = performance.now(), dur = 1300;
    const step = (t) => {
      const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      node.textContent = pre + (target * e).toFixed(dec) + suf;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const revObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.classList.add("in");
      const n = e.target.querySelector("[data-count]");
      if (n) countUp(n);
      revObs.unobserve(e.target);
    });
  }, { threshold: 0.12 });
  $$(".reveal").forEach((n, i) => { n.style.transitionDelay = (n.classList.contains("stat") || n.classList.contains("card") || n.classList.contains("ev") ? (i % 4) * 80 : 0) + "ms"; revObs.observe(n); });

  /* ------------------------------------------------------------------
     Hero mosaic
     ------------------------------------------------------------------ */
  (() => {
    const m = $("#mosaic");
    if (!m) return;
    const ds = ["c1", "c2", "p1", "hest"], kinds = ["v2", "real"];
    const all = [];
    ds.forEach((d) => [1, 2, 3, 4].forEach((r) => kinds.forEach((k) => all.push(`${T}gallery/${d}_${r}_${k}.jpg`))));
    const rows = 5, per = 14;
    for (let r = 0; r < rows; r++) {
      const row = el("div", { class: "m-row" });
      const pick = [];
      for (let i = 0; i < per; i++) pick.push(all[(r * 7 + i * 3) % all.length]);
      [...pick, ...pick].forEach((src) => { const im = el("img", { src, alt: "", decoding: "async" }); row.appendChild(im); });
      m.appendChild(row);
    }
  })();

  /* ------------------------------------------------------------------
     Segmented-button helper
     ------------------------------------------------------------------ */
  const seg = (root, attr, onChange) => {
    const btns = $$(`[data-${attr}]`, root).filter((b) => b.classList.contains("seg-btn"));
    const set = (val) => {
      btns.forEach((b) => { const on = b.dataset[attr] === String(val); b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", on); });
      onChange(String(val));
    };
    btns.forEach((b) => b.addEventListener("click", () => set(b.dataset[attr])));
    return set;
  };
  const autoplay = (btn, tick, ms, startOn) => {
    let id = null;
    const on = () => { if (id) return; id = setInterval(tick, ms); btn.setAttribute("aria-pressed", "true"); setTxt(); };
    const off = () => { clearInterval(id); id = null; btn.setAttribute("aria-pressed", "false"); setTxt(); };
    const label = btn.querySelector(".play-txt"), base = label.textContent;
    const setTxt = () => { label.textContent = id ? (base === "Play" ? "Pause" : "Pause") : base; };
    btn.addEventListener("click", () => (id ? off() : on()));
    if (startOn && !reduceMotion) {
      // only run while visible
      const vis = new IntersectionObserver(([e]) => { if (e.isIntersecting && btn.dataset.user !== "off") on(); else if (!e.isIntersecting) { clearInterval(id); id = null; } }, { threshold: 0.25 });
      vis.observe(btn.closest(".demo"));
      btn.addEventListener("click", () => { btn.dataset.user = id ? "on" : "off"; });
    } else btn.setAttribute("aria-pressed", "false");
    return { off };
  };

  /* ------------------------------------------------------------------
     RNA-swap demo (teaser)
     ------------------------------------------------------------------ */
  (() => {
    const root = $("#swap-demo");
    if (!root) return;
    const state = { rna: "A", seed: "1" };
    const stacks = {};
    ["gf", "v2"].forEach((m) => {
      const s = $(`.stack[data-method="${m}"]`, root);
      stacks[m] = {};
      ["1", "2"].forEach((sd) => ["A", "B"].forEach((r) => {
        const im = el("img", { src: `${T}swap/${m}_s${sd}_${r}.jpg`, alt: `${m === "gf" ? "GeneFlow" : "GeneFlowV2"}, seed ${sd}, RNA ${r}` });
        s.appendChild(im); stacks[m][sd + r] = im;
      }));
    });
    const verdict = {
      gf: { rna: "<b>RNA swap:</b> virtually no change. The difference map is black.", seed: "<b>Seed change:</b> a different tissue appears, even though the RNA is the same." },
      v2: { rna: "<b>RNA swap:</b> nuclear shape, density and organization follow the RNA.", seed: "<b>Seed change:</b> new sample, but the RNA still governs the morphology." },
    };
    let last = "rna";
    const render = () => {
      ["gf", "v2"].forEach((m) => {
        Object.entries(stacks[m]).forEach(([k, im]) => im.classList.toggle("on", k === state.seed + state.rna));
        $(`[data-diff="${m}"]`, root).src = `${T}swap/${m}_s${state.seed}_diff.jpg`;
        $(`[data-verdict="${m}"]`, root).innerHTML = verdict[m][last];
      });
    };
    const setRna = seg(root, "rna", (v) => { state.rna = v; last = "rna"; render(); });
    seg(root, "seed", (v) => { state.seed = v; last = "seed"; render(); });
    autoplay($("#swap-play", root), () => setRna(state.rna === "A" ? "B" : "A"), 1500, true);
    render();
  })();

  /* ------------------------------------------------------------------
     A/B matched-noise demo
     ------------------------------------------------------------------ */
  (() => {
    const root = $("#ab-demo");
    if (!root) return;
    const state = { ex: "1", rna: "A" };
    const map = { real: { A: "realA", B: "realB" }, gf: { A: "gfA", B: "gfB" }, v2: { A: "v2A", B: "v2B" } };
    const imgs = {};
    Object.keys(map).forEach((k) => {
      const s = $(`[data-ab="${k}"]`, root); imgs[k] = {};
      ["1", "2"].forEach((ex) => ["A", "B"].forEach((r) => {
        const im = el("img", { src: `${T}ab/ex${ex}_${map[k][r]}.jpg`, alt: `${k} example ${ex} RNA ${r}`, loading: "lazy" });
        s.appendChild(im); imgs[k][ex + r] = im;
      }));
    });
    const render = () => {
      Object.keys(imgs).forEach((k) => Object.entries(imgs[k]).forEach(([key, im]) => im.classList.toggle("on", key === state.ex + state.rna)));
      $('[data-abdiff="gf"]', root).src = `${T}ab/ex${state.ex}_gfdiff.jpg`;
      $('[data-abdiff="v2"]', root).src = `${T}ab/ex${state.ex}_v2diff.jpg`;
    };
    const setRna = seg(root, "rna", (v) => { state.rna = v; render(); });
    seg(root, "ex", (v) => { state.ex = v; render(); });
    autoplay($("#ab-play", root), () => setRna(state.rna === "A" ? "B" : "A"), 1500, true);
    render();
  })();

  /* ------------------------------------------------------------------
     Counterfactual compare sliders (synced)
     ------------------------------------------------------------------ */
  (() => {
    const root = $("#cf-demo");
    if (!root) return;
    const cmps = $$(".compare", root), range = $("#cmp-range", root);
    const setPos = (p) => { p = Math.max(0, Math.min(100, p)); cmps.forEach((c) => c.style.setProperty("--pos", p + "%")); range.value = p; };
    cmps.forEach((c) => {
      let drag = false;
      const move = (x) => { const r = c.getBoundingClientRect(); setPos(((x - r.left) / r.width) * 100); };
      c.addEventListener("pointerdown", (e) => { drag = true; c.setPointerCapture(e.pointerId); move(e.clientX); });
      c.addEventListener("pointermove", (e) => { if (drag) move(e.clientX); });
      c.addEventListener("pointerup", () => (drag = false));
      c.addEventListener("pointercancel", () => (drag = false));
    });
    range.addEventListener("input", () => setPos(+range.value));
    seg(root, "ex", (ex) => {
      $('[data-cf="src"]', root).src = `${T}cf/ex${ex}_src.jpg`;
      $('[data-cf="tgt"]', root).src = `${T}cf/ex${ex}_tgt.jpg`;
      ["gf", "v2"].forEach((m) => {
        const c = $(`[data-cmp="${m}"]`, root);
        $(".cmp-a", c).src = `${T}cf/ex${ex}_${m}rec.jpg`;
        $(".cmp-b", c).src = `${T}cf/ex${ex}_${m}cf.jpg`;
        $(`[data-cfdiff="${m}"]`, root).src = `${T}cf/ex${ex}_${m}diff.jpg`;
      });
    });
    // gentle intro sweep, once
    if (!reduceMotion) {
      const io = new IntersectionObserver(([e]) => {
        if (!e.isIntersecting) return; io.disconnect();
        const t0 = performance.now();
        const sweep = (t) => { const p = (t - t0) / 1800; if (p > 1) return setPos(50); setPos(50 + 38 * Math.sin(p * Math.PI * 2)); requestAnimationFrame(sweep); };
        requestAnimationFrame(sweep);
      }, { threshold: 0.5 });
      io.observe(root);
    }
  })();

  /* ------------------------------------------------------------------
     Dose slider
     ------------------------------------------------------------------ */
  (() => {
    const root = $("#dose-demo");
    if (!root) return;
    const r = $("#dose", root), out = $("#dose-out", root);
    const doses = ["0.00", "0.25", "0.50", "0.75", "1.00"];
    // preload
    ["v2_target", "v2_control", "gf_target", "gf_control"].forEach((k) => [0, 1, 2, 3, 4].forEach((d) => { new Image().src = `${T}dose/${k}_d${d}.jpg`; new Image().src = `${T}dose/${k}_diff_d${d}.jpg`; }));
    const set = (d) => {
      r.value = d; out.textContent = doses[d]; r.setAttribute("aria-valuetext", "dose " + doses[d]);
      $$("[data-dose]", root).forEach((im) => (im.src = `${T}dose/${im.dataset.dose}_d${d}.jpg`));
      $$("[data-dosediff]", root).forEach((im) => (im.src = `${T}dose/${im.dataset.dosediff}_diff_d${d}.jpg`));
    };
    r.addEventListener("input", () => set(+r.value));
    set(4);
    autoplay($("#dose-play", root), () => set((+r.value + 1) % 5), 1100, true);
  })();

  /* ------------------------------------------------------------------
     Results explorer
     ------------------------------------------------------------------ */
  const tip = $("#tooltip");
  const showTip = (x, y, html) => { tip.innerHTML = html; tip.hidden = false; tip.style.left = x + "px"; tip.style.top = y + "px"; };
  const hideTip = () => (tip.hidden = true);
  const SW = (c) => `<i style="background:${c}"></i>`;
  const cssVar = (node, v) => getComputedStyle(node).getPropertyValue(v).trim();

  const deltaText = (m, a, b) => {
    if (a === b) return { t: "tie", cls: "flat" };
    const better = m.dir * (b - a) > 0;
    let t;
    if (m.delta === "pp") t = (b - a >= 0 ? "+" : "−") + Math.abs(b - a).toFixed(2) + " pp";
    else if (m.delta === "x") t = (b / a).toFixed(2) + "×";
    else if (m.delta === "abs") t = (b - a >= 0 ? "+" : "−") + Math.abs(b - a).toFixed(3);
    else { const rel = ((b - a) / Math.abs(a)) * 100; t = (rel >= 0 ? "+" : "−") + Math.abs(rel).toFixed(1) + "%"; }
    return { t, cls: better ? "up" : "down" };
  };

  (() => {
    const tabs = $("#explorer-tabs"), body = $("#explorer-body");
    if (!tabs) return;
    MAIN.forEach((d, i) => {
      const b = el("button", { class: "tab", role: "tab", "aria-selected": i === 0 ? "true" : "false" }, d.label + (d.sub ? ` <small>${d.sub}</small>` : ""));
      b.addEventListener("click", () => { $$(".tab", tabs).forEach((t) => t.setAttribute("aria-selected", t === b)); render(i); });
      tabs.appendChild(b);
    });
    // skeleton
    const groups = GROUPS.map((g) => { const n = el("div", { class: "mgroup" }, `<h5>${g}</h5>`); body.appendChild(n); return n; });
    const rows = METRICS.map((m) => {
      const n = el("div", { class: "metric" }, `
        <div class="m-head"><span class="m-name">${m.name}<span class="m-dir">${m.dir < 0 ? "↓ lower is better" : "↑ higher is better"}</span></span><span class="delta"></span></div>
        <div class="bar-row"><div class="bar-track"><div class="bar gf"></div><div class="bar-hit"></div></div><span class="bar-val gfv"></span></div>
        <div class="bar-row"><div class="bar-track"><div class="bar v2"></div><div class="bar-hit"></div></div><span class="bar-val v2v"></span></div>`);
      groups[m.group].appendChild(n);
      return n;
    });
    let cur = 0;
    $$(".bar-hit", body).forEach((h) => {
      h.addEventListener("mousemove", (e) => {
        const row = h.closest(".metric"), mi = rows.indexOf(row), m = METRICS[mi], d = MAIN[cur];
        const a = d.gf[mi], b = d.v2[mi], dt = deltaText(m, a, b);
        showTip(e.clientX, e.clientY, `<div class="tt-h">${m.name} · ${d.label}</div>
          <div class="tt-r"><span>${SW(cssVar(body, "--gf"))}GeneFlow</span><b>${fmt(a, m.fmt)}</b></div>
          <div class="tt-r"><span>${SW(cssVar(body, "--v2"))}GeneFlowV2</span><b>${fmt(b, m.fmt)}</b></div>
          <div class="tt-r"><span>Change</span><b>${dt.t}</b></div>`);
      });
      h.addEventListener("mouseleave", hideTip);
    });
    const render = (i) => {
      cur = i; const d = MAIN[i];
      METRICS.forEach((m, mi) => {
        const n = rows[mi], a = d.gf[mi], b = d.v2[mi];
        const mx = Math.max(Math.abs(a), Math.abs(b)) * 1.08 || 1;
        $(".bar.gf", n).style.width = Math.max(0, a) / mx * 100 + "%";
        $(".bar.v2", n).style.width = Math.max(0, b) / mx * 100 + "%";
        const gfBest = m.dir * (a - b) > 0, v2Best = m.dir * (b - a) > 0 || a === b;
        const gv = $(".gfv", n), vv = $(".v2v", n);
        gv.textContent = fmt(a, m.fmt); vv.textContent = fmt(b, m.fmt);
        gv.classList.toggle("best", gfBest); vv.classList.toggle("best", v2Best);
        const dt = deltaText(m, a, b), ch = $(".delta", n);
        ch.textContent = dt.t; ch.className = "delta " + dt.cls;
        ch.title = dt.cls === "up" ? "GeneFlowV2 better" : dt.cls === "down" ? "GeneFlow better" : "equal at reported precision";
      });
    };
    render(0);

    // full table (table view)
    const tbl = $("#table-main");
    let h = `<thead><tr><th rowspan="2">Dataset</th><th rowspan="2">Method</th>${GROUPS.map((g) => `<th colspan="3">${g}</th>`).join("")}</tr><tr>${METRICS.map((m) => `<th>${m.name} ${m.dir < 0 ? "↓" : "↑"}</th>`).join("")}</tr></thead><tbody>`;
    MAIN.forEach((d) => {
      ["gf", "v2"].forEach((k, j) => {
        h += `<tr class="${k === "v2" ? "v2row" : "grp"}">${j === 0 ? `<td rowspan="2" class="ds-cell">${d.label}${d.sub ? ` <span class="muted">(${d.sub})</span>` : ""}</td>` : ""}<td>${k === "gf" ? "GeneFlow" : "GeneFlowV2"}</td>`;
        METRICS.forEach((m, mi) => {
          const a = d.gf[mi], b = d.v2[mi], v = d[k][mi];
          const best = a === b ? k === "v2" : (k === "v2" ? m.dir * (b - a) > 0 : m.dir * (a - b) > 0);
          h += `<td class="${best ? "best" : ""}">${fmt(v, m.fmt)}</td>`;
        });
        h += "</tr>";
      });
    });
    tbl.innerHTML = h + "</tbody>";
  })();

  /* ------------------------------------------------------------------
     Controllability table
     ------------------------------------------------------------------ */
  (() => {
    const tbl = $("#table-control");
    if (!tbl) return;
    let h = `<thead><tr><th rowspan="2">Dataset</th><th rowspan="2">Method</th><th rowspan="2"><i>w</i><sub>CFG</sub></th><th colspan="3">Matched-noise RNA control</th><th colspan="4">Counterfactual editing</th></tr><tr>${CTRL_COLS.map((c) => `<th>${c.name} ${c.dir < 0 ? "↓" : c.dir > 0 ? "↑" : ""}</th>`).join("")}</tr></thead><tbody>`;
    CTRL.forEach((d) => {
      const best = CTRL_COLS.map((c, ci) => (c.dir === 0 ? null : d.rows.map((r) => r[ci + 2]).reduce((x, y) => (c.dir * (y - x) > 0 ? y : x))));
      d.rows.forEach((r, j) => {
        h += `<tr class="${j === 0 ? "grp" : "v2row"}">${j === 0 ? `<td rowspan="3" class="ds-cell">${d.label}</td>` : ""}<td>${r[0]}</td><td>${r[1]}</td>`;
        CTRL_COLS.forEach((c, ci) => { const v = r[ci + 2]; h += `<td class="${best[ci] === v ? "best" : ""}">${fmt(v, c.fmt)}</td>`; });
        h += "</tr>";
      });
    });
    tbl.innerHTML = h + "</tbody>";
  })();

  /* ------------------------------------------------------------------
     SVG charts
     ------------------------------------------------------------------ */
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs = {}, text) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text != null) n.textContent = text; return n; };
  // bar with 4px rounded top, square at baseline
  const barPath = (x, y, w, h, r = 4) => { r = Math.min(r, h, w / 2); return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`; };

  const groupedBars = (host, cats, gf, v2, ymax, unit) => {
    if (!host) return;
    const W = 520, H = 280, m = { t: 24, r: 8, b: 34, l: 40 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": host.closest("figure").querySelector("figcaption").textContent });
    const y = (v) => m.t + ih - (v / ymax) * ih;
    for (let t = 0; t <= ymax; t += 20) {
      svg.appendChild(s("line", { class: t === 0 ? "base" : "grid", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }));
      svg.appendChild(s("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, t));
    }
    const gw = iw / cats.length, bw = Math.min(46, gw * 0.3);
    const colGf = cssVar(host, "--gf"), colV2 = cssVar(host, "--v2");
    cats.forEach((c, i) => {
      const cx = m.l + gw * i + gw / 2;
      const x1 = cx - bw - 1, x2 = cx + 1; // 2px gap
      svg.appendChild(s("path", { class: "mk", d: barPath(x1, y(gf[i]), bw, y(0) - y(gf[i])), fill: colGf }));
      svg.appendChild(s("path", { class: "mk", d: barPath(x2, y(v2[i]), bw, y(0) - y(v2[i])), fill: colV2 }));
      svg.appendChild(s("text", { class: "lbl", x: x2 + bw / 2, y: y(v2[i]) - 7, "text-anchor": "middle" }, v2[i].toFixed(1)));
      svg.appendChild(s("text", { x: cx, y: H - m.b + 20, "text-anchor": "middle", style: "fill:var(--ink-2);font-weight:600" }, c));
      const hit = s("rect", { class: "hit", x: cx - gw / 2, y: m.t, width: gw, height: ih });
      hit.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, `<div class="tt-h">${c}</div>
        <div class="tt-r"><span>${SW(colGf)}GeneFlow</span><b>${gf[i].toFixed(2)}${unit}</b></div>
        <div class="tt-r"><span>${SW(colV2)}GeneFlowV2</span><b>${v2[i].toFixed(2)}${unit}</b></div>
        <div class="tt-r"><span>Gain</span><b>+${(v2[i] - gf[i]).toFixed(2)} pp</b></div>`));
      hit.addEventListener("mouseleave", hideTip);
      svg.appendChild(hit);
    });
    host.appendChild(svg);
  };
  const cats = ["C1", "C2", "P1", "HEST-1K"];
  groupedBars($("#chart-mn"), cats, [20.00, 41.02, 14.34, 25.00], [55.39, 51.95, 29.13, 53.17], 60, "%");
  groupedBars($("#chart-cf"), cats, [7.75, 14.86, 15.08, 10.62], [35.25, 43.47, 20.73, 31.04], 60, "%");

  // source-preservation scatter
  (() => {
    const host = $("#chart-scatter");
    if (!host) return;
    const pts = [
      { n: "Original source", x: 1.000, y: 0.454 },
      { n: "Source-RNA reconstruction", x: 0.967, y: 0.452 },
      { n: "Target-RNA edit", x: 0.906, y: 0.382, hl: true },
      { n: "Target-RNA generation from noise", x: 0.294, y: 0.360 },
    ];
    const W = 560, H = 300, m = { t: 20, r: 20, b: 46, l: 54 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const X = (v) => m.l + ((v - 0.2) / 0.85) * iw, Y = (v) => m.t + ih - ((v - 0.34) / 0.13) * ih;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Scatter of SSIM to source versus target RNA error for four outputs on C1" });
    [0.2, 0.4, 0.6, 0.8, 1.0].forEach((t) => { svg.appendChild(s("line", { class: "grid", x1: X(t), x2: X(t), y1: m.t, y2: m.t + ih })); svg.appendChild(s("text", { x: X(t), y: m.t + ih + 18, "text-anchor": "middle" }, t.toFixed(1))); });
    [0.35, 0.40, 0.45].forEach((t) => { svg.appendChild(s("line", { class: "grid", x1: m.l, x2: m.l + iw, y1: Y(t), y2: Y(t) })); svg.appendChild(s("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, t.toFixed(2))); });
    svg.appendChild(s("text", { class: "axis-title", x: m.l + iw / 2, y: H - 6, "text-anchor": "middle" }, "SSIM to real source →  (preservation)"));
    const yt = s("text", { class: "axis-title", x: 14, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${m.t + ih / 2})` }, "target-RNA error  (lower ↓ better)");
    svg.appendChild(yt);
    const colV2 = cssVar(host, "--v2"), colGf = cssVar(host, "--gf"), surf = "#0f0a18";
    // arrow recon -> edit
    svg.appendChild(s("defs", {})).innerHTML = `<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="${colV2}"/></marker>`;
    svg.appendChild(s("path", { d: `M${X(0.962)},${Y(0.444)} Q${X(0.975)},${Y(0.405)} ${X(0.915)},${Y(0.387)}`, fill: "none", stroke: colV2, "stroke-width": 2, "marker-end": "url(#ah)", opacity: 0.9 }));
    const lab = [
      { dx: -10, dy: -12, a: "end" }, { dx: -10, dy: 16, a: "end" }, { dx: -12, dy: 4, a: "end" }, { dx: 12, dy: 4, a: "start" },
    ];
    pts.forEach((p, i) => {
      const c = p.hl ? colV2 : colGf;
      svg.appendChild(s("circle", { cx: X(p.x), cy: Y(p.y), r: p.hl ? 8 : 6, fill: c, stroke: surf, "stroke-width": 2 }));
      svg.appendChild(s("text", { class: p.hl ? "lbl" : "", x: X(p.x) + lab[i].dx, y: Y(p.y) + lab[i].dy, "text-anchor": lab[i].a, style: p.hl ? "" : "fill:var(--ink-2)" }, p.n.replace("Target-RNA generation from noise", "Generation from noise")));
      const hit = s("circle", { class: "hit", cx: X(p.x), cy: Y(p.y), r: 18 });
      hit.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, `<div class="tt-h">${p.n}</div><div class="tt-r"><span>SSIM to source</span><b>${p.x.toFixed(3)}</b></div><div class="tt-r"><span>Target-RNA error</span><b>${p.y.toFixed(3)}</b></div>`));
      hit.addEventListener("mouseleave", hideTip);
      svg.appendChild(hit);
    });
    host.appendChild(svg);
  })();

  /* ------------------------------------------------------------------
     Gallery
     ------------------------------------------------------------------ */
  (() => {
    const tabs = $("#gallery-tabs"), body = $("#gallery-body");
    if (!tabs) return;
    const DS = [["c1", "Xenium C1"], ["c2", "Xenium C2"], ["p1", "Xenium P1"], ["hest", "HEST-1K"]];
    const head = $(".gallery-head", body.parentNode); if (head) head.remove();
    const render = (id) => {
      body.innerHTML = "";
      [[1, 2], [3, 4]].forEach((pair) => {
        const col = el("div", { class: "g-col" });
        col.appendChild(el("div", { class: "gallery-head" }, `<span>GeneFlow</span><span class="hl">GeneFlowV2</span><span>Real</span>`));
        pair.forEach((r) => {
          const row = el("div", { class: "g-row", style: "margin-bottom:10px" });
          [["gf", "GeneFlow"], ["v2", "GeneFlowV2"], ["real", "Real"]].forEach(([k, name]) => row.appendChild(el("img", { src: `${T}gallery/${id}_${r}_${k}.jpg`, alt: `${name}, ${id.toUpperCase()} example ${r}`, class: k === "v2" ? "v2img" : "", loading: "lazy" })));
          col.appendChild(row);
        });
        body.appendChild(col);
      });
    };
    DS.forEach(([id, label], i) => {
      const b = el("button", { class: "tab", role: "tab", "aria-selected": i === 0 ? "true" : "false" }, label);
      b.addEventListener("click", () => { $$(".tab", tabs).forEach((t) => t.setAttribute("aria-selected", t === b)); render(id); });
      tabs.appendChild(b);
    });
    render("c1");
  })();

  /* ------------------------------------------------------------------
     Lightbox, BibTeX copy, KaTeX, disabled buttons
     ------------------------------------------------------------------ */
  const lb = $("#lightbox"), lbImg = $("img", lb);
  const openLb = (src, alt) => { lbImg.src = src; lbImg.alt = alt || ""; lb.hidden = false; document.body.style.overflow = "hidden"; $(".lb-close", lb).focus(); };
  const closeLb = () => { lb.hidden = true; document.body.style.overflow = ""; };
  document.addEventListener("click", (e) => {
    const z = e.target.closest("img.zoomable, a.zoom-link, a.ev-img");
    if (!z) return;
    e.preventDefault();
    if (z.tagName === "IMG") openLb(z.src, z.alt); else openLb(z.getAttribute("href"), z.textContent);
  });
  lb.addEventListener("click", closeLb);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !lb.hidden) closeLb(); });

  const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 1800); };
  $("#copy-bib")?.addEventListener("click", async () => {
    const txt = $("#bib-text").textContent;
    try { await navigator.clipboard.writeText(txt); }
    catch { const r = document.createRange(); r.selectNodeContents($("#bib-text")); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); document.execCommand("copy"); sel.removeAllRanges(); }
    $("#copy-bib").textContent = "Copied ✓"; toast("BibTeX copied to clipboard");
    setTimeout(() => ($("#copy-bib").textContent = "Copy"), 1800);
  });
  $$("[data-soon]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); toast("Code will be released soon."); }));

  const renderTex = () => {
    if (!window.katex) return false;
    $$(".tex[data-tex]").forEach((n) => { try { katex.render(n.dataset.tex, n, { displayMode: true, throwOnError: false }); } catch (_) {} });
    return true;
  };
  if (!renderTex()) window.addEventListener("load", renderTex);
})();
