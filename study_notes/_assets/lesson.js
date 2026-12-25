/* Solar-CZ AI Hub · 离线交互式网页教材公共脚本 (安全异常隔离 + 宽屏目录 + 完整交互控制) */
(function () {
  "use strict";

  const THEME_KEY = "solar_study_theme";

  function safeGet(key) {
    try {
      return window.localStorage ? window.localStorage.getItem(key) : null;
    } catch (_err) {
      return null;
    }
  }

  function safeSet(key, val) {
    try {
      if (window.localStorage) window.localStorage.setItem(key, val);
    } catch (_err) {
      /* 忽略 file:// 沙盒限制 */
    }
  }

  function initTheme() {
    if (safeGet(THEME_KEY) === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
    }
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    const syncLabel = () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      btn.textContent = isDark ? "☀️ 浅色阅读" : "🌙 深色极客";
    };
    syncLabel();
    btn.addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      if (isDark) {
        document.documentElement.removeAttribute("data-theme");
        safeSet(THEME_KEY, "light");
      } else {
        document.documentElement.setAttribute("data-theme", "dark");
        safeSet(THEME_KEY, "dark");
      }
      syncLabel();
    });
  }

  function initReadProgress() {
    const bar = document.getElementById("read-progress");
    if (!bar) return;
    const update = () => {
      const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
      bar.style.width = pct.toFixed(1) + "%";
    };
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  function initAutoToc() {
    const tocList = document.getElementById("toc-list");
    if (!tocList) return;
    const headings = Array.from(document.querySelectorAll(".main-content section.section-card h2"));
    if (headings.length === 0) return;

    const links = headings.map((h2, idx) => {
      const card = h2.closest("section.section-card");
      const id = card && card.id ? card.id : "sec-" + (idx + 1);
      if (card && !card.id) card.id = id;
      const a = document.createElement("a");
      a.className = "toc-link" + (idx === 0 ? " active" : "");
      a.href = "#" + id;
      a.textContent = h2.textContent.replace(/^\d+\s*/, "").trim();
      tocList.appendChild(a);
      return { id, card: card || h2, link: a };
    });

    const onScroll = () => {
      let current = links[0];
      for (const item of links) {
        const rect = item.card.getBoundingClientRect();
        if (rect.top <= 130) current = item;
      }
      links.forEach((item) => item.link.classList.toggle("active", item === current));
    };
    window.addEventListener("scroll", onScroll, { passive: true });
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* 单遍正则词法高亮：绝不对已生成 HTML 标签二次替换 */
  function highlightLine(text, lang) {
    if (!text) return " ";
    if (lang === "bash" || lang === "http" || lang === "redis") {
      const re = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:GET|POST|HTTP\/1\.1|XADD|XREAD|XRANGE|HSET|HGETALL|SET|EXPIRE|MAXLEN|BLOCK|STREAMS|NX|EX|uv|curl|docker)\b|\b\d+(?:\.\d+)?\b)/gm;
      let out = "";
      let last = 0;
      let m;
      while ((m = re.exec(text)) !== null) {
        out += escapeHtml(text.slice(last, m.index));
        const tok = m[0];
        let cls = "tok-num";
        if (tok.startsWith("#")) cls = "tok-cmt";
        else if (tok.startsWith('"') || tok.startsWith("'")) cls = "tok-str";
        else if (/^[A-Za-z]/.test(tok)) cls = "tok-kw";
        out += '<span class="' + cls + '">' + escapeHtml(tok) + "</span>";
        last = re.lastIndex;
      }
      out += escapeHtml(text.slice(last));
      return out;
    }

    const pyRe = /(#.*$|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|@[A-Za-z_]\w*|\b(?:def|class)\s+[A-Za-z_]\w*|\b(?:async|await|return|yield|if|elif|else|for|while|try|except|finally|raise|import|from|as|with|in|not|and|or|is|None|True|False|pass|break|continue|match|case)\b|\b\d+(?:\.\d+)?\b)/gm;
    let out = "";
    let last = 0;
    let m;
    while ((m = pyRe.exec(text)) !== null) {
      out += escapeHtml(text.slice(last, m.index));
      const tok = m[0];
      if (tok.startsWith("def ") || tok.startsWith("class ")) {
        const parts = tok.split(/\s+/);
        out += '<span class="tok-kw">' + escapeHtml(parts[0]) + '</span> <span class="tok-fn">' + escapeHtml(parts[1]) + "</span>";
      } else {
        let cls = "tok-num";
        if (tok.startsWith("#")) cls = "tok-cmt";
        else if (tok.startsWith('"') || tok.startsWith("'")) cls = "tok-str";
        else if (tok.startsWith("@")) cls = "tok-dec";
        else if (/^[A-Za-z_]/.test(tok)) cls = "tok-kw";
        out += '<span class="' + cls + '">' + escapeHtml(tok) + "</span>";
      }
      last = pyRe.lastIndex;
    }
    out += escapeHtml(text.slice(last));
    return out;
  }

  function initCodeBlocks() {
    document.querySelectorAll("pre code[data-lang]").forEach((codeEl) => {
      const lang = codeEl.getAttribute("data-lang") || "python";
      const addLinesAttr = codeEl.getAttribute("data-add-lines") || "";
      const addSet = new Set();
      addLinesAttr.split(",").forEach((part) => {
        const p = part.trim();
        if (!p) return;
        if (p.includes("-")) {
          const bounds = p.split("-").map((n) => parseInt(n, 10));
          if (!Number.isNaN(bounds[0]) && !Number.isNaN(bounds[1])) {
            for (let i = bounds[0]; i <= bounds[1]; i++) addSet.add(i);
          }
        } else {
          const n = parseInt(p, 10);
          if (!Number.isNaN(n)) addSet.add(n);
        }
      });

      const rawText = codeEl.textContent.replace(/^\n+|\n+$/g, "");
      const lines = rawText.split("\n");
      codeEl.innerHTML = lines
        .map((line, idx) => {
          const lineNo = idx + 1;
          const cls = addSet.has(lineNo) ? "code-line hl-add" : "code-line";
          return '<span class="' + cls + '">' + highlightLine(line, lang) + "</span>";
        })
        .join("");
      codeEl.dataset.rawCode = rawText;
    });

    document.querySelectorAll(".code-wrap").forEach((wrap) => {
      const btn = wrap.querySelector(".copy-btn");
      const codeEl = wrap.querySelector("pre code");
      if (!btn || !codeEl) return;
      btn.addEventListener("click", async () => {
        const txt = codeEl.dataset.rawCode || codeEl.textContent;
        try {
          if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(txt);
          } else {
            const ta = document.createElement("textarea");
            ta.value = txt;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
          }
          btn.textContent = "已复制 ✓";
          setTimeout(() => {
            btn.textContent = "复制代码";
          }, 1800);
        } catch (_err) {
          btn.textContent = "请手动复制";
        }
      });
    });
  }

  function initSteppers() {
    document.querySelectorAll("[data-stepper]").forEach((stepper) => {
      const btns = Array.from(stepper.querySelectorAll(".step-btn"));
      const panels = Array.from(stepper.querySelectorAll(".step-panel"));
      btns.forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-step-target");
          btns.forEach((b) => b.classList.toggle("active", b === btn));
          panels.forEach((p) =>
            p.classList.toggle("active", p.getAttribute("data-step-panel") === target)
          );
        });
      });
    });
  }

  function initQuizzes() {
    document.querySelectorAll(".quiz-card").forEach((card) => {
      const opts = Array.from(card.querySelectorAll(".quiz-opt"));
      const explain = card.querySelector(".quiz-explain");
      let actions = card.querySelector(".quiz-actions");
      if (!actions) {
        actions = document.createElement("div");
        actions.className = "quiz-actions";
        const resetBtn = document.createElement("button");
        resetBtn.type = "button";
        resetBtn.className = "btn";
        resetBtn.textContent = "↺ 重做本题";
        actions.appendChild(resetBtn);
        card.appendChild(actions);
      }
      const resetBtn = actions.querySelector("button");

      opts.forEach((opt) => {
        opt.addEventListener("click", () => {
          const isCorrect = opt.getAttribute("data-correct") === "true";
          opts.forEach((o) => {
            o.disabled = true;
            if (o.getAttribute("data-correct") === "true") {
              o.classList.add("is-correct");
            } else if (o === opt && !isCorrect) {
              o.classList.add("is-wrong");
            }
          });
          if (explain) explain.classList.add("show");
          actions.classList.add("show");
        });
      });

      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          opts.forEach((o) => {
            o.disabled = false;
            o.classList.remove("is-correct", "is-wrong");
          });
          if (explain) explain.classList.remove("show");
          actions.classList.remove("show");
        });
      }
    });
  }

  function initFlowInspectors() {
    document.querySelectorAll("[data-flow-root]").forEach((root) => {
      const nodes = Array.from(root.querySelectorAll(".svg-node[data-step]"));
      const details = Array.from(root.querySelectorAll("[data-step-detail]"));
      const playBtn = root.querySelector("[data-flow-play]");
      const prevBtn = root.querySelector("[data-flow-prev]");
      const nextBtn = root.querySelector("[data-flow-next]");
      const counterEl = root.querySelector("[data-flow-counter]");
      let currentIdx = 0;
      let timer = null;

      function stopPlay() {
        if (timer) {
          clearInterval(timer);
          timer = null;
          if (playBtn) playBtn.textContent = "▶ 自动演练";
        }
      }

      function selectByIndex(idx) {
        if (nodes.length === 0) return;
        currentIdx = (idx + nodes.length) % nodes.length;
        const stepKey = nodes[currentIdx].getAttribute("data-step");
        nodes.forEach((n, i) => n.classList.toggle("active", i === currentIdx));
        details.forEach((d) => {
          d.style.display = d.getAttribute("data-step-detail") === stepKey ? "block" : "none";
        });
        if (counterEl) {
          counterEl.textContent = "第 " + (currentIdx + 1) + " / " + nodes.length + " 步";
        }
      }

      nodes.forEach((n, idx) => {
        if (!n.hasAttribute("tabindex")) n.setAttribute("tabindex", "0");
        n.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            stopPlay();
            selectByIndex(idx);
          }
        });
      });

      root.addEventListener("click", (e) => {
        const node = e.target && e.target.closest ? e.target.closest(".svg-node[data-step]") : null;
        if (!node || !root.contains(node)) return;
        const idx = nodes.indexOf(node);
        if (idx !== -1) {
          stopPlay();
          selectByIndex(idx);
        }
      });

      if (prevBtn) {
        prevBtn.addEventListener("click", () => {
          stopPlay();
          selectByIndex(currentIdx - 1);
        });
      }

      if (nextBtn) {
        nextBtn.addEventListener("click", () => {
          stopPlay();
          selectByIndex(currentIdx + 1);
        });
      }

      if (nodes.length > 0) {
        selectByIndex(0);
      }

      if (playBtn && nodes.length > 0) {
        playBtn.addEventListener("click", () => {
          if (timer) {
            stopPlay();
            return;
          }
          if (currentIdx >= nodes.length - 1) selectByIndex(0);
          playBtn.textContent = "⏸ 暂停演练";
          timer = setInterval(() => {
            if (currentIdx >= nodes.length - 1) {
              stopPlay();
              return;
            }
            selectByIndex(currentIdx + 1);
          }, 2300);
        });
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    [
      initTheme,
      initReadProgress,
      initAutoToc,
      initCodeBlocks,
      initSteppers,
      initQuizzes,
      initFlowInspectors,
    ].forEach((fn) => {
      try {
        fn();
      } catch (err) {
        if (window.console && console.error) console.error("Init error in", fn.name, err);
      }
    });
  });
})();
