(() => {
  // ── Theme Toggle ────────────────────────────────────────────────────────────
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("as-theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  }
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("as-theme", next);
    });
  }

  // ── Toast Notification ──────────────────────────────────────────────────────
  const toast = document.getElementById("toast");
  let toastTimer = null;
  function showToast(msg) {
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 2000);
  }

  // ── Clipboard Copy Buttons ──────────────────────────────────────────────────
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.getAttribute("data-copy") || "";
      try {
        await navigator.clipboard.writeText(text);
        showToast("Copied to clipboard");
      } catch {
        showToast("Copy failed — select manually");
      }
    });
  });

  // ── Demo Theater Tabs ───────────────────────────────────────────────────────
  const demoGrid = document.getElementById("demo-grid");
  const demoTabs = document.querySelectorAll("[data-demo-tab]");
  const demoCards = document.querySelectorAll("[data-demo-card]");

  function setDemoTab(mode) {
    demoTabs.forEach((b) => {
      const active = b.getAttribute("data-demo-tab") === mode;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    if (!demoGrid) return;
    if (mode === "both") {
      demoGrid.classList.remove("mode-single");
      demoGrid.classList.add("mode-both");
      demoCards.forEach((c) => c.classList.remove("hidden"));
    } else {
      demoGrid.classList.remove("mode-both");
      demoGrid.classList.add("mode-single");
      demoCards.forEach((c) => {
        const match = c.getAttribute("data-demo-card") === mode;
        c.classList.toggle("hidden", !match);
        if (!match) {
          const v = c.querySelector("video");
          if (v && !v.paused) v.pause();
        }
      });
    }
  }

  demoTabs.forEach((btn) => {
    btn.addEventListener("click", () => setDemoTab(btn.getAttribute("data-demo-tab")));
  });

  // Allow direct hash deep-linking (#road-demo or #cat-demo)
  if (window.location.hash === "#road-demo") {
    setDemoTab("road");
    document.getElementById("demos")?.scrollIntoView();
  } else if (window.location.hash === "#cat-demo") {
    setDemoTab("cat");
    document.getElementById("demos")?.scrollIntoView();
  }

  // ── Video Chapter Jump & Sync ───────────────────────────────────────────────
  document.querySelectorAll(".chapters[data-video-target]").forEach((bar) => {
    const video = document.getElementById(bar.getAttribute("data-video-target"));
    const btns = Array.from(bar.querySelectorAll(".chapter-btn"));
    if (!video || !btns.length) return;

    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sec = Number(btn.getAttribute("data-seek") || 0);
        const playFrom = () => {
          video.currentTime = sec;
          video.play().catch(() => {});
        };
        if (video.readyState >= 1) {
          playFrom();
        } else {
          video.addEventListener("loadedmetadata", playFrom, { once: true });
          video.load();
        }
        btns.forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    video.addEventListener("timeupdate", () => {
      const t = video.currentTime;
      let activeBtn = btns[0];
      for (const b of btns) {
        if (t >= Number(b.getAttribute("data-seek") || 0) - 0.25) activeBtn = b;
      }
      btns.forEach((b) => b.classList.toggle("active", b === activeBtn));
    });
  });

  // ── Quickstart Tabs ─────────────────────────────────────────────────────────
  const qsTabs = document.querySelectorAll("[data-qs-tab]");
  const qsPanels = document.querySelectorAll("[data-qs-panel]");
  qsTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-qs-tab");
      qsTabs.forEach((b) => b.classList.toggle("active", b === btn));
      qsPanels.forEach((p) => p.classList.toggle("hidden", p.getAttribute("data-qs-panel") !== target));
    });
  });

  // ── Verified Shortcuts Explorer (matches autosegmentor/ui/MainWindow.py) ────
  const SHORTCUTS = [
    { cat: "annotation", label: "Add foreground (positive) point", keys: ["Ctrl + LClick"] },
    { cat: "annotation", label: "Add background (negative) point", keys: ["Ctrl + RClick"] },
    { cat: "annotation", label: "Mask-only point (skip pose skeleton)", keys: ["Ctrl + Shift + Click"] },
    { cat: "annotation", label: "Move point / correct drifted keypoint", keys: ["Shift + LClick drag"] },
    { cat: "annotation", label: "Delete point / toggle visibility", keys: ["RClick on point"] },
    { cat: "annotation", label: "Undo / Redo", keys: ["Ctrl + Z / U", "Ctrl + Y"] },
    { cat: "annotation", label: "Reset all points on frame", keys: ["R"] },
    { cat: "annotation", label: "Skip pose keypoint", keys: ["Space"] },
    { cat: "annotation", label: "Switch class (1–9)", keys: ["1 – 9"] },
    { cat: "annotation", label: "Next / Previous instance", keys: ["Tab", "Shift + Tab"] },

    { cat: "navigation", label: "Previous / Next frame (hold to scroll)", keys: ["A / ←", "D / →"] },
    { cat: "navigation", label: "Previous / Next batch", keys: ["[", "]"] },
    { cat: "navigation", label: "Jump to specific frame", keys: ["Jump box + Enter"] },

    { cat: "routing", label: "Toggle SAM2 mask routing", keys: ["Shift + S"] },
    { cat: "routing", label: "Toggle CoTracker3 pose routing", keys: ["Shift + P"] },
    { cat: "routing", label: "Route to all models", keys: ["Shift + A"] },
    { cat: "routing", label: "Route to no models", keys: ["Shift + N"] },

    { cat: "processing", label: "Process current batch (SAM2 + CoTracker)", keys: ["Enter"] },
    { cat: "processing", label: "Save annotation progress", keys: ["Ctrl + S"] },
    { cat: "processing", label: "Open YOLO Dataset Export dialog", keys: ["Ctrl + E"] },
    { cat: "processing", label: "Save and finish annotation phase", keys: ["Ctrl + Return"] },
    { cat: "processing", label: "Close / Quit without saving", keys: ["Ctrl + W", "Ctrl + Q"] },

    { cat: "view", label: "Toggle mask overlay", keys: ["M"] },
    { cat: "view", label: "Toggle crosshair / alignment grid", keys: ["C", "G"] },
    { cat: "view", label: "Toggle corner zoom magnifier", keys: ["Z"] },
    { cat: "view", label: "Zoom in / out", keys: ["+ / -", "Scroll"] },
    { cat: "view", label: "Pan canvas", keys: ["LClick / MClick drag"] },
    { cat: "view", label: "Show shortcuts cheatsheet", keys: ["H"] }
  ];

  const grid = document.getElementById("shortcut-grid");
  const search = document.getElementById("shortcut-search");
  const filterBtns = document.querySelectorAll("#shortcut-filters .pill-btn");
  let activeCat = "all";

  function renderShortcuts() {
    if (!grid) return;
    const q = (search?.value || "").trim().toLowerCase();
    const filtered = SHORTCUTS.filter((s) => {
      const catOk = activeCat === "all" || s.cat === activeCat;
      const qOk = !q || s.label.toLowerCase().includes(q) || s.keys.join(" ").toLowerCase().includes(q);
      return catOk && qOk;
    });
    if (!filtered.length) {
      grid.innerHTML = `<div class="shortcut-row"><span>No matching shortcuts found.</span></div>`;
      return;
    }
    grid.innerHTML = filtered
      .map(
        (s) => `
        <div class="shortcut-row">
          <span>${s.label}</span>
          <span class="shortcut-keys">${s.keys.map((k) => `<kbd>${k}</kbd>`).join("")}</span>
        </div>`
      )
      .join("");
  }

  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCat = btn.getAttribute("data-cat") || "all";
      filterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderShortcuts();
    });
  });
  search?.addEventListener("input", renderShortcuts);
  renderShortcuts();
})();
