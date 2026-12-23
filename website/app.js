/**
 * app.js — Frontend for LLMDEX: Artificial Analysis intelligence dashboard.
 *
 * SAFETY DESIGN:
 *   - NEVER invents missing values. All null/undefined fields display as "N/A".
 *   - Three leaderboards are clearly separated.
 *   - Rankings are explainable — users understand why a model ranks where it does.
 *
 * FEATURES:
 *   - Three independent leaderboards: Performance, Value, Efficiency
 *   - Performance breakdown modal (Part 5)
 *   - AI advisor engine (Part 7)
 *   - Historical trend explorer (Part 8)
 *   - Sortable columns, comparison mode, tooltips
 */

let currentTab = "performance-tab";
let allDataRef = null;
let sentimentDataRef = null;
let familyRenderRef = null;
let currentCapability = "general";
let capabilityContracts = {};
let familiesContractRef = { rows: [] };
let llmstatsRowsRef = [];
let qualityContractRef = null;
let currentSort = { field: null, direction: null };

// ── Leaderboard Pagination State ──
const leaderboardPagination = {
  currentPage: 1,
  pageSize: 25,
};
const selectedModelIds = new Set();

const METRIC_HELP = {
  performance: {
    title: "Performance Leader",
    definition:
      "The model with the highest source-native Artificial Analysis intelligence result in the current successfully processed snapshot.",
    formula:
      "Artificial Analysis Intelligence score, used unchanged.",
    sources: "Artificial Analysis",
    limitations:
      "LLMDEX does not independently rerun this benchmark. Results reflect the upstream source methodology and model coverage.",
  },

  value: {
    title: "Best Value",
    definition:
      "An LLMDEX-derived ranking balancing model performance, listed API cost, and measured generation speed.",
    formula:
      "Performance and price are required. Speed is optional; when unavailable, its weight is redistributed proportionally between performance and cost.",
    sources:
      "Artificial Analysis observations processed by LLMDEX.",
    limitations:
      "The weights are a product choice and may not match every workload or organization.",
  },

  efficiency: {
    title: "Most Efficient",
    definition:
      "Performance relative to the model's listed blended API price, normalized across eligible models.",
    formula:
      "Performance divided by blended listed API cost, converted to a percentile.",
    sources:
      "Artificial Analysis performance and pricing observations; LLMDEX-derived ranking.",
    limitations:
      "Self-hosting, hardware, electricity, engineering, support, and operational costs are excluded.",
  },

  model_variants: {
    title: "Model Variants Tracked",
    definition:
      "The number of published model configurations in the current LLMDEX general dataset.",
    formula: "Count of published model-variant rows.",
    sources: "LLMDEX processed publication.",
    limitations:
      "Multiple reasoning levels or deployments of one model family may appear as separate variants.",
  },

  llmdex_consensus: {
    title: "LLMDEX Consensus",
    definition:
      "A family-level cross-source score available only for confidently matched model families.",
    formula:
      "50% Artificial Analysis matched-universe percentile + 50% LLMStats General percentile.",
    sources:
      "Artificial Analysis, LLMStats, and LLMDEX identity matching.",
    limitations:
      "Families missing from either source or awaiting identity review do not receive a consensus score.",
  },

  open_weights_sota: {
    title: "Open-Weights SOTA",
    definition:
      "The highest-ranked eligible open-weights family in the LLMDEX consensus population.",
    formula: "Lowest eligible LLMDEX consensus rank.",
    sources:
      "LLMDEX consensus and availability metadata.",
    limitations:
      "Open weights does not necessarily mean the model or its training data meets every definition of open-source software.",
  },

  matched_families: {
    title: "Matched Families",
    definition:
      "Model families confidently linked across Artificial Analysis and LLMStats.",
    formula: "Count of approved cross-source family matches.",
    sources: "LLMDEX identity and matching pipeline.",
    limitations:
      "Possible fuzzy matches remain under review and are not automatically counted.",
  },

  processing_date: {
    title: "Last Updated",
    definition:
      "The date of the latest successfully processed LLMDEX publication.",
    formula: "Latest published snapshot date.",
    sources: "LLMDEX publication metadata.",
    limitations:
      "The two upstream sources may have been collected at different times.",
  },

  throughput: {
    title: "Output Throughput",
    definition:
      "The measured number of generated output tokens per second. Higher is better.",
    formula:
      "Generated output tokens divided by generation time.",
    sources:
      "The source identified beside the displayed metric.",
    limitations:
      "This is different from time to first token and total response latency. It may vary across providers and measurement periods.",
  },

  context_window: {
    title: "Context Window",
    definition:
      "The maximum listed number of tokens accepted by the model or deployment.",
    formula: "Published maximum token capacity.",
    sources:
      "The source identified beside the displayed metric.",
    limitations:
      "Maximum capacity does not prove equivalent accuracy or retrieval quality across the entire window.",
  },
};

function resolveAdvisorApiBase() {
  const runtimeBase =
    typeof window.LLMDEX_API_BASE === "string"
      ? window.LLMDEX_API_BASE.trim()
      : "";
  const metaBase =
    document
      .querySelector('meta[name="llmdex-api-base"]')
      ?.getAttribute("content")
      ?.trim() || "";
  const configuredBase = runtimeBase || metaBase;

  if (configuredBase) {
    try {
      const url = new URL(configuredBase, window.location.href);
      if (url.protocol === "http:" || url.protocol === "https:") {
        return url.href.replace(/\/+$/, "");
      }
    } catch {
      // Invalid optional configuration falls back to deterministic local mode.
    }
  }

  const hostname = window.location.hostname;
  if (["localhost", "127.0.0.1", "::1"].includes(hostname)) {
    return window.location.origin;
  }
  return null;
}

function advisorApiUrl(path) {
  const base = resolveAdvisorApiBase();
  return base ? `${base}/${String(path).replace(/^\/+/, "")}` : null;
}

function chartTheme() {
  const light = document.documentElement.dataset.theme === "light";
  return {
    text: light ? "#171717" : "#f5f5f5",
    muted: light ? "#5f5f5f" : "#a3a3a3",
    grid: light ? "rgba(0,0,0,0.10)" : "rgba(255,255,255,0.10)",
    strong: light ? "#2563eb" : "#60a5fa",
    mid: light ? "#7c3aed" : "#a78bfa",
    soft: light ? "#0891b2" : "#22d3ee",
    positive: light ? "#059669" : "#34d399",
    negative: light ? "#e11d48" : "#fb7185",
    warning: light ? "#d97706" : "#fbbf24",
    fill: light ? "rgba(37,99,235,0.12)" : "rgba(96,165,250,0.15)",
    panel: light ? "#ffffff" : "#111113",
    categorical: light
      ? [
          "#2563eb",
          "#7c3aed",
          "#0891b2",
          "#059669",
          "#d97706",
          "#e11d48",
          "#4f46e5",
          "#0f766e",
          "#c2410c",
          "#be185d",
          "#65a30d",
          "#9333ea",
          "#0284c7",
          "#dc2626",
          "#ca8a04",
          "#16a34a",
        ]
      : [
          "#60a5fa",
          "#c084fc",
          "#22d3ee",
          "#34d399",
          "#fbbf24",
          "#fb7185",
          "#818cf8",
          "#2dd4bf",
          "#fb923c",
          "#f472b6",
          "#a3e635",
          "#e879f9",
          "#38bdf8",
          "#f87171",
          "#facc15",
          "#4ade80",
        ],
  };
}

function categoricalColorMap(labels, palette) {
  const uniqueLabels = Array.from(
    new Set(labels.map((label) => String(label || "Unknown"))),
  ).sort((left, right) => left.localeCompare(right));
  return new Map(
    uniqueLabels.map((label, index) => [
      label,
      palette[index % palette.length],
    ]),
  );
}

function normalizePublishedModels(rows) {
  const output = [];
  let fableIndex = -1;

  (Array.isArray(rows) ? rows : []).forEach((sourceRow) => {
    const isClaudeFable5 =
      sourceRow.family_id === "anthropic/claude-fable-5" ||
      sourceRow.matched_aa_family_id === "anthropic/claude-fable-5" ||
      /^claude fable 5(?:\s*\(with fallback\))?$/i.test(
        sourceRow.canonical_name ||
          sourceRow.model_name ||
          sourceRow.source_name ||
          "",
      );
    if (!isClaudeFable5) {
      output.push(sourceRow);
      return;
    }

    const normalized = {
      ...sourceRow,
      canonical_name: "Claude Fable 5",
      model_name: "Claude Fable 5",
      source_name: "Claude Fable 5",
      model_slug: "claude-fable-5",
      aliases: Array.from(
        new Set([
          ...(Array.isArray(sourceRow.aliases) ? sourceRow.aliases : []),
          "Claude Fable 5",
          "Claude Fable 5 (with fallback)",
        ]),
      ),
    };

    if (fableIndex < 0) {
      fableIndex = output.length;
      output.push(normalized);
      return;
    }

    const current = output[fableIndex];
    const currentRank = Number(current.performance_rank ?? Number.MAX_VALUE);
    const candidateRank = Number(
      normalized.performance_rank ?? Number.MAX_VALUE,
    );
    if (candidateRank < currentRank) {
      normalized.aliases = Array.from(
        new Set([...(current.aliases || []), ...(normalized.aliases || [])]),
      );
      output[fableIndex] = normalized;
    } else {
      current.aliases = Array.from(
        new Set([...(current.aliases || []), ...(normalized.aliases || [])]),
      );
    }
  });

  return output;
}

function setupTheme() {
  const toggle = document.getElementById("theme-toggle");
  if (!toggle) return;
  const sync = () => {
    const light = document.documentElement.dataset.theme === "light";
    const icon = light
      ? `<svg class="theme-moon-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20.2 15.4A8.7 8.7 0 0 1 8.6 3.8a8.8 8.8 0 1 0 11.6 11.6Z"></path></svg>`
      : `<svg class="theme-sun-icon" viewBox="0 0 24 24" aria-hidden="true"><circle class="theme-sun-core" cx="12" cy="12" r="4.6"></circle><path d="M12 1.8v3M12 19.2v3M1.8 12h3M19.2 12h3M4.8 4.8l2.1 2.1M17.1 17.1l2.1 2.1M4.8 19.2l2.1-2.1M17.1 6.9l2.1-2.1"></path></svg>`;
    toggle.innerHTML = `<span class="theme-toggle-icon">${icon}</span><span class="theme-toggle-label">${light ? "Dark mode" : "Light mode"}</span>`;
    toggle.setAttribute(
      "aria-label",
      light ? "Switch to dark mode" : "Switch to light mode",
    );
    toggle.title = light ? "Switch to dark mode" : "Switch to light mode";
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", light ? "#f5f5f5" : "#050505");
  };
  sync();
  toggle.addEventListener("click", () => {
    const next =
      document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("llmdex-theme", next);
    sync();
    if (allDataRef) {
      renderScatterPlot(allDataRef);
      renderEfficiencyChart(allDataRef);
      const selector = document.getElementById("radar-model-selector");
      const ranked = allDataRef
        .filter((row) => row.performance_rank != null)
        .sort((a, b) => a.performance_rank - b.performance_rank);
      const selected = ranked[Number(selector?.value || 0)];
      if (selected) renderRadarChart(selected);
    }
    if (sentimentDataRef) renderSentimentCharts(sentimentDataRef);
    if (familyRenderRef) {
      familyRenderRef(document.getElementById("family-selector")?.value || "");
    }
    const compSection = document.getElementById("comparison-section");
    if (compSection && compSection.style.display !== "none" && allDataRef) {
      const slugs = getSelectedSlugs();
      if (slugs.length >= 2) {
        const findModel = (slug) =>
          allDataRef.find(
            (d) =>
              d.model_slug === slug ||
              d.canonical_name === slug ||
              d.model_name === slug,
          );
        const models = slugs.map(findModel).filter(Boolean);
        if (models.length >= 2) {
          renderComparisonRadar(models);
        }
      }
    }
  });
}

async function safeInit(label, callback) {
  try {
    return await callback();
  } catch (error) {
    console.error(`${label} failed to initialize:`, error);
    return null;
  }
}

function whenPlotlyReady(callback, attempts = 0) {
  if (window.Plotly) {
    callback();
    return;
  }
  if (attempts >= 120) {
    console.warn("Chart library did not become available.");
    return;
  }
  window.setTimeout(() => whenPlotlyReady(callback, attempts + 1), 100);
}

function closestElement(target, selector) {
  return target && typeof target.closest === "function"
    ? target.closest(selector)
    : null;
}

function escapeDisplay(value) {
  const element = document.createElement("span");
  element.textContent = String(value ?? "");
  return element.innerHTML;
}

const customSelectStates = new WeakMap();

function enhanceCustomSelect(select, variant = "") {
  if (!select) return null;
  const existing = customSelectStates.get(select);
  if (existing) {
    existing.refresh();
    return existing;
  }

  let shell = select.parentElement;
  if (!shell?.classList.contains("family-selector-wrapper")) {
    shell = document.createElement("div");
    shell.className = "custom-select-shell";
    select.parentNode.insertBefore(shell, select);
    shell.appendChild(select);
  } else {
    shell.classList.add("custom-select-shell");
  }
  if (variant) shell.classList.add(`${variant}-select-shell`);

  select.classList.add("native-select-proxy");
  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "custom-select-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.innerHTML = `
    <span class="custom-select-value"></span>
    <svg class="custom-select-chevron" viewBox="0 0 20 20" aria-hidden="true">
      <path d="m5 7.5 5 5 5-5"></path>
    </svg>`;

  const menu = document.createElement("div");
  menu.className = "custom-select-menu";
  menu.setAttribute("role", "listbox");
  menu.hidden = true;
  shell.append(trigger, menu);
  const selectContext = shell.closest(
    ".table-controls, .chart-card, .history-controls, .leaderboard-pagination",
  );

  const updatePlacement = () => {
    if (menu.hidden) return;
    const triggerRect = trigger.getBoundingClientRect();
    const menuHeight = menu.offsetHeight || 140;
    const spaceBelow = window.innerHeight - triggerRect.bottom;
    const spaceAbove = triggerRect.top;
    const openUp = spaceBelow < (menuHeight + 16) && spaceAbove > spaceBelow;
    shell.classList.toggle("open-up", openUp);
    shell.classList.toggle("open-down", !openUp);
  };

  const close = () => {
    menu.hidden = true;
    shell.classList.remove("is-open", "open-up", "open-down");
    selectContext?.classList.remove("custom-select-context-open");
    if (variant === "provider") {
      shell.closest(".table-controls")?.classList.remove("provider-menu-open");
    }
    trigger.setAttribute("aria-expanded", "false");
    window.removeEventListener("scroll", updatePlacement);
    window.removeEventListener("resize", updatePlacement);
  };
  const open = () => {
    document
      .querySelectorAll(".custom-select-shell.is-open")
      .forEach((other) => {
        if (other !== shell) {
          const otherSelect = other.querySelector("select");
          const otherState = customSelectStates.get(otherSelect);
          if (otherState) {
            otherState.close();
          } else {
            other.classList.remove("is-open", "open-up", "open-down");
            other
              .closest(".table-controls, .chart-card, .history-controls, .leaderboard-pagination")
              ?.classList.remove("custom-select-context-open");
            if (other.classList.contains("provider-select-shell")) {
              other
                .closest(".table-controls")
                ?.classList.remove("provider-menu-open");
            }
            const otherMenu = other.querySelector(".custom-select-menu");
            const otherTrigger = other.querySelector(".custom-select-trigger");
            if (otherMenu) otherMenu.hidden = true;
            otherTrigger?.setAttribute("aria-expanded", "false");
          }
        }
      });
    menu.hidden = false;
    shell.classList.add("is-open");
    selectContext?.classList.add("custom-select-context-open");
    updatePlacement();
    window.addEventListener("scroll", updatePlacement, { passive: true });
    window.addEventListener("resize", updatePlacement, { passive: true });
    if (variant === "provider") {
      shell.closest(".table-controls")?.classList.add("provider-menu-open");
    }
    trigger.setAttribute("aria-expanded", "true");
  };
  const sync = () => {
    const selected =
      Array.from(select.options).find((option) => option.value === select.value) ||
      select.options[0];
    trigger.querySelector(".custom-select-value").textContent =
      selected?.textContent || "Choose an option";
    menu.querySelectorAll(".custom-select-option").forEach((optionButton) => {
      optionButton.setAttribute(
        "aria-selected",
        optionButton.dataset.value === select.value ? "true" : "false",
      );
    });
  };
  const refresh = () => {
    menu.innerHTML = "";
    Array.from(select.options).forEach((option) => {
      const optionButton = document.createElement("button");
      optionButton.type = "button";
      optionButton.className = "custom-select-option";
      optionButton.dataset.value = option.value;
      optionButton.setAttribute("role", "option");
      optionButton.disabled = option.disabled;
      optionButton.textContent = option.textContent;
      optionButton.addEventListener("click", () => {
        select.value = option.value;
        select.dispatchEvent(new Event("change", { bubbles: true }));
        sync();
        close();
        trigger.focus();
      });
      menu.appendChild(optionButton);
    });
    sync();
  };

  trigger.addEventListener("click", () => {
    if (menu.hidden) open();
    else close();
  });
  trigger.addEventListener("keydown", (event) => {
    if (["ArrowDown", "ArrowUp", "Enter", " "].includes(event.key)) {
      event.preventDefault();
      open();
      const options = Array.from(
        menu.querySelectorAll(".custom-select-option:not(:disabled)"),
      );
      const selectedIndex = Math.max(
        0,
        options.findIndex((option) => option.dataset.value === select.value),
      );
      options[selectedIndex]?.focus();
    }
  });
  menu.addEventListener("keydown", (event) => {
    const options = Array.from(
      menu.querySelectorAll(".custom-select-option:not(:disabled)"),
    );
    const current = options.indexOf(document.activeElement);
    if (event.key === "Escape") {
      close();
      trigger.focus();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const direction = event.key === "ArrowDown" ? 1 : -1;
      options[(current + direction + options.length) % options.length]?.focus();
    }
  });
  select.addEventListener("change", sync);
  document.addEventListener("pointerdown", (event) => {
    if (!shell.contains(event.target)) close();
  });

  const state = { shell, trigger, menu, refresh, sync, close };
  customSelectStates.set(select, state);
  refresh();
  return state;
}

async function initializeApp() {
  setupTheme();
  const hamburgerBtn = document.getElementById("hamburger-btn");
  const navLinks = document.getElementById("nav-links");
  if (hamburgerBtn && navLinks) {
    hamburgerBtn.addEventListener("click", () => {
      navLinks.classList.toggle("show");
    });
    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("show");
      });
    });
  }

  // Rotate the data URL every five minutes so a newly published snapshot is
  // not hidden behind a browser/CDN cache while still allowing fast reloads.
  const dataCacheVersion = Math.floor(Date.now() / 300000);
  const DATA_URLS = [
    `../data/index/latest.json?v=${dataCacheVersion}`,
    `../data/models.json?v=${dataCacheVersion}`,
  ];
  const sentimentPromise = fetch(
    `../data/sentiment/latest.json?v=${dataCacheVersion}`,
  )
    .then((response) => (response.ok ? response.json() : []))
    .catch((error) => {
      console.warn("Sentiment data could not be loaded:", error);
      return [];
    });
  const optionalJSON = (path, fallback) =>
    fetch(`${path}?v=${dataCacheVersion}`)
      .then((response) => (response.ok ? response.json() : fallback))
      .catch((error) => {
        console.warn(`Optional dataset ${path} could not be loaded:`, error);
        return fallback;
      });
  const qualityPromise = optionalJSON("../data/quality/latest.json", null);
  const familiesPromise = optionalJSON("../data/families/latest.json", {
    rows: [],
  });
  const llmstatsPromise = optionalJSON(
    "../data/cleaned/llmstats/latest.json",
    { rows: [] },
  );
  // Column descriptions are optional; the expanded Artificial Analysis values
  // are rendered directly from each model's source_details object.
  const columnDefsPromise = Promise.resolve({});
  let allData = [];

  // ── Load column definitions ──
  // ── Load main data ──
  for (const url of DATA_URLS) {
    try {
      const response = await fetch(url);
      if (response.ok) {
        allData = await response.json();
        break;
      }
    } catch (error) {
      console.warn(`Failed to load ${url}:`, error);
    }
  }

  if (allData.length === 0) {
    const banner = document.getElementById("banner-area");
    if (banner) {
      banner.innerHTML = `<div class="error-msg">
        <i class="fas fa-exclamation-triangle"></i>
        Data loading failed. Ensure the pipeline has been run successfully.
      </div>`;
    }
    return;
  }

  // Artificial Analysis publishes the fallback deployment while LLMStats uses
  // the base family label. They are one approved identity in LLMDEX, so keep a
  // single representative row and one visible name across every dashboard.
  allData = normalizePublishedModels(allData);

  // Family Growth Explorer reads from allData directly (no separate history fetch needed)

  // ── Remove skeleton states ──
  document
    .querySelectorAll(".skeleton")
    .forEach((el) => el.classList.remove("skeleton"));
  document
    .querySelectorAll(".skeleton-chart")
    .forEach((el) => el.classList.remove("skeleton-chart"));

  // ── Check dataset completeness ──
  const sources = new Set();
  allData.forEach((d) => {
    if (d.sources) {
      (typeof d.sources === "string"
        ? JSON.parse(d.sources)
        : d.sources
      ).forEach((s) => sources.add(s));
    }
  });

  if (!sources.has("Artificial Analysis")) {
    const banner = document.getElementById("banner-area");
    if (banner) {
      banner.innerHTML = `<div class="dataset-warning glass">
        <i class="fas fa-exclamation-circle"></i>
        <strong>Dataset unavailable:</strong> Artificial Analysis did not contribute
        to this snapshot. Performance rankings are intentionally withheld.
      </div>`;
    }
  }

  allDataRef = allData;
  // Render the General leaderboard immediately. Optional source contracts load
  // in parallel below and must never hold the primary table behind the network.
  safeInit("AI Advisor chat", () => setupChatbot(allData));
  safeInit("Dashboard", () => renderDashboard(allData));
  safeInit("Metric explanations", setupMetricHelp);
  safeInit("Leaderboard tabs", () => setupLeaderboardTabs(allData));
  safeInit("Sorting", () => setupSorting(allData));
  safeInit("Comparison", () => setupComparison(allData));
  safeInit("Model details drawer", () => setupModelDetailsDrawer());
  safeInit("Leaderboard pagination", () => setupLeaderboardPagination());
  safeInit("Capability leaderboards", () => setupCapabilityLeaderboards());
  safeInit("Priority advisor", () => setupAdvisor(allData));
  safeInit("Family explorer", () => setupFamilyExplorerModern(allData));
  safeInit("Leaderboard scrolling", () => setupTableScrollMirror());
  sentimentPromise.then((sentimentData) => {
    sentimentDataRef = sentimentData;
    whenPlotlyReady(() =>
      safeInit("Model sentiment", () => renderSentimentPanel(sentimentData)),
    );
  });

  columnDefsPromise.then((columnDefs) => setupTooltips(columnDefs));

  // ── Filters ──
  const searchInput = document.getElementById("search-input");
  const providerFilter = document.getElementById("provider-filter");
  const availabilityFilter = document.getElementById("availability-filter");
  const resetFilters = document.getElementById("reset-filters-btn");
  enhanceCustomSelect(providerFilter, "provider");
  enhanceCustomSelect(availabilityFilter, "availability");

  let pendingFilterFrame = 0;
  const filterData = () => {
    leaderboardPagination.currentPage = 1;
    window.cancelAnimationFrame(pendingFilterFrame);
    pendingFilterFrame = window.requestAnimationFrame(renderCurrentLeaderboard);
  };

  searchInput.addEventListener("input", filterData);
  providerFilter.addEventListener("change", filterData);
  availabilityFilter.addEventListener("change", filterData);
  resetFilters?.addEventListener("click", () => {
    searchInput.value = "";
    providerFilter.value = "All";
    availabilityFilter.value = "All";
    [providerFilter, availabilityFilter].forEach((select) => {
      customSelectStates.get(select)?.sync();
    });
    currentSort = { field: null, direction: null };
    leaderboardPagination.currentPage = 1;
    renderCurrentLeaderboard();
  });

  [qualityContractRef, familiesContractRef, llmstatsRowsRef] =
    await Promise.all([
      qualityPromise,
      familiesPromise,
      llmstatsPromise.then((contract) =>
        Array.isArray(contract) ? contract : contract.rows || [],
      ),
    ]);
  updateActiveSourceCount(allDataRef || []);
  safeInit("Data quality", () => renderDataQuality(qualityContractRef));
  renderConsensusDashboardMetrics();
}

function updateActiveSourceCount(data = allDataRef || []) {
  const allSources = new Set();
  (Array.isArray(data) ? data : []).forEach((d) => {
    if (d && d.sources) {
      const sourcesList =
        typeof d.sources === "string" ? JSON.parse(d.sources) : d.sources;
      if (Array.isArray(sourcesList)) {
        sourcesList.forEach((s) => allSources.add(s));
      }
    }
  });

  const hasLLMStatsInQuality = Boolean(qualityContractRef?.sources?.llmstats);
  const hasLLMStatsInRows =
    Array.isArray(llmstatsRowsRef) && llmstatsRowsRef.length > 0;
  const hasLLMStatsInCapabilities = Object.values(
    capabilityContracts || {},
  ).some((contract) => contract && contract.source === "LLMStats");

  if (
    hasLLMStatsInQuality ||
    hasLLMStatsInRows ||
    hasLLMStatsInCapabilities
  ) {
    allSources.add("LLMStats");
  }

  const count = allSources.size;
  const labelText = `${count} active source${count === 1 ? "" : "s"}`;

  const sourceCountEl = document.getElementById("source-count");
  if (sourceCountEl) {
    sourceCountEl.textContent = labelText;
  }
  const heroSourceCount = document.getElementById("hero-source-count");
  if (heroSourceCount) {
    heroSourceCount.textContent = labelText;
  }
}

initializeApp();

function filterModels(
  data,
  query,
  provider,
  availability = "All",
) {
  return data.filter((d) => {
    const name = (
      d.source_name ||
      d.canonical_name ||
      d.model_name ||
      ""
    ).toLowerCase();
    const matchesSearch = name.includes(query);
    const normalizedProvider =
      d.provider === "Moonshot" || d.provider === "MoonshotAI"
        ? "Moonshot AI"
        : d.provider;
    const matchesProvider =
      provider === "All" ||
      normalizedProvider === provider ||
      (provider === "Other" &&
        ![
          "OpenAI",
          "Anthropic",
          "Google",
          "Meta",
          "DeepSeek",
          "Mistral AI",
          "Alibaba",
          "Zhipu AI",
          "xAI",
          "Moonshot AI",
          "MiniMax",
        ].includes(normalizedProvider));
    const matchesAvailability =
      availability === "All" ||
      d.availability_class === availability ||
      (availability === "sota" && (d.is_sota || d.is_open_sota));
    return (
      matchesSearch &&
      matchesProvider &&
      matchesAvailability
    );
  });
}

// ══════════════════════════════════════════════════════════════
// DASHBOARD RENDERER
// ══════════════════════════════════════════════════════════════

function renderDashboard(data) {
  if (!data || data.length === 0) return;

  const displayName = (m) => m.canonical_name || m.model_name || "Unknown";

  // ── Top Performer (by performance_rank) ──
  const perfRanked = data
    .filter((d) => d.performance_rank != null)
    .sort((a, b) => a.performance_rank - b.performance_rank);
  const topPerf = perfRanked[0];
  if (topPerf) {
    document.getElementById("top-model").textContent = displayName(topPerf);
    document.getElementById("top-score").textContent =
      topPerf.adjusted_performance != null
        ? `Intelligence: ${topPerf.adjusted_performance.toFixed(1)}`
        : topPerf.performance_index != null
          ? `Performance: ${topPerf.performance_index.toFixed(1)}`
          : "Performance: N/A";

    const heroTopModel = document.getElementById("hero-top-model");
    const heroTopScore = document.getElementById("hero-top-score");
    if (heroTopModel) heroTopModel.textContent = displayName(topPerf);
    if (heroTopScore) {
      const score =
        topPerf.adjusted_performance ?? topPerf.performance_index ?? null;
      heroTopScore.textContent =
        score != null ? score.toFixed(1) : "N/A";
    }
  }

  // ── Best Value (by value_rank) ──
  const valueRanked = data
    .filter((d) => d.value_rank != null)
    .sort((a, b) => a.value_rank - b.value_rank);
  const topVal = valueRanked[0];
  if (topVal) {
    document.getElementById("val-model").textContent = displayName(topVal);
    document.getElementById("val-score").textContent =
      topVal.composite_index != null
        ? `Composite: ${topVal.composite_index.toFixed(1)}`
        : "N/A";
    const heroValueModel = document.getElementById("hero-value-model");
    if (heroValueModel) heroValueModel.textContent = displayName(topVal);
  }

  // ── Most Efficient ──
  const effRanked = data
    .filter((d) => d.efficiency_rank != null)
    .sort((a, b) => a.efficiency_rank - b.efficiency_rank);
  const topEff = effRanked[0];
  if (topEff) {
    document.getElementById("eff-model").textContent = displayName(topEff);
    document.getElementById("eff-score").textContent =
      topEff.efficiency_score != null
        ? `Efficiency: ${topEff.efficiency_score.toFixed(1)}th pctl`
        : "N/A";
  } else {
    document.getElementById("eff-model").textContent = "N/A";
    document.getElementById("eff-score").textContent = "N/A";
  }

  document.getElementById("total-models").textContent = data.length;
  const heroModelCount = document.getElementById("hero-model-count");
  if (heroModelCount) heroModelCount.textContent = data.length.toLocaleString();

  updateActiveSourceCount(data);

  const snapshotDate =
    data.find((row) => row.snapshot_date || row.last_updated)?.snapshot_date ||
    data.find((row) => row.last_updated)?.last_updated;
  const heroSnapshotDate = document.getElementById("hero-snapshot-date");
  if (heroSnapshotDate) heroSnapshotDate.textContent = snapshotDate || "N/A";

  renderConsensusDashboardMetrics(data);

  populateTable(data, data, "performance-tab");

  // Let the key metrics and leaderboard paint before Plotly builds charts.
  const renderCharts = () => {
    whenPlotlyReady(() => {
      renderScatterPlot(data);
      renderEfficiencyChart(data);
      setupRadarChart(data, topPerf || valueRanked[0]);
    });
  };
  if ("requestIdleCallback" in window) {
    window.requestIdleCallback(renderCharts, { timeout: 1500 });
  } else {
    window.setTimeout(renderCharts, 0);
  }
}

function colorForModel(value) {
  const colors = chartTheme().categorical;
  const text = String(value || "model");
  let hash = 0;
  for (let index = 0; index < text.length; index += 1) {
    hash = (hash * 31 + text.charCodeAt(index)) >>> 0;
  }
  return colors[hash % colors.length];
}

function renderConsensusDashboardMetrics(data = allDataRef || []) {
  const familyRows = familiesContractRef?.rows || [];
  const consensusRanked = familyRows
    .filter((row) => row.llmdex_score != null)
    .sort((a, b) => a.llmdex_rank - b.llmdex_rank);
  const topLLMDEX = consensusRanked[0];
  const openLeaders = familyRows.filter((row) => row.is_open_sota);
  const openSota = openLeaders[0];
  const leaderNames = (leaders) => leaders.map((row) => row.canonical_family_name)
    .sort().join(" / ") || "Pending";
  const setText = (id, value) => {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
  };
  setText(
    "top-llmdex-model",
    leaderNames(consensusRanked.filter((row) => row.llmdex_score === topLLMDEX?.llmdex_score)),
  );
  setText(
    "top-llmdex-score",
    topLLMDEX?.llmdex_score == null
      ? "Consensus unavailable"
      : `LLMDEX: ${Number(topLLMDEX.llmdex_score).toFixed(1)}`,
  );
  setText("open-sota-model", leaderNames(openLeaders));
  setText(
    "open-sota-score",
    openSota?.llmdex_score == null
      ? "No eligible open family"
      : `LLMDEX: ${Number(openSota.llmdex_score).toFixed(1)}`,
  );
  setText(
    "matched-families",
    String(
      qualityContractRef?.counts?.matched_families ??
        consensusRanked.length,
    ),
  );
  const snapshotDate =
    data.find((row) => row.snapshot_date || row.last_updated)?.snapshot_date ||
    data.find((row) => row.last_updated)?.last_updated;
  setText("last-updated", snapshotDate || "N/A");
  setText(
    "last-updated-status",
    qualityContractRef?.status === "healthy" && !staleSources(qualityContractRef).length
      ? "All source checks passed"
      : "Review source health",
  );
}

// ══════════════════════════════════════════════════════════════
// LEADERBOARD TABS (Part 1 + Part 9)
// ══════════════════════════════════════════════════════════════

const TAB_DESCRIPTIONS = {
  "performance-tab": `<strong>Performance Leaderboard:</strong> Published
    intelligence scores are used unchanged. No cost, speed, or completeness
    penalty influences Performance rank.`,
  "value-tab": `<strong>Value Leaderboard:</strong> Composite ranking blending 50% Performance + 
    30% Cost Efficiency + 20% Speed. Performance and pricing are required; when
    speed is unavailable, its weight redistributes between performance and cost.`,
  "efficiency-tab": `<strong>Efficiency Leaderboard:</strong> Performance per dollar. Only models
    with valid pricing and adjusted performance ≥ 25 are included, and percentiles
    are calculated solely within that eligible population.`,
};

function setupLeaderboardTabs(data) {
  const tabs = document.querySelectorAll(".tab-btn");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");

      const tabId = tab.dataset.tab;
      currentTab = tabId;
      currentCapability = "general";
      leaderboardPagination.currentPage = 1;

      // Reset column sort when switching tabs
      currentSort = { field: null, direction: null };

      // Update description
      document.getElementById("tab-description-text").innerHTML =
        TAB_DESCRIPTIONS[tabId];

      // Re-populate table
      renderCurrentLeaderboard();
    });
  });
}

const CAPABILITY_CONFIGS = {
  coding: { title: "Coding", source: "LLMStats" },
  math: { title: "Math", source: "LLMStats" },
  reasoning: { title: "Reasoning", source: "LLMStats" },
  writing: { title: "Writing", source: "LLMStats" },
  research: { title: "Research", source: "LLMStats" },
  long_context: { title: "Long Context", source: "LLMStats" },
  tool_calling: { title: "Tool Calling", source: "LLMStats" },
};

async function loadCapabilityContract(capability) {
  if (capabilityContracts[capability]) {
    return capabilityContracts[capability];
  }
  const version = Math.floor(Date.now() / 300000);
  const response = await fetch(
    `../data/capabilities/${capability}.json?v=${version}`,
  );
  if (!response.ok) {
    throw new Error(`${capability} leaderboard returned ${response.status}`);
  }
  capabilityContracts[capability] = await response.json();
  updateActiveSourceCount(allDataRef || []);
  return capabilityContracts[capability];
}

function setupCapabilityLeaderboards() {
  const selector = document.getElementById("capability-selector");
  if (!selector) return;
  enhanceCustomSelect(selector, "capability");
  selector.addEventListener("change", () => switchCapability(selector.value));
  syncLeaderboardSourceViewer("general");
}

function syncLeaderboardSourceViewer(capability = currentCapability) {
  const viewer = document.getElementById("leaderboard-source-viewer");
  if (!viewer) return;
  const source =
    capability === "general"
      ? "Source: Artificial Analysis"
      : "Source: LLMStats";
  viewer.innerHTML = `
    <span class="source-viewer-dot" aria-hidden="true"></span>
    <span><strong>${source}</strong> · Latest successfully processed snapshot</span>
  `;
}

async function switchCapability(capability) {
  currentCapability = capability || "general";
  currentSort = { field: null, direction: null };
  leaderboardPagination.currentPage = 1;
  syncLeaderboardSourceViewer(currentCapability);
  const selector = document.getElementById("capability-selector");
  if (selector && selector.value !== currentCapability) {
    selector.value = currentCapability;
  }
  customSelectStates.get(selector)?.sync();
  const general = currentCapability === "general";
  document.getElementById("general-leaderboard-tabs").hidden = !general;
  document.getElementById("compare-btn").hidden = !general;
  const tabDescription = document.getElementById("tab-description-text");
  const attribution = document.getElementById("leaderboard-attribution");
  if (general) {
    tabDescription.innerHTML = TAB_DESCRIPTIONS[currentTab];
    attribution.innerHTML =
      'General intelligence, pricing and API performance data from <a href="https://artificialanalysis.ai/leaderboards/models" target="_blank" rel="noopener">Artificial Analysis</a>.';
    renderCurrentLeaderboard();
    return;
  }

  const config = CAPABILITY_CONFIGS[currentCapability];
  tabDescription.innerHTML = `<strong>${escapeDisplay(config.title)} Leaderboard:</strong> Source-native LLMStats names, category scores, and ranks. Missing benchmark values remain unavailable and never become zero.`;
  attribution.innerHTML = `Capability rankings and benchmark data from <a href="https://llm-stats.com/leaderboards/llm-leaderboard" target="_blank" rel="noopener">LLMStats</a>.`;
  const tbody = document.querySelector("#models-table tbody");
  tbody.innerHTML =
    '<tr><td class="table-loading-state">Loading source-native capability data…</td></tr>';
  try {
    await loadCapabilityContract(currentCapability);
    renderCurrentLeaderboard();
  } catch (error) {
    console.error(error);
    tbody.innerHTML =
      '<tr><td class="table-error-state">This capability snapshot is unavailable. The last healthy General view remains unchanged.</td></tr>';
  }
}


function getPaginationRange(current, total) {
  if (total <= 7) {
    return Array.from({ length: total }, (_, i) => i + 1);
  }
  if (current <= 4) {
    return [1, 2, 3, 4, 5, "...", total];
  }
  if (current >= total - 3) {
    return [1, "...", total - 4, total - 3, total - 2, total - 1, total];
  }
  return [1, "...", current - 1, current, current + 1, "...", total];
}

function goToLeaderboardPage(page) {
  if (page < 1 || page === leaderboardPagination.currentPage) return;
  leaderboardPagination.currentPage = page;
  renderCurrentLeaderboard();
  const wrapper = document.getElementById("table-wrapper");
  if (wrapper) {
    wrapper.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function setLeaderboardPageSize(newSize) {
  const size = parseInt(newSize, 10);
  if (!size || size === leaderboardPagination.pageSize) return;
  leaderboardPagination.pageSize = size;
  leaderboardPagination.currentPage = 1;
  renderCurrentLeaderboard();
}

function renderLeaderboardPagination(totalRows, startIndex, endIndex, totalPages) {
  const container = document.getElementById("leaderboard-pagination");
  if (!container) return;

  if (totalRows === 0) {
    container.style.display = "none";
    return;
  }
  container.style.display = "flex";

  const current = leaderboardPagination.currentPage;
  const fromNum = startIndex + 1;
  const toNum = endIndex;

  const fromEl = document.getElementById("pagination-from");
  const toEl = document.getElementById("pagination-to");
  const totalEl = document.getElementById("pagination-total");
  if (fromEl) fromEl.textContent = fromNum;
  if (toEl) toEl.textContent = toNum;
  if (totalEl) totalEl.textContent = totalRows;

  const isFirst = current <= 1;
  const isLast = current >= totalPages;

  const firstBtn = document.getElementById("pagination-first-btn");
  const prevBtn = document.getElementById("pagination-prev-btn");
  const nextBtn = document.getElementById("pagination-next-btn");
  const lastBtn = document.getElementById("pagination-last-btn");

  if (firstBtn) {
    firstBtn.disabled = isFirst;
    firstBtn.dataset.page = "1";
  }
  if (prevBtn) {
    prevBtn.disabled = isFirst;
    prevBtn.dataset.page = String(current - 1);
  }
  if (nextBtn) {
    nextBtn.disabled = isLast;
    nextBtn.dataset.page = String(current + 1);
  }
  if (lastBtn) {
    lastBtn.disabled = isLast;
    lastBtn.dataset.page = String(totalPages);
  }

  const mobCur = document.getElementById("pagination-mobile-current");
  const mobTot = document.getElementById("pagination-mobile-total");
  if (mobCur) mobCur.textContent = current;
  if (mobTot) mobTot.textContent = totalPages;

  const pagesContainer = document.getElementById("pagination-pages");
  if (pagesContainer) {
    const pageRange = getPaginationRange(current, totalPages);
    let pagesHtml = "";
    pageRange.forEach((item) => {
      if (item === "...") {
        pagesHtml += `<span class="pagination-ellipsis" aria-hidden="true">&hellip;</span>`;
      } else {
        const isCurrent = item === current;
        pagesHtml += `
          <button
            type="button"
            class="pagination-btn pagination-page-btn ${isCurrent ? "active" : ""}"
            data-page="${item}"
            aria-label="Go to page ${item}"
            ${isCurrent ? 'aria-current="page"' : ""}
          >
            ${item}
          </button>
        `;
      }
    });
    pagesContainer.innerHTML = pagesHtml;
  }

  const pageSizeSelect = document.getElementById("pagination-page-size");
  if (pageSizeSelect && pageSizeSelect.value !== String(leaderboardPagination.pageSize)) {
    pageSizeSelect.value = String(leaderboardPagination.pageSize);
    customSelectStates.get(pageSizeSelect)?.sync();
  }
}

function setupLeaderboardPagination() {
  const container = document.getElementById("leaderboard-pagination");
  if (!container) return;

  const controls = document.getElementById("pagination-controls");
  if (controls) {
    controls.addEventListener("click", (e) => {
      const btn = closestElement(e.target, ".pagination-btn");
      if (!btn || btn.disabled) return;
      const page = parseInt(btn.dataset.page, 10);
      if (page && !isNaN(page)) {
        goToLeaderboardPage(page);
      }
    });
  }

  const pageSizeSelect = document.getElementById("pagination-page-size");
  if (pageSizeSelect) {
    enhanceCustomSelect(pageSizeSelect, "pagination");
    pageSizeSelect.addEventListener("change", (e) => {
      setLeaderboardPageSize(e.target.value);
    });
  }
}

function renderCurrentLeaderboard() {
  const query = (document.getElementById("search-input")?.value || "")
    .trim()
    .toLowerCase();
  const provider = document.getElementById("provider-filter")?.value || "All";
  const availability =
    document.getElementById("availability-filter")?.value || "All";
  if (currentCapability === "general") {
    const filtered = filterModels(
      allDataRef || [],
      query,
      provider,
      availability,
    );
    populateTable(filtered, allDataRef || [], currentTab);
    return;
  }
  const contract = capabilityContracts[currentCapability];
  if (!contract) return;
  const filtered = filterModels(
    contract.rows || [],
    query,
    provider,
    availability,
  );
  populateCapabilityTable(filtered, contract);
}

function capabilityObservationValue(row, benchmarkId) {
  return row.benchmark_observations?.[benchmarkId]?.value ?? null;
}

function populateCapabilityTable(rows, contract) {
  const headerRow = document.getElementById("table-header-row");
  const tbody = document.querySelector("#models-table tbody");
  const benchmarkColumns = contract.benchmark_columns || [];
  const columns = [
    { key: "category_rank", label: "Rank", sortable: true },
    { key: "source_name", label: "Model", sortable: true },
    { key: "provider", label: "Provider", sortable: true },
    { key: "category_score", label: `${CAPABILITY_CONFIGS[currentCapability]?.title || "Capability"} Score`, sortable: true },
    { key: "license", label: "License", sortable: true },
    ...benchmarkColumns.map((benchmark) => ({
      key: benchmark.benchmark_id,
      label: benchmark.canonical_name,
      sortable: true,
      benchmark: true,
      sourcePopulation: benchmark.source_population,
      benchmarkMeta: benchmark,
    })),
  ];

  const capabilityHelpMap = window.__capabilityHelpMap || new Map();
  window.__capabilityHelpMap = capabilityHelpMap;

  headerRow.innerHTML = "";
  columns.forEach((column) => {
    const th = document.createElement("th");
    let infoBtnHtml = "";
    if (column.key === "category_score") {
      const capTitle = CAPABILITY_CONFIGS[currentCapability]?.title || "Capability";
      const key = `cap_cat_${currentCapability}`;
      capabilityHelpMap.set(key, {
        title: `${capTitle} Score`,
        definition: "The source-native LLMStats category score used for this capability leaderboard.",
        formula: "Published by LLMStats; LLMDEX preserves the source-native score and order.",
        sources: "LLMStats",
        limitations: "Benchmark coverage and source population vary by capability. Missing values remain unavailable and are not treated as zero.",
      });
      infoBtnHtml = ` <button class="info-icon column-info-btn" type="button" data-capability-help="${key}" aria-label="Explain ${escapeDisplay(capTitle)} Score" aria-expanded="false"><i class="fas fa-info-circle" aria-hidden="true"></i></button>`;
    } else if (column.benchmark && column.benchmarkMeta) {
      const b = column.benchmarkMeta;
      const key = `cap_bm_${currentCapability}_${b.benchmark_id || column.key}`;
      const desc = b.definition || b.description || "A source-native benchmark observation published in the current LLMStats capability contract.";
      const unitText = b.unit ? `Unit: ${b.unit}. ` : "";
      const dirText = b.higher_is_better !== undefined ? (b.higher_is_better ? "Higher is better. " : "Lower is better. ") : "";
      const popText = b.source_population ? `Published population: ${b.source_population} models.` : "";
      const formulaStr = [unitText, dirText, popText].filter(Boolean).join("") || "Published score";

      capabilityHelpMap.set(key, {
        title: b.canonical_name || column.label,
        definition: desc,
        formula: formulaStr,
        sources: "LLMStats",
        limitations: "Coverage, model versions, and evaluation methodology follow the upstream source. Missing benchmark values remain unavailable.",
      });
      infoBtnHtml = ` <button class="info-icon column-info-btn" type="button" data-capability-help="${key}" aria-label="Explain ${escapeDisplay(column.label)}" aria-expanded="false"><i class="fas fa-info-circle" aria-hidden="true"></i></button>`;
    }

    const popHtml = column.sourcePopulation
      ? `<small class="benchmark-coverage">${Number(column.sourcePopulation).toLocaleString()} models</small>`
      : "";

    th.innerHTML = `${escapeDisplay(column.label)}${infoBtnHtml}${
      popHtml ? `<br>${popHtml}` : ""
    }`;
    if (column.sortable) {
      th.classList.add("sortable");
      th.dataset.sort = column.key;
      th.insertAdjacentHTML(
        "beforeend",
        ' <span class="sort-indicator"></span>',
      );
    }
    headerRow.appendChild(th);
  });
  const tableRows = [...rows];
  if (currentSort.field) {
    tableRows.sort((a, b) => {
      const getValue = (row) =>
        currentSort.field in row
          ? row[currentSort.field]
          : capabilityObservationValue(row, currentSort.field);
      const va = getValue(a);
      const vb = getValue(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const result =
        typeof va === "number" && typeof vb === "number"
          ? va - vb
          : String(va).localeCompare(String(vb));
      return currentSort.direction === "asc" ? result : -result;
    });
  } else {
    tableRows.sort((a, b) => {
      if (a.category_rank == null && b.category_rank == null) return 0;
      if (a.category_rank == null) return 1;
      if (b.category_rank == null) return -1;
      return a.category_rank - b.category_rank;
    });
  }
  tbody.innerHTML = "";
  if (!tableRows.length) {
    tbody.innerHTML = `<tr><td colspan="${columns.length}" class="table-empty-state">No source rows match the current filters.</td></tr>`;
    renderLeaderboardPagination(0, 0, 0, 0);
    return;
  }

  const totalRows = tableRows.length;
  const totalPages = Math.max(1, Math.ceil(totalRows / leaderboardPagination.pageSize));
  if (leaderboardPagination.currentPage > totalPages) {
    leaderboardPagination.currentPage = totalPages;
  }
  if (leaderboardPagination.currentPage < 1) {
    leaderboardPagination.currentPage = 1;
  }
  const startIndex = (leaderboardPagination.currentPage - 1) * leaderboardPagination.pageSize;
  const endIndex = Math.min(startIndex + leaderboardPagination.pageSize, totalRows);
  const pagedRows = tableRows.slice(startIndex, endIndex);

  const capabilityFragment = document.createDocumentFragment();
  pagedRows.forEach((row) => {
    const tr = document.createElement("tr");
    tr.dataset.sourceModelId = row.source_model_id || "";
    tr.style.setProperty("--row-color", colorForModel(row.source_name));
    columns.forEach((column) => {
      const td = document.createElement("td");
      if (column.key === "category_rank") {
        td.textContent =
          row.category_rank == null ? "—" : `#${Number(row.category_rank).toFixed(Number(row.category_rank) % 1 ? 1 : 0)}`;
      } else if (column.key === "source_name") {
        td.innerHTML = `<div class="source-model-cell">
          <div class="model-title-line">
            <strong title="${escapeDisplay(row.source_name)}">${escapeDisplay(row.source_name)}</strong>
            <button class="model-details-btn model-info-btn" type="button"
              data-family-id="${escapeDisplay(row.matched_aa_family_id || row.family_id || "")}"
              data-source-model-id="${escapeDisplay(row.source_model_id || "")}"
              aria-label="Open details and benchmarks for ${escapeDisplay(row.source_name)}">
              <i class="fas fa-info" aria-hidden="true"></i>
            </button>
          </div>
          <div class="model-badges">${renderModelBadges(row)}</div>
        </div>`;
      } else if (column.key === "provider") {
        td.textContent = row.provider || "—";
      } else if (column.key === "license") {
        td.textContent = row.license || "—";
      } else if (column.key === "category_score") {
        td.innerHTML =
          row.category_score == null
            ? '<span class="na-badge">—</span>'
            : `<strong class="capability-score">${Number(row.category_score).toFixed(1)}</strong>`;
      } else if (column.benchmark) {
        const value = capabilityObservationValue(row, column.key);
        td.classList.add("benchmark-value-cell");
        td.innerHTML =
          value == null
            ? '<span class="na-badge">—</span>'
            : Number(value).toFixed(1);
      }
      tr.appendChild(td);
    });
    capabilityFragment.appendChild(tr);
  });
  tbody.appendChild(capabilityFragment);
  window.requestAnimationFrame(syncTableScrollWidth);
  renderLeaderboardPagination(totalRows, startIndex, endIndex, totalPages);
}

// ══════════════════════════════════════════════════════════════
// SCATTER PLOT
// ══════════════════════════════════════════════════════════════

function renderScatterPlot(data) {
  const theme = chartTheme();
  const plotData = data.filter(
    (d) => d.blended_cost_per_1m != null && d.performance_index != null,
  );

  if (plotData.length === 0) {
    document.getElementById("scatter-chart").innerHTML =
      '<p style="text-align:center;color:var(--text-secondary);padding:2rem">No models with both cost and performance data available.</p>';
    return;
  }

  const modelColors = categoricalColorMap(
    plotData.map((row) => row.canonical_name || row.model_name),
    theme.categorical,
  );
  const trace = {
    x: plotData.map((d) => d.blended_cost_per_1m),
    y: plotData.map((d) => d.adjusted_performance || d.performance_index),
    text: plotData.map((d) => {
      const name = d.canonical_name || d.model_name;
      const cf =
        d.confidence_factor != null
          ? ` (CF: ${(d.confidence_factor * 100).toFixed(0)}%)`
          : "";
      return `${name}${cf}`;
    }),
    customdata: plotData.map((d) => d.provider || "Other"),
    mode: "markers",
    type: "scatter",
    hovertemplate:
      "<b>%{text}</b><br>Provider: %{customdata}<br>Cost: $%{x:.2f}/1M<br>Intelligence: %{y:.1f}<extra></extra>",
    marker: {
      size: plotData.map((d) => 8 + (d.confidence_factor || 0.5) * 10),
      color: plotData.map(
        (d) =>
          modelColors.get(d.canonical_name || d.model_name) || theme.strong,
      ),
      opacity: 0.9,
      line: { color: theme.text, width: 1 },
    },
  };

  const isMobile = window.innerWidth <= 768;
  const layout = {
    title: {
      text: isMobile
        ? "Perf. vs Cost Frontier"
        : "Model Intelligence vs Cost",
      font: { color: theme.text, size: isMobile ? 11 : undefined },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: isMobile ? { l: 40, r: 25, t: 30, b: 40 } : undefined,
    xaxis: {
      title: isMobile ? "Cost ($)" : "Blended Cost per 1M Tokens ($)",
      type: "log",
      color: theme.muted,
      gridcolor: theme.grid,
      tickfont: { size: isMobile ? 10 : 12 },
    },
    yaxis: {
      title: isMobile ? "Adj. Perf" : "Adjusted Performance (0-100)",
      color: theme.muted,
      gridcolor: theme.grid,
      tickfont: { size: isMobile ? 10 : 12 },
    },
    hovermode: "closest",
    hoverlabel: {
      bgcolor: theme.panel,
      bordercolor: theme.strong,
      font: { color: theme.text },
      align: "left",
    },
  };

  Plotly.newPlot("scatter-chart", [trace], layout, {
    responsive: true,
    displayModeBar: false,
  });
}

// ══════════════════════════════════════════════════════════════
// EFFICIENCY CHART (Part 3 — Percentile Normalization)
// ══════════════════════════════════════════════════════════════

function renderEfficiencyChart(data) {
  const theme = chartTheme();
  const validEfficiency = data.filter(
    (d) => d.efficiency_score != null && d.efficiency_rank != null,
  );

  validEfficiency.sort((a, b) => a.efficiency_rank - b.efficiency_rank);
  const top10 = validEfficiency.slice(0, 10).reverse();
  const modelColors = categoricalColorMap(
    validEfficiency.map((row) => row.canonical_name || row.model_name),
    theme.categorical,
  );

  if (top10.length === 0) {
    document.getElementById("bar-chart").innerHTML =
      '<p style="text-align:center;color:var(--text-secondary);padding:2rem">No models with valid efficiency data available.</p>';
    return;
  }

  const trace = {
    x: top10.map((d) => d.efficiency_score),
    y: top10.map((d) => d.canonical_name || d.model_name),
    type: "bar",
    orientation: "h",
    marker: {
      color: top10.map(
        (row) =>
          modelColors.get(row.canonical_name || row.model_name) || theme.strong,
      ),
      line: { color: theme.text, width: 0.7 },
    },
    text: top10.map((d) => `${d.efficiency_score.toFixed(1)} pctl`),
    textposition: "outside",
    textfont: {
      color: theme.text,
      size: 11,
    },
    cliponaxis: false,
  };

  const isMobile = window.innerWidth <= 768;
  const layout = {
    title: {
      text: `Top ${top10.length} Most Efficient${isMobile ? "" : " (Percentile Rank)"}`,
      font: { color: theme.text, size: isMobile ? 13 : undefined },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    xaxis: {
      title: isMobile ? "Percentile" : "Efficiency Percentile (0-100)",
      color: theme.muted,
      gridcolor: theme.grid,
      range: [0, 108],
      tickfont: { size: isMobile ? 10 : 12 },
    },
    yaxis: {
      color: theme.text,
      automargin: true,
      tickfont: { size: isMobile ? 8 : 12 },
    },
    margin: isMobile ? { l: 120, r: 12, t: 38, b: 40 } : { l: 230, r: 24, t: 54, b: 52 },
    height: isMobile ? 430 : 490,
  };

  Plotly.newPlot("bar-chart", [trace], layout, {
    responsive: true,
    displayModeBar: false,
  });
}

// ══════════════════════════════════════════════════════════════
// RADAR CHART
// ══════════════════════════════════════════════════════════════

function setupRadarChart(data, defaultModel) {
  const selector = document.getElementById("radar-model-selector");
  if (!selector) return;

  const ranked = data
    .filter((d) => d.performance_rank != null)
    .sort((a, b) => a.performance_rank - b.performance_rank);

  selector.innerHTML = "";
  ranked.forEach((m, i) => {
    const opt = document.createElement("option");
    const name = m.canonical_name || m.model_name;
    opt.value = i.toString();
    opt.textContent = `#${m.performance_rank || "?"} ${name}`;
    selector.appendChild(opt);
  });
  enhanceCustomSelect(selector, "radar");

  const findModel = (val) => ranked[parseInt(val)];

  if (defaultModel) renderRadarChart(defaultModel);

  selector.addEventListener("change", () => {
    const model = findModel(selector.value);
    if (model) renderRadarChart(model);
  });
}

function renderRadarChart(model) {
  if (!model) return;
  const theme = chartTheme();

  const axes = [
    {
      name: "Intelligence",
      val: model.intelligence_score,
      available: model.intelligence_score != null,
    },
    {
      name: "Coding",
      val: model.coding_score,
      available: model.coding_score != null,
    },
    {
      name: "GPQA",
      val: model.gpqa,
      available: model.gpqa != null,
    },
    {
      name: "Cost Efficiency",
      val: model.cost_index,
      available: model.cost_index != null,
    },
    {
      name: "Speed",
      val: model.speed_index,
      available: model.speed_index != null,
    },
  ];

  const filteredR = [];
  const filteredTheta = [];
  axes.forEach((a) => {
    if (a.available) {
      filteredR.push(a.val);
      filteredTheta.push(a.name);
    }
  });

  if (filteredR.length === 0) {
    document.getElementById("radar-chart").innerHTML =
      '<p style="text-align:center;color:var(--text-secondary);padding:2rem">No data available for this model.</p>';
    return;
  }

  const rPlot = [...filteredR, filteredR[0]];
  const thetaPlot = [...filteredTheta, filteredTheta[0]];

  const naAxes = axes.filter((a) => !a.available).map((a) => a.name);
  const titleSuffix = naAxes.length > 0 ? `\n(${naAxes.join(", ")}: N/A)` : "";
  const cfLabel =
    model.confidence_factor != null
      ? ` | CF: ${(model.confidence_factor * 100).toFixed(0)}%`
      : "";

  const trace = {
    type: "scatterpolar",
    r: rPlot,
    theta: thetaPlot,
    fill: "toself",
    name: model.canonical_name || model.model_name,
    line: { color: theme.strong, width: 2 },
    fillcolor: theme.fill,
  };

  const isMobile = window.innerWidth <= 768;
  const layout = {
    title: {
      text: `${model.canonical_name || model.model_name}${cfLabel}${titleSuffix}`,
      font: { color: theme.text, size: isMobile ? 11 : 13 },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    polar: {
      radialaxis: {
        visible: true,
        range: [0, 100],
        color: theme.muted,
        gridcolor: theme.grid,
        tickfont: { size: isMobile ? 8 : 12 },
      },
      bgcolor: "rgba(0,0,0,0)",
      angularaxis: {
        color: theme.text,
        gridcolor: theme.grid,
        tickfont: { size: isMobile ? 8 : 12 },
      },
    },
    showlegend: false,
    margin: isMobile ? { t: 40, b: 15, l: 30, r: 30 } : { t: 60, b: 30 },
  };

  Plotly.newPlot("radar-chart", [trace], layout, {
    responsive: true,
    displayModeBar: false,
  });
}

// ══════════════════════════════════════════════════════════════
// TABLE RENDERING — Multi-leaderboard (Parts 1, 2, 5)
// ══════════════════════════════════════════════════════════════

function formatContext(val) {
  if (val == null) return '<span class="na-badge">N/A</span>';
  const num = Number(val);
  if (isNaN(num)) return '<span class="na-badge">N/A</span>';
  if (num >= 1_000_000)
    return `${(num / 1_000_000).toFixed(num % 1_000_000 === 0 ? 0 : 1)}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(0)}K`;
  return num.toLocaleString();
}

function coverageBadge(count) {
  const n = Number(count) || 0;
  let cls = "coverage-low";
  if (n >= 3) cls = "coverage-high";
  else if (n >= 2) cls = "coverage-mid";
  return `<span class="coverage-badge ${cls}">${n || "?"}</span>`;
}

function confidenceBadge(cf) {
  if (cf == null) return '<span class="na-badge">N/A</span>';
  const pct = (cf * 100).toFixed(0);
  let cls = "coverage-low";
  if (cf >= 0.8) cls = "coverage-high";
  else if (cf >= 0.5) cls = "coverage-mid";
  return `<span class="coverage-badge ${cls}">${pct}%</span>`;
}

const TABLE_CONFIGS = {
  "performance-tab": {
    rankField: "performance_rank",
    sortDefault: "adjusted_performance",
    columns: [
      { key: "rank", label: "Rank", sortable: false },
      { key: "model_name", label: "Model", sortable: false },
      { key: "provider", label: "Provider", sortable: false },
      {
        key: "intelligence_score",
        label: "AA Intelligence",
        sortable: true,
        info: "performance",
        format: "raw_score",
      },
      {
        key: "llmdex_score",
        label: "LLMDEX Score",
        sortable: true,
        info: "llmdex_score",
        format: "consensus_score",
      },
      {
        key: "blended_cost_per_1m",
        label: "Price ($/1M)",
        sortable: true,
        info: "price",
        format: "cost",
      },
      {
        key: "tokens_per_second",
        label: "Speed (t/s)",
        sortable: true,
        info: "speed",
        format: "raw_score",
      },
      {
        key: "context_window",
        label: "Context",
        sortable: true,
        info: "context",
        format: "context",
      },
    ],
  },
  "value-tab": {
    rankField: "value_rank",
    sortDefault: "composite_index",
    columns: [
      { key: "rank", label: "Rank", sortable: false },
      { key: "model_name", label: "Model", sortable: false },
      { key: "provider", label: "Provider", sortable: false },
      {
        key: "composite_index",
        label: "Composite",
        sortable: true,
        info: "composite",
        format: "score",
      },
      {
        key: "adjusted_performance",
        label: "Adj. Perf",
        sortable: true,
        info: "performance",
        format: "score",
      },
      {
        key: "cost_index",
        label: "Cost Score",
        sortable: true,
        info: "cost_index",
        format: "score",
      },
      {
        key: "speed_index",
        label: "Speed Score",
        sortable: true,
        info: "speed_index",
        format: "score",
      },
      {
        key: "blended_cost_per_1m",
        label: "Cost ($/1M)",
        sortable: true,
        info: "price",
        format: "cost",
      },
      {
        key: "tokens_per_second",
        label: "Speed (t/s)",
        sortable: true,
        info: "speed",
        format: "raw_score",
      },
      {
        key: "latency_seconds",
        label: "Latency (s)",
        sortable: true,
        info: "latency",
        format: "latency",
      },
      {
        key: "context_window",
        label: "Context",
        sortable: true,
        info: "context",
        format: "context",
      },
    ],
  },
  "efficiency-tab": {
    rankField: "efficiency_rank",
    sortDefault: "efficiency_score",
    columns: [
      { key: "rank", label: "Rank", sortable: false },
      { key: "model_name", label: "Model", sortable: false },
      { key: "provider", label: "Provider", sortable: false },
      {
        key: "efficiency_score",
        label: "Efficiency (Pctl)",
        sortable: true,
        info: "efficiency",
        format: "score",
      },
      {
        key: "adjusted_performance",
        label: "Adj. Perf",
        sortable: true,
        info: "performance",
        format: "score",
      },
      {
        key: "blended_cost_per_1m",
        label: "Cost ($/1M)",
        sortable: true,
        info: "price",
        format: "cost",
      },
      {
        key: "tokens_per_second",
        label: "Speed (t/s)",
        sortable: true,
        info: "speed",
        format: "raw_score",
      },
      {
        key: "latency_seconds",
        label: "Latency (s)",
        sortable: true,
        info: "latency",
        format: "latency",
      },
      {
        key: "confidence_factor",
        label: "Confidence",
        sortable: true,
        info: "confidence",
        format: "confidence",
      },
      {
        key: "source_count",
        label: "Sources",
        sortable: true,
        info: "source_count",
        format: "count",
      },
    ],
  },
};

function renderScoreStatus(status, label) {
  const code = status || "unknown";
  const text =
    label ||
    {
      consensus: "Consensus",
      aa_only: "AA only",
      llmstats_only: "LLMStats only",
      identity_review: "Identity review",
    }[code] ||
    "Pending";
  return `<span class="score-status status-${escapeDisplay(code)}">${escapeDisplay(text)}</span>`;
}

function renderModelBadges(row) {
  const priority = ["SOTA", "OPEN SOURCE", "OPEN WEIGHTS", "PROPRIETARY"];
  const available = new Set(Array.isArray(row.badges) ? row.badges : []);
  if (row.is_sota || row.is_open_sota) available.add("SOTA");
  const availabilityBadge = {
    open_source: "OPEN SOURCE",
    open_weights: "OPEN WEIGHTS",
    proprietary: "PROPRIETARY",
  }[row.availability_class];
  if (availabilityBadge) available.add(availabilityBadge);
  const badges = priority.filter((badge) => available.has(badge)).slice(0, 3);
  return badges.length
    ? badges
        .map(
          (badge) =>
            `<span class="model-badge badge-${badge.toLowerCase().replace(/\s+/g, "-")}">${escapeDisplay(badge)}</span>`,
        )
        .join("")
    : "";
}

function populateTable(data, fullData, tabId) {
  const config = TABLE_CONFIGS[tabId || "performance-tab"];
  const headerRow = document.getElementById("table-header-row");
  const tbody = document.querySelector("#models-table tbody");

  // Build header
  headerRow.innerHTML = "";
  config.columns.forEach((col) => {
    const th = document.createElement("th");
    if (col.key === "checkbox") {
      th.innerHTML =
        '<input type="checkbox" id="select-all-models" title="Select all for comparison" />';
    } else if (col.sortable) {
      th.dataset.sort = col.key;
      th.classList.add("sortable");
      th.innerHTML = `${col.label} ${col.info ? `<button class="info-icon column-info-btn" type="button" data-col="${col.info}" aria-label="Explain ${escapeDisplay(col.label)}" aria-expanded="false"><i class="fas fa-info-circle" aria-hidden="true"></i></button>` : ""} <span class="sort-indicator"></span>`;
    } else {
      th.textContent = col.label;
    }
    headerRow.appendChild(th);
  });

  // Sort and filter data for this tab
  let tableData = [...data];
  const rankField = config.rankField;

  // For efficiency tab, only show eligible models
  if (tabId === "efficiency-tab") {
    tableData = tableData.filter((d) => d.efficiency_rank != null);
  }

  if (currentSort.field) {
    tableData.sort((a, b) => {
      const va = a[currentSort.field];
      const vb = b[currentSort.field];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string" || typeof vb === "string") {
        const result = String(va).localeCompare(String(vb));
        return currentSort.direction === "asc" ? result : -result;
      }
      return currentSort.direction === "asc" ? va - vb : vb - va;
    });
  } else {
    tableData.sort((a, b) => {
      const ra = a[rankField],
        rb = b[rankField];
      if (ra == null && rb == null) return 0;
      if (ra == null) return 1;
      if (rb == null) return -1;
      return ra - rb;
    });
  }

  tbody.innerHTML = "";
  if (tableData.length === 0) {
    tbody.innerHTML = `<tr><td colspan="${config.columns.length}" style="text-align:center; padding: 2rem;">No models found matching criteria.</td></tr>`;
    renderLeaderboardPagination(0, 0, 0, 0);
    return;
  }

  const totalRows = tableData.length;
  const totalPages = Math.max(1, Math.ceil(totalRows / leaderboardPagination.pageSize));
  if (leaderboardPagination.currentPage > totalPages) {
    leaderboardPagination.currentPage = totalPages;
  }
  if (leaderboardPagination.currentPage < 1) {
    leaderboardPagination.currentPage = 1;
  }
  const startIndex = (leaderboardPagination.currentPage - 1) * leaderboardPagination.pageSize;
  const endIndex = Math.min(startIndex + leaderboardPagination.pageSize, totalRows);
  const pagedData = tableData.slice(startIndex, endIndex);

  const bests = computeBests(fullData, config.columns);

  const tableFragment = document.createDocumentFragment();
  pagedData.forEach((row) => {
    const tr = document.createElement("tr");
    const modelId =
      row.model_slug || row.canonical_name || row.model_name || "";
    tr.dataset.modelSlug = modelId;
    tr.style.setProperty("--row-color", colorForModel(modelId));

    config.columns.forEach((col) => {
      const td = document.createElement("td");

      if (col.key === "rank") {
        const rank = row[rankField];
        td.textContent = rank != null ? `#${Math.round(rank)}` : "—";
      } else if (col.key === "model_name") {
        const name = row.canonical_name || row.model_name || "Unknown";
        const selected = selectedModelIds.has(modelId);
        const safeModelId = escapeDisplay(modelId);
        const compareControl = `
          <button class="model-compare-toggle" data-slug="${safeModelId}"
            aria-pressed="${selected}" title="${selected ? "Remove from" : "Add to"} comparison">
            <i class="fas fa-${selected ? "minus" : "plus"}"></i>
          </button>
          <input type="checkbox" class="model-checkbox" data-slug="${safeModelId}"
            ${selected ? "checked" : ""} hidden />`;
        td.style.fontWeight = "600";
        td.style.color = "var(--text-primary)";
        td.innerHTML = `<div class="model-cell-layout">
          ${compareControl}
          <div class="model-cell-copy">
            <div class="model-title-line">
              <span class="model-name-text">${escapeDisplay(name)}</span>
              <button class="model-details-btn model-info-btn" type="button"
                data-family-id="${escapeDisplay(row.family_id || "")}"
                data-model-slug="${escapeDisplay(modelId)}"
                aria-label="Open details and benchmarks for ${escapeDisplay(name)}">
                <i class="fas fa-info" aria-hidden="true"></i>
              </button>
            </div>
            <div class="model-badges">${renderModelBadges(row)}</div>
          </div>
        </div>`;
      } else if (col.format === "badges") {
        td.innerHTML = `<div class="model-badges">${renderModelBadges(row)}</div>`;
      } else if (col.format === "status") {
        td.innerHTML = renderScoreStatus(
          row.score_status,
          row.score_status_label,
        );
      } else if (col.format === "details") {
        td.innerHTML = `<button class="model-details-btn" type="button" data-family-id="${escapeDisplay(row.family_id || "")}" data-model-slug="${escapeDisplay(modelId)}" aria-label="More details for ${escapeDisplay(row.canonical_name || row.model_name || "model")}"><i class="fas fa-info-circle" aria-hidden="true"></i><span>More</span></button>`;
      } else if (col.format === "consensus_score") {
        const score = row[col.key];
        if (score != null) {
          const agreement =
            row.agreement == null
              ? "Unavailable"
              : `${Number(row.agreement).toFixed(0)}%`;
          const status =
            row.score_status_label ||
            {
              consensus: "Consensus",
              aa_only: "AA only",
              llmstats_only: "LLMStats only",
              identity_review: "Identity review",
            }[row.score_status] ||
            "Unavailable";
          td.innerHTML = `<span class="score-context">
            <strong class="consensus-value">${Number(score).toFixed(1)}</strong>
            <button class="score-info-btn" type="button" aria-label="Show score agreement and status">
              <i class="fas fa-info" aria-hidden="true"></i>
            </button>
            <span class="score-context-popover" role="tooltip">
              <span>Agreement <strong>${escapeDisplay(agreement)}</strong></span>
              <span>Status <strong>${escapeDisplay(status)}</strong></span>
            </span>
          </span>`;
        } else if (row.score_status === "identity_review") {
          td.innerHTML = '<span class="na-badge">—</span>';
        } else {
          td.innerHTML = '<span class="na-badge">—</span>';
        }
      } else if (col.format === "agreement") {
        const agreement = row[col.key];
        td.innerHTML =
          agreement == null
            ? '<span class="na-badge">—</span>'
            : `<span class="agreement-value ${Number(agreement) < 75 ? "low" : ""}">${Number(agreement).toFixed(0)}%</span>`;
      } else if (col.key === "provider") {
        td.innerHTML = row.provider || '<span class="na-badge">—</span>';
      } else {
        const val = row[col.key];
        if (val == null) {
          td.innerHTML = '<span class="na-badge">–</span>';
        } else if (col.format === "score") {
          td.textContent = Number(val).toFixed(1);
        } else if (col.format === "cost") {
          td.textContent = `$${Number(val).toFixed(2)}`;
        } else if (col.format === "context") {
          td.innerHTML = formatContext(val);
        } else if (col.format === "confidence") {
          td.innerHTML = confidenceBadge(val);
        } else if (col.format === "count") {
          td.innerHTML = coverageBadge(val);
        } else if (col.format === "raw_score") {
          td.textContent = typeof val === "number" ? val.toFixed(1) : val;
        } else if (col.format === "elo") {
          td.textContent =
            typeof val === "number" ? Math.round(val).toLocaleString() : val;
        } else if (col.format === "integer") {
          td.textContent =
            typeof val === "number" ? Math.round(val).toLocaleString() : val;
        } else if (col.format === "latency") {
          td.textContent = typeof val === "number" ? val.toFixed(2) + "s" : val;
        } else {
          td.textContent = val;
        }

        // Best-in-column highlight
        if (bests[col.key] !== undefined && val != null) {
          const isBest =
            col.format === "cost"
              ? val > 0 && val === bests[col.key]
              : val === bests[col.key];
          if (isBest) td.classList.add("best-in-col");
        }
      }
      tr.appendChild(td);
    });

    tableFragment.appendChild(tr);
  });
  tbody.appendChild(tableFragment);

  // Restore sort indicator if active sort matches a column in this tab
  if (currentSort.field) {
    const activeTh = headerRow.querySelector(
      `th[data-sort="${currentSort.field}"]`,
    );
    if (activeTh) {
      activeTh.classList.add(
        currentSort.direction === "asc" ? "sort-asc" : "sort-desc",
      );
    }
  }
  window.requestAnimationFrame(syncTableScrollWidth);
  renderLeaderboardPagination(totalRows, startIndex, endIndex, totalPages);
}

function syncTableScrollWidth() {
  const wrapper = document.getElementById("table-wrapper");
  const table = document.getElementById("models-table");
  const top = document.getElementById("table-scrollbar-top");
  const bottom = document.getElementById("table-scrollbar-bottom");
  const topSpacer = document.getElementById("table-scrollbar-spacer");
  const bottomSpacer = document.getElementById(
    "table-scrollbar-bottom-spacer",
  );
  if (
    !wrapper ||
    !table ||
    !top ||
    !bottom ||
    !topSpacer ||
    !bottomSpacer
  ) {
    return;
  }
  const maximum = Math.max(0, table.scrollWidth - wrapper.clientWidth);
  topSpacer.style.width = `${table.scrollWidth}px`;
  bottomSpacer.style.width = `${table.scrollWidth}px`;
  const hidden = maximum <= 2;
  top.hidden = hidden;
  bottom.hidden = hidden;
  if (!hidden) {
    const nextScroll = Math.min(maximum, wrapper.scrollLeft);
    top.scrollLeft = nextScroll;
    bottom.scrollLeft = nextScroll;
  }
}

function setupTableScrollMirror() {
  const top = document.getElementById("table-scrollbar-top");
  const bottom = document.getElementById("table-scrollbar-bottom");
  const wrapper = document.getElementById("table-wrapper");
  if (!top || !bottom || !wrapper) return;
  let syncing = false;
  const mirrorFrom = (source) => {
    if (syncing) return;
    syncing = true;
    const next = source.scrollLeft;
    if (source !== wrapper) wrapper.scrollLeft = next;
    if (source !== top) top.scrollLeft = next;
    if (source !== bottom) bottom.scrollLeft = next;
    window.requestAnimationFrame(() => {
      syncing = false;
    });
  };
  top.addEventListener("scroll", () => mirrorFrom(top));
  bottom.addEventListener("scroll", () => mirrorFrom(bottom));
  wrapper.addEventListener("scroll", () => mirrorFrom(wrapper));
  window.addEventListener("resize", syncTableScrollWidth);
  if ("ResizeObserver" in window) {
    new ResizeObserver(syncTableScrollWidth).observe(wrapper);
  }
  syncTableScrollWidth();
}

function computeBests(data, columns) {
  const bests = {};
  columns.forEach((col) => {
    if (!col.sortable || col.key === "confidence_factor") return;
    const isCost = col.format === "cost";
    let best = null;
    data.forEach((d) => {
      const v = d[col.key];
      if (v == null) return;
      if (isCost) {
        if (v > 0 && (best === null || v < best)) best = v;
      } else {
        if (best === null || v > best) best = v;
      }
    });
    bests[col.key] = best;
  });
  return bests;
}

// ══════════════════════════════════════════════════════════════
// BENCHMARK BREAKDOWN MODAL (Part 5)
// ══════════════════════════════════════════════════════════════

function setupBenchmarkModal(data) {
  const modal = document.getElementById("benchmark-modal");
  const closeBtn = document.getElementById("modal-close");
  if (!modal || !closeBtn) return;

  closeBtn.addEventListener("click", () => {
    modal.style.display = "none";
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.style.display = "none";
  });

  // Delegate clicks on perf-detail-btn
  document.addEventListener("click", (e) => {
    const btn = closestElement(e.target, ".perf-detail-btn");
    if (!btn) return;

    const slug = btn.dataset.slug;
    const model = data.find((d) => (d.model_slug || d.model_name) === slug);
    if (!model) return;

    showBenchmarkModal(model);
  });
}

function showBenchmarkModal(model) {
  const modal = document.getElementById("benchmark-modal");
  const modalName = document.getElementById("modal-model-name");
  const modalBody = document.getElementById("modal-body");

  const name = model.canonical_name || model.model_name || "Unknown";
  modalName.textContent = `${name} — Benchmark Breakdown`;

  let html = "";

  // Overall scores
  html += `<div class="modal-scores-grid">`;
  const scoreFields = [
    {
      key: "intelligence_score",
      label: "Intelligence Index (AA)",
      icon: "fa-brain",
    },
    {
      key: "coding_score",
      label: "Coding Average (AA benchmarks)",
      icon: "fa-code",
    },
    { key: "omniscience_index", label: "Omniscience Index", icon: "fa-eye" },
    { key: "gpqa", label: "GPQA Diamond", icon: "fa-flask" },
    { key: "hle", label: "Humanity's Last Exam", icon: "fa-graduation-cap" },
    { key: "gdpval", label: "GDPval-AA (Agentic)", icon: "fa-robot" },
    {
      key: "terminalbench_hard",
      label: "Terminal-Bench Hard",
      icon: "fa-terminal",
    },
    {
      key: "terminalbench_v21",
      label: "Terminal-Bench v2.1",
      icon: "fa-terminal",
    },
    {
      key: "blended_cost_per_1m",
      label: "Blended Cost ($/1M)",
      icon: "fa-dollar-sign",
    },
    {
      key: "tokens_per_second",
      label: "Speed (t/s)",
      icon: "fa-tachometer-alt",
    },
    { key: "latency_seconds", label: "Latency (s)", icon: "fa-clock" },
  ];

  scoreFields.forEach((sf) => {
    const val = model[sf.key];
    const display =
      val != null ? (typeof val === "number" ? val.toFixed(1) : val) : "N/A";
    const cls = val != null ? "has-data" : "no-data";
    html += `<div class="modal-score-card ${cls}">
      <i class="fas ${sf.icon}"></i>
      <div class="score-label">${sf.label}</div>
      <div class="score-value">${display}</div>
    </div>`;
  });
  html += `</div>`;

  // Confidence factor
  const cf = model.confidence_factor;
  if (cf != null) {
    const pct = (cf * 100).toFixed(0);
    html += `<div class="modal-confidence">
      <div class="confidence-bar-container">
        <div class="confidence-bar" style="width:${pct}%"></div>
      </div>
      <span>Expanded field completeness: ${pct}% (${model.perf_source_count || 0}/4 groups)</span>
    </div>`;
  }

  // Authoritative performance source
  if (model.adjusted_performance != null && model.performance_index != null) {
    html += `<div class="modal-adjustment">
      Artificial Analysis Intelligence Index:
      <strong>${model.performance_index.toFixed(1)}</strong>
      <span class="adj-diff">(used unchanged for Performance rank)</span>
    </div>`;
  }

  // Per-source breakdown
  const breakdown =
    typeof model.benchmark_breakdown === "string"
      ? JSON.parse(model.benchmark_breakdown)
      : model.benchmark_breakdown;

  if (breakdown && Object.keys(breakdown).length > 0) {
    html += `<h4 class="modal-sub-header">Normalized Artificial Analysis Metrics</h4>`;
    html += '<div class="breakdown-grid">';
    const labelMap = {
      intelligence_score: "Intelligence",
      coding_score: "Coding",
      reasoning_score: "Reasoning",
      multimodal_score: "Multimodal",
      arena_elo: "Arena Elo",
    };
    for (const [source, metrics] of Object.entries(breakdown)) {
      html += `<div class="breakdown-source">
        <h4>${source}</h4>`;
      for (const [key, val] of Object.entries(metrics)) {
        const label = labelMap[key] || key.replace(/_/g, " ");
        html += `<div class="breakdown-metric">
          <span>${label}</span>
          <span class="bm-val">${typeof val === "number" ? val.toFixed(2) : val}</span>
        </div>`;
      }
      html += "</div>";
    }
    html += "</div>";
  }

  const sourceDetails =
    typeof model.source_details === "string"
      ? (() => {
          try {
            return JSON.parse(model.source_details);
          } catch {
            return {};
          }
        })()
      : model.source_details || {};

  if (Object.keys(sourceDetails).length > 0) {
    html += `<h4 class="modal-sub-header">All Expanded Artificial Analysis Fields</h4>`;
    html += '<div class="breakdown-grid"><div class="breakdown-source">';
    for (const [label, value] of Object.entries(sourceDetails)) {
      if (label === "Further Analysis") continue;
      html += `<div class="breakdown-metric">
        <span>${escapeDisplay(label)}</span>
        <span class="bm-val">${escapeDisplay(value || "N/A")}</span>
      </div>`;
    }
    html += "</div></div>";
  }

  if (model.model_url) {
    html += `<div class="modal-source-link">
      <a href="${escapeDisplay(model.model_url)}" target="_blank" rel="noopener">
        View this model on Artificial Analysis
        <i class="fas fa-arrow-up-right-from-square"></i>
      </a>
    </div>`;
  }

  // Rankings summary
  html += `<div class="modal-ranks">
    <div class="rank-chip perf">Performance: ${model.performance_rank != null ? `#${model.performance_rank}` : "N/A"}</div>
    <div class="rank-chip value">Value: ${model.value_rank != null ? `#${model.value_rank}` : "N/A"}</div>
    <div class="rank-chip eff">Efficiency: ${model.efficiency_rank != null ? `#${model.efficiency_rank}` : "N/A"}</div>
  </div>`;

  modalBody.innerHTML = html;
  modal.style.display = "flex";
}

// ══════════════════════════════════════════════════════════════
// COMMUNITY SENTIMENT PANEL (Part 6) — Redesigned
// ══════════════════════════════════════════════════════════════

/**
 * Map numeric sentiment to human-readable label + CSS class.
 */
function displayMetric(value, digits = 1, suffix = "") {
  return value == null || value === ""
    ? '<span class="na-badge">—</span>'
    : `${Number(value).toFixed(digits)}${suffix}`;
}

function detailMetric(label, value, options = {}) {
  const rendered =
    options.html === true
      ? value
      : displayMetric(value, options.digits ?? 1, options.suffix || "");
  return `<div class="detail-metric"><span>${escapeDisplay(label)}</span><strong>${rendered}</strong></div>`;
}

function setupModelDetailsDrawer() {
  const drawer = document.getElementById("model-drawer");
  if (!drawer) return;
  let lastFocus = null;
  const close = () => {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
    document.body.classList.remove("drawer-open");
    lastFocus?.focus();
  };
  document.querySelectorAll("[data-close-drawer]").forEach((element) => {
    element.addEventListener("click", close);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && drawer.classList.contains("open")) close();
  });
  document.addEventListener("click", (event) => {
    const button = closestElement(event.target, ".model-details-btn");
    if (!button) return;
    lastFocus = button;
    showModelDetailsDrawer(
      button.dataset.familyId || "",
      button.dataset.sourceModelId || "",
      button.dataset.modelSlug || "",
    );
  });
}

function findFamilyRecord(familyId) {
  return (familiesContractRef?.rows || []).find(
    (row) => row.family_id === familyId,
  );
}

function showModelDetailsDrawer(familyId, sourceModelId, modelSlug) {
  const drawer = document.getElementById("model-drawer");
  const body = document.getElementById("model-drawer-body");
  const title = document.getElementById("model-drawer-title");
  const family = findFamilyRecord(familyId);
  const llmstats = llmstatsRowsRef.find(
    (row) =>
      (sourceModelId && row.source_model_id === sourceModelId) ||
      row.family_id === familyId ||
      row.matched_aa_family_id === familyId,
  );
  const aaVariants = (allDataRef || []).filter(
    (row) =>
      row.family_id === familyId ||
      (modelSlug && (row.model_slug || "") === modelSlug),
  );
  const representative =
    aaVariants.find((row) => row.is_family_representative) || aaVariants[0];
  const displayName =
    llmstats?.source_name ||
    family?.canonical_family_name ||
    representative?.canonical_name ||
    "Model details";
  title.textContent = displayName;

  const llmstatsCategories = llmstats?.category_scores || {};
  const llmstatsRanks = llmstats?.category_ranks || {};
  const categoryLabels = {
    general: "General",
    coding: "Coding",
    math: "Math",
    reasoning: "Reasoning",
    writing: "Writing",
    research: "Research",
    long_context: "Long Context",
    tool_calling: "Tool Calling",
  };
  const categoryCards = Object.entries(categoryLabels)
    .map(([key, label]) => {
      const score =
        key === "general" ? llmstats?.general_score : llmstatsCategories[key];
      const rank =
        key === "general" ? llmstats?.general_rank : llmstatsRanks[key];
      return `<div class="source-score-card"><span>${label}</span><strong>${score == null ? "—" : Number(score).toFixed(1)}</strong><small>${rank == null ? "Rank unavailable" : `Rank #${Number(rank).toFixed(Number(rank) % 1 ? 1 : 0)}`}</small></div>`;
    })
    .join("");
  const benchmarkRows = Object.values(
    llmstats?.benchmark_observations || {},
  )
    .map(
      (observation) => `<tr>
        <td>${escapeDisplay(observation.canonical_name || observation.source_name)}</td>
        <td>${displayMetric(observation.value)}</td>
      </tr>`,
    )
    .join("");
  const sourceDetails =
    typeof representative?.source_details === "string"
      ? (() => {
          try {
            return JSON.parse(representative.source_details);
          } catch {
            return {};
          }
        })()
      : representative?.source_details || {};
  const aaBenchmarkRows = Object.entries(sourceDetails)
    .filter(
      ([label, value]) =>
        label !== "Further Analysis" && value != null && String(value).trim(),
    )
    .map(
      ([label, value]) => `<tr>
        <td>${escapeDisplay(label)}</td>
        <td>${escapeDisplay(value)}</td>
      </tr>`,
    )
    .join("");
  const variantRows = aaVariants
    .sort(
      (a, b) =>
        (a.performance_rank || Number.MAX_SAFE_INTEGER) -
        (b.performance_rank || Number.MAX_SAFE_INTEGER),
    )
    .map(
      (row) => `<li class="${row.is_family_representative ? "representative" : ""}">
        <div><strong>${escapeDisplay(row.canonical_name || row.model_name)}</strong>
        <span>${escapeDisplay((row.deployment_profile || []).join(" · ") || "Standard deployment")}</span></div>
        <span>${row.intelligence_score == null ? "AA —" : `AA ${Number(row.intelligence_score).toFixed(1)}`}</span>
      </li>`,
    )
    .join("");
  const scoreStatus = family?.score_status || representative?.score_status;
  const llmdexSection = `<section class="drawer-source-section llmdex-source-card">
    <div class="drawer-section-heading"><div><span>LLMDEX</span><h3>Family consensus</h3></div>${renderScoreStatus(scoreStatus, family?.score_status_label)}</div>
    <div class="detail-metric-grid">
      ${detailMetric("LLMDEX Score", family?.llmdex_score ?? representative?.llmdex_score)}
      ${detailMetric("Consensus Rank", family?.llmdex_rank ?? representative?.llmdex_rank, { digits: 0 })}
      ${detailMetric("AA Percentile", family?.aa_percentile ?? representative?.aa_percentile, { suffix: "%" })}
      ${detailMetric("LLMStats Percentile", family?.llmstats_percentile ?? representative?.llmstats_percentile, { suffix: "%" })}
      ${detailMetric("Agreement", family?.agreement ?? representative?.agreement, { suffix: "%" })}
      ${detailMetric("Matched Population", family?.matched_population_size ?? representative?.matched_population_size, { digits: 0 })}
    </div>
    <p class="drawer-method-note">${escapeDisplay(family?.score_version || "LLMDEX General Consensus v1")} · agreement is informational and never changes the score or rank.</p>
  </section>`;
  const llmstatsLink = llmstats?.source_model_url;
  const llmstatsSection = `<section class="drawer-source-section">
    <div class="drawer-section-heading"><div><span>LLMSTATS</span><h3>Source-native capability benchmarks</h3></div>${llmstatsLink ? `<a href="${escapeDisplay(llmstatsLink)}" target="_blank" rel="noopener">View on LLMStats <i class="fas fa-external-link-alt"></i></a>` : ""}</div>
    ${
      llmstats
        ? `<dl class="source-identity"><div><dt>Published name</dt><dd>${escapeDisplay(llmstats.source_name)}</dd></div><div><dt>Source model ID</dt><dd>${escapeDisplay(llmstats.source_model_id || "Not published")}</dd></div><div><dt>Updated</dt><dd>${escapeDisplay(llmstats.source_updated_at || "Source date unavailable")}</dd></div></dl>
           <div class="source-score-grid">${categoryCards}</div>
           ${benchmarkRows ? `<div class="drawer-table-wrap"><table class="drawer-benchmark-table"><thead><tr><th>Benchmark</th><th>Value</th></tr></thead><tbody>${benchmarkRows}</tbody></table></div>` : '<p class="drawer-empty-note">No additional benchmark observations are published for this visible source row.</p>'}`
        : '<p class="drawer-empty-note">This AA family does not have an approved LLMStats observation in the current snapshot.</p>'
    }
  </section>`;
  const aaLink = representative?.model_url;
  const aaSection = `<section class="drawer-source-section">
    <div class="drawer-section-heading"><div><span>ARTIFICIAL ANALYSIS</span><h3>Model details &amp; benchmark breakdown</h3></div>${aaLink ? `<a href="${escapeDisplay(aaLink)}" target="_blank" rel="noopener">View on Artificial Analysis <i class="fas fa-external-link-alt"></i></a>` : ""}</div>
    ${
      representative
        ? `<div class="detail-metric-grid">
          ${detailMetric("AA Intelligence", representative.intelligence_score)}
          ${detailMetric("Official Coding Index", representative.aa_official_coding_index)}
          ${detailMetric("Input $/1M", representative.input_cost_per_1m, { digits: 2 })}
          ${detailMetric("Output $/1M", representative.output_cost_per_1m, { digits: 2 })}
          ${detailMetric("Speed", representative.tokens_per_second, { suffix: " t/s" })}
          ${detailMetric("First answer", representative.latency_first_token, { suffix: "s" })}
          ${detailMetric("First token / chunk", representative.latency_seconds, { suffix: "s" })}
          ${detailMetric("Total response", representative.total_response_time, { suffix: "s" })}
          ${detailMetric("Context", representative.context_window, { digits: 0 })}
          ${detailMetric("Availability", escapeDisplay(representative.availability_class || "unknown"), { html: true })}
        </div>
        ${aaBenchmarkRows ? `<h4 class="drawer-list-heading">Expanded benchmark breakdown</h4><div class="drawer-table-wrap"><table class="drawer-benchmark-table"><thead><tr><th>Metric</th><th>Published value</th></tr></thead><tbody>${aaBenchmarkRows}</tbody></table></div>` : ""}
        <h4 class="drawer-list-heading">AA configurations in this family</h4><ul class="variant-list">${variantRows}</ul>`
        : '<p class="drawer-empty-note">No Artificial Analysis family match is approved for this LLMStats model.</p>'
    }
  </section>`;
  const explanation = `<section class="drawer-match-explanation"><h3>What this match means</h3><p>LLMStats publishes this result for the model family using its own naming scheme. LLMDEX matched it to the corresponding Artificial Analysis family. The highlighted AA configuration is the family’s current highest-performing AA configuration and may be similar to the configuration evaluated by LLMStats, but this does not prove that LLMStats tested that exact reasoning or deployment profile.</p></section>`;
  body.innerHTML = `${llmdexSection}${llmstatsSection}${aaSection}${explanation}`;
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  document.body.classList.add("drawer-open");
  drawer.querySelector(".drawer-close")?.focus();
}

function getSentimentLabel(score) {
  if (score == null) return { label: "N/A", cls: "neutral", color: "#94a3b8" };
  if (score >= 0.25)
    return {
      label: "Strongly Positive",
      cls: "strongly-positive",
      color: "#10b981",
    };
  if (score >= 0.1)
    return { label: "Positive", cls: "positive", color: "#6ee7a0" };
  if (score > -0.1)
    return { label: "Mixed / Neutral", cls: "neutral", color: "#94a3b8" };
  if (score > -0.25)
    return {
      label: "Mostly Negative",
      cls: "mostly-negative",
      color: "#f59e0b",
    };
  return {
    label: "Strongly Negative",
    cls: "strongly-negative",
    color: "#ef4444",
  };
}

/**
 * Render 3 sentiment charts using Plotly.
 */
function renderSentimentCharts(sentimentData) {
  if (!sentimentData || sentimentData.length === 0) return;
  const theme = chartTheme();

  const isMobile = window.innerWidth <= 768;
  const CHART_HEIGHT = isMobile ? 300 : 450;
  const LEFT_MARGIN = isMobile ? 92 : 180;
  const RIGHT_MARGIN = isMobile ? 24 : 48;
  const MAX_MODELS = 10;
  const MAX_LABEL = isMobile ? 12 : 26;

  const clipName = (name) =>
    name.length > MAX_LABEL ? name.slice(0, MAX_LABEL - 3) + "..." : name;

  const baseLayout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { t: 8, b: isMobile ? 40 : 50, l: LEFT_MARGIN, r: RIGHT_MARGIN },
    font: {
      color: theme.text,
      size: isMobile ? 11 : 13,
      family: "Inter, system-ui, sans-serif",
    },
    hoverlabel: {
      bgcolor: theme.panel,
      bordercolor: theme.strong,
      font: { color: theme.text },
      align: "left",
    },
    xaxis: {
      color: theme.muted,
      gridcolor: theme.grid,
      zeroline: false,
      tickfont: { size: isMobile ? 9 : 12 },
    },
    yaxis: {
      color: theme.text,
      gridcolor: theme.grid,
      autorange: "reversed",
      type: "category",
      tickfont: { size: isMobile ? 9 : 13, color: theme.text },
    },
    height: CHART_HEIGHT,
    bargap: 0.1,
    };
    const plotlyConfig = { responsive: true, displayModeBar: false };
  const modelColors = categoricalColorMap(
    sentimentData.map((item) => item.model_name),
    theme.categorical,
  );

  // Rich tooltip builder
  const buildHoverText = (s) => {
    const sent =
      s.community_sentiment != null ? s.community_sentiment.toFixed(3) : "N/A";
    const mentions = s.mention_count || 0;
    const controversy =
      s.controversy_index != null
        ? (s.controversy_index * 100).toFixed(0) + "%"
        : "N/A";
    return `<b>${s.model_name}</b><br>Sentiment: ${sent}<br>Mentions: ${mentions}<br>Controversy: ${controversy}`;
  };

  // ──── 1) Most Positively Received ────
  const liked = [...sentimentData]
    .filter((s) => s.community_sentiment != null)
    .sort((a, b) => b.community_sentiment - a.community_sentiment)
    .slice(0, MAX_MODELS);

  const likedColors = liked.map(
    (item) => modelColors.get(item.model_name) || theme.soft,
  );

  if (liked.length > 0) {
    Plotly.newPlot(
      "sentiment-liked-chart",
      [
        {
          type: "bar",
          orientation: "h",
          y: liked.map((s) => clipName(s.model_name)),
          x: liked.map((s) => s.community_sentiment),
          marker: {
            color: likedColors,
            line: {
              color: liked.map((item) =>
                item.community_sentiment <= -0.1
                  ? theme.negative
                  : item.community_sentiment >= 0.1
                    ? theme.positive
                    : theme.soft,
              ),
              width: 1.2,
            },
            cornerradius: 4,
          },
          width: 0.75, // Force bar thickness
          text: liked.map((s) => " " + s.community_sentiment.toFixed(3)),
          textposition: liked.map((item) =>
            item.community_sentiment < -0.15 ? "inside" : "outside",
          ),
          textfont: {
            color: liked.map((item) =>
              item.community_sentiment < -0.15
                ? document.documentElement.dataset.theme === "light"
                  ? "#ffffff"
                  : "#000000"
                : theme.text,
            ),
            size: isMobile ? 9 : 12,
          },
          hovertext: liked.map(buildHoverText),
          hoverinfo: "text",
          cliponaxis: false,
        },
      ],
      {
        ...baseLayout,
        xaxis: {
          ...baseLayout.xaxis,
          title: {
            text: "Sentiment Score",
            font: { color: theme.muted, size: 11 },
          },
          range: [
            Math.min(0, ...liked.map((s) => s.community_sentiment)) - 0.05,
            (liked.length
              ? Math.max(...liked.map((s) => s.community_sentiment))
              : 0.5) * 1.45,
          ],
        },
      },
      plotlyConfig,
    );
  } else {
    document.getElementById("sentiment-liked-chart").innerHTML =
      `<p style="text-align:center;color:var(--text-secondary);padding:2rem">No scored community reactions available yet.</p>`;
  }

  // ──── 2) Most Controversial ────
  const controversial = [...sentimentData]
    .filter((s) => s.controversy_index != null && s.controversy_index > 0)
    .sort((a, b) => b.controversy_index - a.controversy_index)
    .slice(0, MAX_MODELS);

  if (controversial.length > 0) {
    Plotly.newPlot(
      "sentiment-controversy-chart",
      [
        {
          type: "bar",
          orientation: "h",
          y: controversial.map((s) => clipName(s.model_name)),
          x: controversial.map((s) => s.controversy_index * 100),
          marker: {
            color: controversial.map(
              (item) => modelColors.get(item.model_name) || theme.warning,
            ),
            line: {
              color: controversial.map((_, index) =>
                index < 3 ? theme.negative : theme.warning,
              ),
              width: 1.2,
            },
            cornerradius: 4,
          },
          width: 0.75,
          text: controversial.map(
            (s) => " " + (s.controversy_index * 100).toFixed(1) + "%",
          ),
          textposition: "outside",
          textfont: { color: theme.text, size: isMobile ? 9 : 12 },
          hovertext: controversial.map(buildHoverText),
          hoverinfo: "text",
          cliponaxis: false,
        },
      ],
      {
        ...baseLayout,
        xaxis: {
          ...baseLayout.xaxis,
          title: {
            text: "Controversy Index %",
            font: { color: theme.muted, size: 11 },
          },
          range: [
            0,
            Math.max(...controversial.map((s) => s.controversy_index * 100)) *
              1.6,
          ],
        },
      },
      plotlyConfig,
    );
  } else {
    document.getElementById("sentiment-controversy-chart").innerHTML =
      `<p style="text-align:center;color:var(--text-secondary);padding:2rem">No controversial models detected.</p>`;
  }

  // ──── 3) Most Discussed ────
  const trending = [...sentimentData]
    .filter((s) => s.mention_count > 0)
    .sort((a, b) => b.mention_count - a.mention_count)
    .slice(0, MAX_MODELS);

  if (trending.length > 0) {
    Plotly.newPlot(
      "sentiment-trending-chart",
      [
        {
          type: "bar",
          orientation: "h",
          y: trending.map((s) => clipName(s.model_name)),
          x: trending.map((s) => s.mention_count),
          marker: {
            color: trending.map(
              (item) => modelColors.get(item.model_name) || theme.strong,
            ),
            line: { color: theme.text, width: 0.7 },
            cornerradius: 4,
          },
          width: 0.75,
          text: trending.map((s) => " " + String(s.mention_count) + (s.mention_count === 1 ? " mention" : " mentions")),
          textposition: "outside",
          textfont: { color: theme.text, size: isMobile ? 9 : 12 },
          hovertext: trending.map(buildHoverText),
          hoverinfo: "text",
          cliponaxis: false,
        },
      ],
      {
        ...baseLayout,
        xaxis: {
          ...baseLayout.xaxis,
          title: { text: "Total Mentions", font: { color: theme.muted, size: 11 } },
          range: [
            0,
            Math.max(...trending.map((s) => s.mention_count)) * 1.5,
          ],
        },
      },
      plotlyConfig,
    );
  } else {
    document.getElementById("sentiment-trending-chart").innerHTML =
      `<p style="text-align:center;color:var(--text-secondary);padding:2rem">No recent community discussions found yet.</p>`;
  }
}

/**
 * Render the sentiment cards grid with human labels & quotes.
 *
 * Cards are DYNAMICALLY selected as the union of:
 *   - Top 8 most positively received  (by community_sentiment)
 *   - Top 8 most controversial        (by controversy_index)
 *   - Top 8 most discussed            (by mention_count)
 * …deduplicated by model_name, then sorted by mention_count desc.
 * This means cards always mirror exactly what the charts show — no hardcoding.
 */
function renderSentimentPanel(sentimentData) {
  const grid = document.getElementById("sentiment-grid");
  if (!grid) return;

  if (!sentimentData || sentimentData.length === 0) {
    grid.innerHTML = `<div class="sentiment-empty glass">
      <i class="fas fa-satellite-dish"></i>
      <p>No sentiment data available yet. Run the sentiment pipeline to collect community data.</p>
      <code>python pipeline/sentiment_pipeline.py</code>
    </div>`;
    return;
  }

  // Render 3 charts above the cards
  renderSentimentCharts(sentimentData);

  // ── Dynamically build the card set from chart data ──
  const MAX_CHART = 10;

  const liked = [...sentimentData]
    .filter((s) => s.community_sentiment != null)
    .sort((a, b) => b.community_sentiment - a.community_sentiment)
    .slice(0, MAX_CHART);

  const controversial = [...sentimentData]
    .filter((s) => s.controversy_index != null && s.controversy_index > 0)
    .sort((a, b) => b.controversy_index - a.controversy_index)
    .slice(0, MAX_CHART);

  const trending = [...sentimentData]
    .filter((s) => s.mention_count > 0)
    .sort((a, b) => b.mention_count - a.mention_count)
    .slice(0, MAX_CHART);

  // Union — deduplicate by model_name, preserve full object
  const seen = new Set();
  const cardModels = [];
  for (const s of [...liked, ...controversial, ...trending]) {
    const key = s.model_name;
    if (!seen.has(key)) {
      seen.add(key);
      cardModels.push(s);
    }
  }

  // Sort cards by mention_count descending (most discussed first)
  cardModels.sort((a, b) => (b.mention_count || 0) - (a.mention_count || 0));

  // ── Render cards ──
  let html = "";
  cardModels.forEach((s) => {
    const score = s.community_sentiment;
    const { label, cls } = getSentimentLabel(score);
    const scoreDisplay = score != null ? score.toFixed(3) : "N/A";
    const trend = s.sentiment_trend || "N/A";
    const mentions = s.mention_count || 0;
    const controversy =
      s.controversy_index != null
        ? (s.controversy_index * 100).toFixed(1) + "%"
        : "N/A";

    let trendIcon = "fa-minus";
    if (trend === "positive") trendIcon = "fa-arrow-up";
    else if (trend === "negative") trendIcon = "fa-arrow-down";

    // Show only readable first-person community reactions. Repository issue
    // templates and news summaries can inform collection diagnostics, but they
    // are not presented as user reviews.
    const communitySources = new Set([
      "Reddit",
      "X",
      "Hacker News",
      "HackerNews",
    ]);
    const lowSignalExcerpt =
      /(?:files changed|src\/|pull request|issue template|implemented and verified|provenance|tracking:|pre-submission backlog|##\s|```)/i;
    const normalizeQuoteText = (value) =>
      String(value || "")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
    const normalizedModel = normalizeQuoteText(s.model_name);
    const modelParts = normalizedModel.split(" ");
    const modelAliases = new Set([normalizedModel]);
    if (
      ["claude", "gpt", "gemini"].includes(modelParts[0]) &&
      modelParts.length > 2 &&
      !(modelParts[0] === "gemini" && /^\d+$/.test(modelParts[1]))
    ) {
      modelAliases.add(modelParts.slice(1).join(" "));
    }
    const quoteNamesModel = (quote) => {
      const normalizedQuote = normalizeQuoteText(quote.text);
      return Array.from(modelAliases).some(
        (alias) => alias && normalizedQuote.includes(alias),
      );
    };
    const quotes = (s.community_examples || s.top_quotes || [])
      .filter(
        (quote) =>
          communitySources.has(quote.source) &&
          !lowSignalExcerpt.test(quote.text || "") &&
          quoteNamesModel(quote),
      )
      .slice(0, 3);
    let quotesHtml = "";
    if (quotes.length > 0) {
      quotesHtml = `<div class="sentiment-quotes">
        <span class="quotes-label"><i class="fas fa-comments" style="margin-right:0.4rem;font-size:0.7rem;"></i>Recent community commentary</span>`;
      quotes.forEach((q) => {
        // Only render link if URL exists AND is a real link (not a placeholder/example)
        const isRealUrl =
          q.url && q.url.startsWith("http") && !/example/i.test(q.url);
        const safeUrl = isRealUrl ? escapeDisplay(q.url) : "";
        const readableText = String(q.text || "")
          .replace(/<[^>]+>/g, "")
          .replace(/<(?:a|img)\b.*$/i, "")
          .replace(/\s+/g, " ")
          .trim();
        const safeText = escapeDisplay(readableText);
        const safeSource = escapeDisplay(
          q.source === "HackerNews" ? "Hacker News" : q.source,
        );
        const linkIcon = isRealUrl
          ? `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer" class="quote-link" title="View source"><i class="fas fa-external-link-alt"></i></a>`
          : "";
        quotesHtml += `<blockquote class="sentiment-quote">
          <span class="quote-text">“${safeText}”</span>
          <div class="quote-attribution">
            <cite>— ${safeSource}</cite>
            ${linkIcon}
          </div>
        </blockquote>`;
      });
      quotesHtml += `</div>`;
    } else {
      quotesHtml = `<div class="sentiment-quotes">
        <p class="no-quotes">No high-signal community commentary found yet</p>
      </div>`;
    }

    // Confidence badge
    const confidence = s.confidence_score != null ? s.confidence_score : 0;
    let confLabel, confClass;
    if (confidence >= 0.7) {
      confLabel = "High";
      confClass = "confidence-high";
    } else if (confidence >= 0.35) {
      confLabel = "Medium";
      confClass = "confidence-medium";
    } else {
      confLabel = "Low";
      confClass = "confidence-low";
    }

    // Method badge
    const method = s.sentiment_method || "unknown";
    const methodLabel =
      method === "gemini"
        ? "Gemini"
        : method === "vader_fallback"
          ? "VADER"
          : method;
    const methodClass = method === "gemini" ? "method-gemini" : "method-vader";

    // Hover tooltip info
    const sources =
      Object.keys(s.source_counts || {})
        .filter((source) =>
          ["Reddit", "X", "HackerNews", "Hacker News"].includes(source),
        )
        .map((source) => (source === "HackerNews" ? "Hacker News" : source))
        .join(", ") || "No community source matches";
    const timeWindow = "30 days";
    const sampleSize = mentions;

    html += `<div class="sentiment-card glass" style="position:relative;">
      <div class="sentiment-header">
        <h4>${escapeDisplay(s.model_name || "Unknown")}</h4>
        <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">
          <span class="confidence-badge ${confClass}" title="Confidence: ${confLabel}">
            <i class="fas fa-shield-alt" style="font-size:0.6rem;"></i> ${confLabel}
          </span>
          <span class="sentiment-method-badge ${methodClass}" title="Classified by ${methodLabel}">
            ${methodLabel}
          </span>
          <span class="sentiment-badge ${cls}" title="Raw score: ${scoreDisplay}">
            ${label}
          </span>
        </div>
      </div>
      <div class="sentiment-info-tooltip">
        <strong>Data Sources:</strong> ${sources}<br>
        <strong>Time Window:</strong> Last ${timeWindow}<br>
        <strong>Sample Size:</strong> ${sampleSize} posts<br>
        <strong>Confidence:</strong> ${confLabel} (${(confidence * 100).toFixed(0)}%)<br>
        <strong>Method:</strong> ${methodLabel}
      </div>
      <div class="sentiment-metrics">
        <div class="sent-metric">
          <i class="fas fa-comment"></i>
          <span>${mentions.toLocaleString()} ${mentions === 1 ? "mention" : "mentions"}</span>
        </div>
        <div class="sent-metric">
          <i class="fas ${trendIcon}"></i>
          <span>Trend: ${trend}</span>
        </div>
        <div class="sent-metric">
          <i class="fas fa-exclamation-circle"></i>
          <span>Controversy: ${controversy}</span>
        </div>
      </div>
      ${quotesHtml}
    </div>`;
  });

  grid.innerHTML = html;

  // Add disclaimer below grid (avoid duplicates on re-render)
  if (!grid.parentNode.querySelector(".sentiment-disclaimer")) {
    const disclaimerEl = document.createElement("div");
    disclaimerEl.className = "sentiment-disclaimer";
    disclaimerEl.innerHTML =
      '<i class="fas fa-flask"></i> Sentiment is AI-classified and experimental. It does not influence model rankings or scores.';
    grid.parentNode.appendChild(disclaimerEl);
  }
}

// ══════════════════════════════════════════════════════════════
// AI ADVISOR (Part 7)
// ══════════════════════════════════════════════════════════════

function setupAdvisor(data) {
  allDataRef = data;
  const chips = document.querySelectorAll(".priority-chip");
  const selectedDiv = document.getElementById("selected-priorities");
  const goBtn = document.getElementById("advisor-go-btn");
  const resultsDiv = document.getElementById("advisor-results");
  let selectedPriorities = [];

  const updateUI = () => {
    // Update selected display
    selectedDiv.innerHTML =
      selectedPriorities.length === 0
        ? '<span class="no-selection">Click priorities above to add them</span>'
        : selectedPriorities
            .map(
              (p, i) =>
                `<span class="selected-chip">${i + 1}. ${p} <button class="remove-priority" data-idx="${i}">×</button></span>`,
            )
            .join("");

    goBtn.disabled = selectedPriorities.length === 0;

    // Update chip states
    chips.forEach((chip) => {
      const p = chip.dataset.priority;
      chip.classList.toggle("active", selectedPriorities.includes(p));
    });

    // Bind remove buttons
    selectedDiv.querySelectorAll(".remove-priority").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const idx = parseInt(btn.dataset.idx);
        selectedPriorities.splice(idx, 1);
        updateUI();
      });
    });
  };

  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = chip.dataset.priority;
      if (selectedPriorities.includes(p)) {
        selectedPriorities = selectedPriorities.filter((x) => x !== p);
      } else {
        selectedPriorities.push(p);
      }
      updateUI();
    });
  });

  goBtn.addEventListener("click", () => {
    const recommendations = getRecommendations(data, selectedPriorities);
    renderAdvisorResults(recommendations);
    resultsDiv.style.display = "block";
  });

  updateUI();
}

function getRecommendations(data, priorities, maxResults = 5) {
  const PRIORITY_CONFIG = {
    performance: {
      field: "adjusted_performance",
      label: "Performance",
      higherBetter: true,
    },
    cost: { field: "blended_cost_per_1m", label: "Cost", higherBetter: false },
    coding: { field: "coding_score", label: "Coding", higherBetter: true },
    reasoning: {
      field: "reasoning_score",
      label: "Reasoning",
      higherBetter: true,
    },
    efficiency: {
      field: "efficiency_score",
      label: "Efficiency",
      higherBetter: true,
    },
    context: {
      field: "context_window",
      label: "Context Window",
      higherBetter: true,
    },
  };

  const ranges = {
    adjusted_performance: [0, 100],
    performance_index: [0, 100],
    blended_cost_per_1m: [0, 100],
    coding_score: [0, 100],
    reasoning_score: [0, 100],
    efficiency_score: [0, 100],
    context_window: [0, 2000000],
  };

  // Compute weights
  const n = priorities.length;
  const weights = {};
  priorities.forEach((p, i) => {
    weights[p] = (n - i) / ((n * (n + 1)) / 2);
  });

  // Score candidates
  const scored = data
    .filter((d) => {
      const primaryField = PRIORITY_CONFIG[priorities[0]]?.field;
      return primaryField && d[primaryField] != null;
    })
    .map((d) => {
      let totalScore = 0;
      const details = {};

      for (const [priority, weight] of Object.entries(weights)) {
        const config = PRIORITY_CONFIG[priority];
        const val = d[config.field];
        if (val == null) continue;

        const [lo, hi] = ranges[config.field] || [0, 100];
        let norm = (val - lo) / (hi - lo);
        norm = Math.max(0, Math.min(1, norm));
        if (!config.higherBetter) norm = 1 - norm;

        totalScore += norm * weight;
        details[priority] = {
          raw: val,
          norm: norm.toFixed(2),
          weight: weight.toFixed(2),
        };
      }

      return { model: d, totalScore, details };
    })
    .sort((a, b) => b.totalScore - a.totalScore)
    .slice(0, maxResults);

  return scored.map((s, i) => {
    const m = s.model;
    const name = m.canonical_name || m.model_name || "Unknown";
    const provider = m.provider || "Unknown";

    // Build explanation
    const rankParts = [];
    if (m.performance_rank)
      rankParts.push(`#${m.performance_rank} in Performance`);
    if (m.efficiency_rank)
      rankParts.push(`#${m.efficiency_rank} in Efficiency`);
    if (m.value_rank) rankParts.push(`#${m.value_rank} in Value`);

    const useCases = {
      "coding,performance": "software engineering workflows",
      coding: "code generation and debugging",
      "reasoning,performance": "analytical and research workloads",
      reasoning: "mathematical problem solving",
      "efficiency,cost": "cost-sensitive production",
      efficiency: "balanced performance-to-cost",
      cost: "budget-conscious implementations",
      context: "long-document processing",
      performance: "high-capability general-purpose tasks",
    };

    const topTwo = priorities.slice(0, 2).join(",");
    const useCase =
      useCases[topTwo] || useCases[priorities[0]] || "general use";

    let explanation = `${name} by ${provider}. `;
    if (rankParts.length) explanation += rankParts.join(" and ") + ". ";
    explanation += `Recommended for ${useCase}.`;

    return {
      rank: i + 1,
      model_name: name,
      provider,
      totalScore: s.totalScore.toFixed(3),
      explanation,
      details: s.details,
      model_data: m,
    };
  });
}

function renderAdvisorResults(recommendations) {
  const div = document.getElementById("advisor-results");
  if (!recommendations || recommendations.length === 0) {
    div.innerHTML = '<p class="no-results">No models match your criteria.</p>';
    return;
  }

  let html =
    '<h4 class="results-header"><i class="fas fa-trophy"></i> Recommended Models</h4>';

  recommendations.forEach((rec) => {
    const m = rec.model_data;
    html += `<div class="advisor-result-card glass">
      <div class="result-rank">#${rec.rank}</div>
      <div class="result-info">
        <h4>${rec.model_name} <span class="result-provider">${rec.provider}</span></h4>
        <p class="result-explanation">${rec.explanation}</p>
        <div class="result-metrics">
          ${m.adjusted_performance != null ? `<span class="result-metric">Perf: ${m.adjusted_performance.toFixed(1)}</span>` : ""}
          ${m.blended_cost_per_1m != null ? `<span class="result-metric">Cost: $${m.blended_cost_per_1m.toFixed(2)}/1M</span>` : ""}
          ${m.efficiency_score != null ? `<span class="result-metric">Eff: ${m.efficiency_score.toFixed(1)} pctl</span>` : ""}
          ${m.coding_score != null ? `<span class="result-metric">Code: ${m.coding_score.toFixed(1)}</span>` : ""}
          ${m.reasoning_score != null ? `<span class="result-metric">Reason: ${m.reasoning_score.toFixed(1)}</span>` : ""}
        </div>
      </div>
      <div class="result-score">${rec.totalScore}</div>
    </div>`;
  });

  div.innerHTML = html;
}

// ══════════════════════════════════════════════════════════════
// GEMINI-POWERED CHATBOT (Data-Grounded AI Advisor)
// ══════════════════════════════════════════════════════════════

function setupChatbot(data) {
  const messagesDiv = document.getElementById("chatbot-messages");
  const input = document.getElementById("chatbot-input");
  const sendBtn = document.getElementById("chatbot-send-btn");
  const form = document.getElementById("chatbot-form");
  const clearBtn = document.getElementById("chatbot-clear-btn");
  const healthPill = document.getElementById("advisor-health-pill");
  const healthText = document.getElementById("advisor-health-text");
  const connectionLabel = document.getElementById(
    "advisor-connection-label",
  );

  if (!messagesDiv || !input || !sendBtn) return;
  let isSending = false;

  // Rate limiting: max 5 per minute
  const requestTimestamps = [];
  const RATE_LIMIT = 5;
  const RATE_WINDOW = 60000; // 1 minute in ms

  // Response cache (10 min)
  const responseCache = new Map();
  const CACHE_TTL = 600000; // 10 minutes

  // Build the full ranked snapshot for deterministic local analysis.
  const snapshot = buildDataSnapshot(data);

    function numberOrNull(...values) {
    for (const value of values) {
      if (value == null || value === "") continue;

      const numeric = Number(value);

      if (Number.isFinite(numeric)) {
        return numeric;
      }
    }

    return null;
  }

  function buildDataSnapshot(dataset) {
    const ranked = [...dataset]
      .filter((d) => d.performance_rank != null)
      .sort((a, b) => a.performance_rank - b.performance_rank);

    return ranked.map((m) => {
      const inputCost = numberOrNull(
        m.input_cost_per_1m,
        m.input_cost,
      );

      const outputCost = numberOrNull(
        m.output_cost_per_1m,
        m.output_cost,
      );

      let blendedCost = numberOrNull(
        m.blended_cost_per_1m,
      );

      if (blendedCost == null) {
        const weightedCosts = [];

        if (inputCost != null) {
          weightedCosts.push([inputCost, 0.6]);
        }

        if (outputCost != null) {
          weightedCosts.push([outputCost, 0.4]);
        }

        if (weightedCosts.length > 0) {
          const totalWeight = weightedCosts.reduce(
            (sum, [, weight]) => sum + weight,
            0,
          );

          blendedCost =
            weightedCosts.reduce(
              (sum, [value, weight]) => sum + value * weight,
              0,
            ) / totalWeight;
        }
      }

      const adjustedPerformance = numberOrNull(
        m.adjusted_performance,
        m.performance_index,
        m.intelligence_score,
      );

      const tokensPerSecond = numberOrNull(
        m.tokens_per_second,
      );

      const latencySeconds = numberOrNull(
        m.latency_seconds,
        m.latency,
      );

      const speedIndex = numberOrNull(
        m.speed_index,
      );

      return {
        model_name:
          m.canonical_name ||
          m.model_name ||
          "Unknown",

        provider: m.provider || "Unknown",

        performance_rank: m.performance_rank,
        value_rank: m.value_rank,
        efficiency_rank: m.efficiency_rank,

        adjusted_performance:
          adjustedPerformance != null
            ? +adjustedPerformance.toFixed(2)
            : null,

        input_cost_per_1m:
          inputCost != null
            ? +inputCost.toFixed(2)
            : null,

        output_cost_per_1m:
          outputCost != null
            ? +outputCost.toFixed(2)
            : null,

        blended_cost_per_1m:
          blendedCost != null
            ? +blendedCost.toFixed(2)
            : null,

        tokens_per_second:
          tokensPerSecond != null
            ? +tokensPerSecond.toFixed(2)
            : null,

        latency_seconds:
          latencySeconds != null
            ? +latencySeconds.toFixed(2)
            : null,

        speed_index:
          speedIndex != null
            ? +speedIndex.toFixed(2)
            : null,

        context_window:
          numberOrNull(m.context_window),

        coding_score:
          m.coding_score != null
            ? +Number(m.coding_score).toFixed(2)
            : null,

        reasoning_score:
          m.reasoning_score != null
            ? +Number(m.reasoning_score).toFixed(2)
            : null,

        confidence_factor:
          m.confidence_factor != null
            ? +Number(m.confidence_factor).toFixed(2)
            : null,
      };
    });
  }

  const advisorSources = new Set();
  data.forEach((row) => {
    const sources = row.sources || [];
    (typeof sources === "string" ? JSON.parse(sources) : sources).forEach(
      (source) => advisorSources.add(source),
    );
  });
  const advisorDate =
    data.find((row) => row.snapshot_date || row.last_updated)?.snapshot_date ||
    data.find((row) => row.last_updated)?.last_updated ||
    "N/A";
  const advisorModelCount = document.getElementById("advisor-model-count");
  const advisorSourceCount = document.getElementById("advisor-source-count");
  const advisorDataDate = document.getElementById("advisor-data-date");
  const advisorHealthUrl = advisorApiUrl("/api/health");
  const advisorResponseUrl = advisorApiUrl("/api/advisor");
  let remoteAdvisorReady = false;
  let advisorHealthPromise = null;
  if (advisorModelCount)
    advisorModelCount.textContent = data.length.toLocaleString();
  if (advisorSourceCount)
    advisorSourceCount.textContent = advisorSources.size.toString();
  if (advisorDataDate) advisorDataDate.textContent = advisorDate;

  function updateAdvisorHealth(mode, label) {
    if (healthPill) {
      healthPill.classList.remove("is-online", "is-local");
      healthPill.classList.add(mode === "online" ? "is-online" : "is-local");
    }
    if (healthText) healthText.textContent = label;
    if (connectionLabel) {
      connectionLabel.textContent = mode === "online"
        ? "Gemini online"
        : /checking|waking|connecting/i.test(label)
          ? "Connecting to Gemini"
          : "Gemini not connected";
    }
  }

  async function checkAdvisorHealth() {
    if (!advisorHealthUrl || !advisorResponseUrl) {
      remoteAdvisorReady = false;
      updateAdvisorHealth("local", "Dataset analysis · Gemini not connected");
      return false;
    }
    const controller = new AbortController();
    // Render free services may need tens of seconds to wake after inactivity.
    // Keep the health request alive long enough to avoid a false offline state.
    const timeout = window.setTimeout(() => controller.abort(), 60000);
    try {
      const response = await fetch(advisorHealthUrl, {
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok) throw new Error(`Health check failed: ${response.status}`);
      const health = await response.json();
      if (health?.advisor?.ready) {
        remoteAdvisorReady = true;
        updateAdvisorHealth("online", "Gemini Advisor online");
        return true;
      } else {
        remoteAdvisorReady = false;
        updateAdvisorHealth("local", "Dataset analysis · Gemini unavailable");
        return false;
      }
    } catch {
      remoteAdvisorReady = false;
      updateAdvisorHealth("local", "Dataset analysis · Gemini unavailable");
      return false;
    } finally {
      window.clearTimeout(timeout);
    }
  }
  function ensureAdvisorHealth() {
    if (!advisorHealthPromise) {
      advisorHealthPromise = checkAdvisorHealth().finally(() => {
        advisorHealthPromise = null;
      });
    }
    return advisorHealthPromise;
  }

  updateAdvisorHealth("local", "Checking Gemini connection");
  ensureAdvisorHealth();

  // Enable/disable send button based on input
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
    sendBtn.disabled = isSending || input.value.trim().length === 0;
  });

  // Enter key to send
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (input.value.trim()) handleSend();
    }
  });

  if (form) {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      handleSend();
    });
  } else {
    sendBtn.addEventListener("click", handleSend);
  }

  // Clear conversation
  clearBtn.addEventListener("click", () => {
    messagesDiv.innerHTML = `<div class="chat-message bot-message">
      <div class="chat-avatar"><i class="fas fa-robot"></i></div>
      <div class="chat-bubble">
        <p>Conversation cleared. How can I help you with model analysis?</p>
        <div class="chat-suggestions">
          <button class="suggestion-chip" data-query="Which model has the best performance-to-cost ratio?">Best value?</button>
          <button class="suggestion-chip" data-query="Compare the top 3 models for coding tasks">Top coding models?</button>
          <button class="suggestion-chip" data-query="What is the cheapest high-performance model?">Cheapest good model?</button>
        </div>
      </div>
    </div>`;
    bindSuggestionChips();
  });

  // Bind suggestion chip clicks
  function bindSuggestionChips() {
    messagesDiv.querySelectorAll(".suggestion-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const query = chip.dataset.query;
        if (query) {
          input.value = query;
          sendBtn.disabled = false;
          handleSend();
        }
      });
    });
  }
  bindSuggestionChips();

  function checkRateLimit() {
    const now = Date.now();
    // Remove old timestamps
    while (
      requestTimestamps.length &&
      now - requestTimestamps[0] > RATE_WINDOW
    ) {
      requestTimestamps.shift();
    }
    if (requestTimestamps.length >= RATE_LIMIT) {
      return false;
    }
    requestTimestamps.push(now);
    return true;
  }

  function checkCache(query) {
    const key = query.trim().toLowerCase();
    if (responseCache.has(key)) {
      const entry = responseCache.get(key);
      if (Date.now() - entry.timestamp < CACHE_TTL) {
        return entry.response;
      }
      responseCache.delete(key);
    }
    return null;
  }

  function storeCache(query, response) {
    const key = query.trim().toLowerCase();
    responseCache.set(key, { timestamp: Date.now(), response });
    // Limit cache size
    if (responseCache.size > 50) {
      const oldest = responseCache.keys().next().value;
      responseCache.delete(oldest);
    }
  }

  function addUserMessage(text) {
    const msgEl = document.createElement("div");
    msgEl.className = "chat-message user-message";
    msgEl.innerHTML = `
      <div class="chat-avatar"><i class="fas fa-user"></i></div>
      <div class="chat-bubble"><p>${escapeHtml(text)}</p></div>
    `;
    messagesDiv.appendChild(msgEl);
    scrollToBottom();
  }

  function updateBotMessage(
    msgEl,
    answer,
    referencedModels,
    dataPointsUsed,
    source,
  ) {
    let refsHtml = "";
    if (referencedModels && referencedModels.length > 0) {
      refsHtml = `<div class="chat-refs">${referencedModels.map((m) => `<span class="chat-ref-tag">${escapeHtml(m)}</span>`).join("")}</div>`;
    }

    let sourceHtml = "";
    if (source === "cache")
      sourceHtml =
        '<div class="chat-source"><i class="fas fa-bolt"></i> Cached response</div>';
    else if (source === "client")
      sourceHtml =
        '<div class="chat-source"><i class="fas fa-database"></i> Deterministic dataset analysis &middot; Gemini not connected</div>';
    else if (source === "client_pending")
      sourceHtml =
        '<div class="chat-source"><i class="fas fa-bolt"></i> Instant data analysis &middot; Gemini is refining</div>';
    else if (source === "gemini")
      sourceHtml =
        '<div class="chat-source"><i class="fas fa-sparkles"></i> Powered by Gemini</div>';
    else if (source === "fallback")
      sourceHtml =
        '<div class="chat-source"><i class="fas fa-exclamation-triangle"></i> Fallback mode</div>';

    const dataPointsHtml =
      dataPointsUsed && dataPointsUsed.length > 0
        ? `<div class="chat-data-points">Evidence: ${dataPointsUsed
            .slice(0, 6)
            .map((point) => escapeHtml(String(point).replaceAll("_", " ")))
            .join(" · ")}</div>`
        : "";

    msgEl.innerHTML = `
      <div class="chat-avatar"><i class="fas fa-robot"></i></div>
      <div class="chat-bubble">
        <p>${formatAnswer(answer)}</p>
        ${refsHtml}
        ${dataPointsHtml}
        ${sourceHtml}
      </div>
    `;
    scrollToBottom();
  }

  function addBotMessage(answer, referencedModels, dataPointsUsed, source) {
    const msgEl = document.createElement("div");
    msgEl.className = "chat-message bot-message";
    messagesDiv.appendChild(msgEl);
    updateBotMessage(
      msgEl,
      answer,
      referencedModels,
      dataPointsUsed,
      source,
    );
    return msgEl;
  }

  function addTypingIndicator() {
    const typingEl = document.createElement("div");
    typingEl.className = "chat-message bot-message";
    typingEl.id = "chatbot-typing";
    typingEl.innerHTML = `
      <div class="chat-avatar"><i class="fas fa-robot"></i></div>
      <div class="chat-bubble">
        <div class="typing-indicator"><span></span><span></span><span></span></div>
      </div>
    `;
    messagesDiv.appendChild(typingEl);
    scrollToBottom();
  }

  function removeTypingIndicator() {
    const el = document.getElementById("chatbot-typing");
    if (el) el.remove();
  }

  function scrollToBottom() {
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function formatAnswer(text) {
    if (typeof text !== "string") return "Unable to format this response.";
    // Convert **bold** to <strong>
    let formatted = escapeHtml(text).replace(
      /\*\*([^*]+)\*\*/g,
      "<strong>$1</strong>",
    );
    // Convert line breaks
    formatted = formatted.replace(/\n/g, "<br>");
    return formatted;
  }

  async function handleSend() {
    const query = input.value.trim();
    if (!query || isSending) return;

    isSending = true;
    input.value = "";
    input.style.height = "auto";
    sendBtn.disabled = true;

    // Add user message
    addUserMessage(query);

    // Rate limit check
    if (!checkRateLimit()) {
      addBotMessage(
        "You've reached the rate limit (5 queries per minute). Please wait a moment before asking again.",
        [],
        [],
        "rate_limit",
      );
      isSending = false;
      return;
    }

    // Check cache
    const cached = checkCache(query);
    if (cached) {
      addBotMessage(
        cached.answer,
        cached.referenced_models,
        cached.data_points_used,
        "cache",
      );
      isSending = false;
      return;
    }

    // Give the user a useful answer immediately, then replace it with the
    // Gemini refinement when the server responds.
    const instant = generateClientSideResponse(query, snapshot);
    const responseMessage = addBotMessage(
      instant.answer,
      instant.referenced_models,
      instant.data_points_used,
      remoteAdvisorReady ? "client_pending" : "client",
    );
    if (!remoteAdvisorReady && advisorResponseUrl) {
      updateAdvisorHealth("local", "Waking Gemini Advisor");
      await ensureAdvisorHealth();
    }
    if (!remoteAdvisorReady || !advisorResponseUrl) {
      storeCache(query, instant);
      updateAdvisorHealth("local", "Dataset analysis · Gemini not connected");
      isSending = false;
      sendBtn.disabled = input.value.trim().length === 0;
      return;
    }
    addTypingIndicator();

    try {
      const response = await getAdvisorResponse(query);
      removeTypingIndicator();

      if (
        response &&
        ["gemini", "cache"].includes(response.source) &&
        response.answer
      ) {
        updateBotMessage(
          responseMessage,
          response.answer,
          response.referenced_models || [],
          response.data_points_used || [],
          response.source || "gemini",
        );
        storeCache(query, response);
        updateAdvisorHealth("online", "Gemini Advisor online");
      } else {
        updateBotMessage(
          responseMessage,
          instant.answer,
          instant.referenced_models,
          instant.data_points_used,
          "client",
        );
        storeCache(query, instant);
        updateAdvisorHealth("local", "Dataset analysis · Gemini unavailable");
      }
    } catch (error) {
      removeTypingIndicator();
      updateBotMessage(
        responseMessage,
        instant.answer,
        instant.referenced_models,
        instant.data_points_used,
        "client",
      );
      storeCache(query, instant);
      updateAdvisorHealth("local", "Dataset analysis · Gemini unavailable");
    } finally {
      isSending = false;
      sendBtn.disabled = input.value.trim().length === 0;
    }
  }

  async function getAdvisorResponse(query) {
    if (!remoteAdvisorReady || !advisorResponseUrl) return null;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 45000);
    try {
      const resp = await fetch(advisorResponseUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query }),
        signal: controller.signal,
      });
      if (resp.ok) {
        return await resp.json();
      }
    } catch {
      // Server not available; the caller uses deterministic local analysis.
    } finally {
      window.clearTimeout(timeout);
    }
    return null;
  }

  /**
   * Client-side intelligent response when Gemini API is unavailable.
   * Uses the local dataset snapshot to answer common queries analytically.
   */
  function generateClientSideResponse(query, snap) {
    const q = query.toLowerCase();
    const models = snap.filter((m) => m.adjusted_performance != null);

    // Compare explicitly named model variants before applying broad intent
    // rules such as "cost" or "coding".
    if (
      q.includes("compare") ||
      q.includes("vs") ||
      q.includes("versus") ||
      q.includes("difference")
    ) {
      const queryTokens = new Set(
        q
          .replace(/[^a-z0-9]+/g, " ")
          .trim()
          .split(/\s+/)
          .filter(Boolean),
      );
      const mentionedModels = models.filter((m) => {
        const normalizedName = m.model_name.toLowerCase();
        const version = normalizedName.match(/\d+(?:\.\d+)+/)?.[0];
        if (version && !q.includes(version)) return false;
        const nameTokens = normalizedName
          .replace(/[^a-z0-9]+/g, " ")
          .trim()
          .split(/\s+/)
          .filter((token) => token.length >= 3 || /^\d+$/.test(token));
        return (
          nameTokens.length > 0 &&
          nameTokens.every((token) => queryTokens.has(token))
        );
      });

      if (mentionedModels.length >= 2 && mentionedModels.length <= 8) {
        const answer =
          `Comparison of the named models:\n\n` +
          mentionedModels
            .map(
              (m) =>
                `**${m.model_name}** (${m.provider}):\n` +
                `  â€¢ AA Intelligence: ${m.adjusted_performance} (Rank #${m.performance_rank})\n` +
                `  â€¢ Blended cost: $${m.blended_cost_per_1m || "N/A"}/1M tokens\n` +
                `  â€¢ Coding: ${m.coding_score || "N/A"} | Reasoning: ${m.reasoning_score || "N/A"}\n` +
                `  â€¢ Context: ${m.context_window ? (m.context_window / 1000).toFixed(0) + "K" : "N/A"}`,
            )
            .join("\n\n");
        return {
          answer,
          referenced_models: mentionedModels.map((m) => m.model_name),
          data_points_used: [
            "adjusted_performance",
            "performance_rank",
            "blended_cost_per_1m",
            "coding_score",
            "reasoning_score",
            "context_window",
          ],
        };
      }
    }

    // Best performance
    if (
      q.includes("best") &&
      (q.includes("perform") || q.includes("top")) &&
      !q.includes("ratio") &&
      !q.includes("value") &&
      !q.includes("cost")
    ) {
      const sorted = [...models]
        .sort((a, b) => a.performance_rank - b.performance_rank)
        .slice(0, 5);
      const answer =
        `Based on LLMDEX data, the top performing models are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — Performance: ${m.adjusted_performance}, Rank #${m.performance_rank}`,
          )
          .join("\n") +
        `\n\nThese rankings are based on adjusted performance scores from multiple benchmark sources.`;
      return {
        answer,
        referenced_models: sorted.map((m) => m.model_name),
        data_points_used: ["adjusted_performance", "performance_rank"],
      };
    }

    // Cheapest / cost
    if (
      q.includes("cheap") ||
      (q.includes("cost") &&
        !q.includes("ratio") &&
        !q.includes("value")) ||
      q.includes("budget") ||
      q.includes("price")
    ) {
      const withCost = models.filter(
        (m) => m.blended_cost_per_1m != null && m.blended_cost_per_1m > 0,
      );
      const sorted = [...withCost]
        .sort((a, b) => a.blended_cost_per_1m - b.blended_cost_per_1m)
        .slice(0, 5);
      const answer =
        `The most affordable models in the LLMDEX index are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — $${m.blended_cost_per_1m}/1M blended tokens, Performance: ${m.adjusted_performance}`,
          )
          .join("\n") +
        `\n\nNote: Lower cost doesn't always mean lower quality. Check the value leaderboard for the best cost-to-performance ratio.`;
      return {
        answer,
        referenced_models: sorted.map((m) => m.model_name),
        data_points_used: ["blended_cost_per_1m", "adjusted_performance"],
      };
    }

    // Value / ratio
    if (q.includes("value") || q.includes("ratio") || q.includes("bang for")) {
      const withValue = models.filter((m) => m.value_rank != null);
      const sorted = [...withValue]
        .sort((a, b) => a.value_rank - b.value_rank)
        .slice(0, 5);
      const answer =
        `The best value models (performance per dollar) are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — Value Rank #${m.value_rank}, Performance: ${m.adjusted_performance}, Cost: $${m.blended_cost_per_1m || "N/A"}/1M`,
          )
          .join("\n");
      return {
        answer,
        referenced_models: sorted.map((m) => m.model_name),
        data_points_used: [
          "value_rank",
          "adjusted_performance",
          "blended_cost_per_1m",
        ],
      };
    }

    // Coding
    if (
      q.includes("coding") ||
      q.includes("code") ||
      q.includes("programming") ||
      q.includes("developer")
    ) {
      const withCoding = models.filter((m) => m.coding_score != null);
      const sorted = [...withCoding]
        .sort((a, b) => b.coding_score - a.coding_score)
        .slice(0, 5);
      const answer =
        `The top models for coding tasks are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — Coding Score: ${m.coding_score}, Performance: ${m.adjusted_performance}`,
          )
          .join("\n") +
        `\n\nCoding scores come from the Artificial Analysis coding index and its underlying programming assessments.`;
      return {
        answer,
        referenced_models: sorted.map((m) => m.model_name),
        data_points_used: ["coding_score", "adjusted_performance"],
      };
    }

    // Reasoning
    if (
      q.includes("reason") ||
      q.includes("math") ||
      q.includes("logic") ||
      q.includes("analytical")
    ) {
      const withReason = models.filter((m) => m.reasoning_score != null);
      const sorted = [...withReason]
        .sort((a, b) => b.reasoning_score - a.reasoning_score)
        .slice(0, 5);
      const answer =
        `The top models for reasoning tasks are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — Reasoning Score: ${m.reasoning_score}, Performance: ${m.adjusted_performance}`,
          )
          .join("\n");
      return {
        answer,
        referenced_models: sorted.map((m) => m.model_name),
        data_points_used: ["reasoning_score", "adjusted_performance"],
      };
    }

    // Context window
        // Speed, throughput, and latency are separate from cost efficiency.
    const asksThroughput =
      q.includes("fast") ||
      q.includes("speed") ||
      q.includes("throughput") ||
      q.includes("tokens per second") ||
      q.includes("token per second") ||
      q.includes("tps");

    const asksLatency =
      q.includes("latency") ||
      q.includes("responsive") ||
      q.includes("responsiveness") ||
      q.includes("quickest response") ||
      q.includes("lowest delay");

    if (asksThroughput || asksLatency) {
      const throughputLeaders = [...models]
        .filter(
          (m) =>
            m.tokens_per_second != null &&
            Number(m.tokens_per_second) > 0,
        )
        .sort(
          (a, b) =>
            Number(b.tokens_per_second) -
            Number(a.tokens_per_second),
        )
        .slice(0, 5);

      const latencyLeaders = [...models]
        .filter(
          (m) =>
            m.latency_seconds != null &&
            Number(m.latency_seconds) >= 0,
        )
        .sort(
          (a, b) =>
            Number(a.latency_seconds) -
            Number(b.latency_seconds),
        )
        .slice(0, 5);

      if (
        throughputLeaders.length === 0 &&
        latencyLeaders.length === 0
      ) {
        return {
          answer:
            "This data is not available in the current dataset.",
          referenced_models: [],
          data_points_used: [],
        };
      }

      const sections = [];
      const referencedModels = [];
      const dataPointsUsed = [];

      if (
        asksThroughput &&
        throughputLeaders.length > 0
      ) {
        sections.push(
          `Highest output throughput:\n` +
            throughputLeaders
              .map(
                (m, i) =>
                  `**${i + 1}. ${m.model_name}** (${m.provider}) — ${Number(
                    m.tokens_per_second,
                  ).toFixed(2)} tokens/second`,
              )
              .join("\n"),
        );

        referencedModels.push(
          ...throughputLeaders.map(
            (m) => m.model_name,
          ),
        );

        dataPointsUsed.push(
          "tokens_per_second",
        );
      }

      /*
       * A generic "fastest" or "speed" question is ambiguous,
       * so show latency too. Explicit TPS questions only need
       * the throughput ranking.
       */
      const genericSpeedQuestion =
        q.includes("fast") ||
        q.includes("speed");

      if (
        (asksLatency || genericSpeedQuestion) &&
        latencyLeaders.length > 0
      ) {
        sections.push(
          `Lowest measured latency:\n` +
            latencyLeaders
              .map(
                (m, i) =>
                  `**${i + 1}. ${m.model_name}** (${m.provider}) — ${Number(
                    m.latency_seconds,
                  ).toFixed(2)} seconds`,
              )
              .join("\n"),
        );

        referencedModels.push(
          ...latencyLeaders.map(
            (m) => m.model_name,
          ),
        );

        dataPointsUsed.push(
          "latency_seconds",
        );
      }

      return {
        answer:
          `“Fastest” depends on the metric. Higher tokens/second means faster generation, while lower latency means a faster response.\n\n` +
          sections.join("\n\n"),

        referenced_models: [
          ...new Set(referencedModels),
        ],

        data_points_used: dataPointsUsed,
      };
    }

    // Context window
    if (
      q.includes("context") ||
      q.includes("context window") ||
      q.includes("long document") ||
      q.includes("long context") ||
      q.includes("maximum input") ||
      q.includes("max input") ||
      q.includes("input tokens")
    ) {
      const withCtx = models.filter(
        (m) =>
          m.context_window != null &&
          m.context_window > 0,
      );

      const sorted = [...withCtx]
        .sort(
          (a, b) =>
            b.context_window -
            a.context_window,
        )
        .slice(0, 5);

      const answer =
        `Models with the largest context windows:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — ${(
                m.context_window / 1000
              ).toFixed(0)}K tokens, Performance: ${
                m.adjusted_performance
              }`,
          )
          .join("\n");

      return {
        answer,
        referenced_models:
          sorted.map((m) => m.model_name),
        data_points_used: [
          "context_window",
          "adjusted_performance",
        ],
      };
    }

    // Compare specific models
    if (
      q.includes("compare") ||
      q.includes("vs") ||
      q.includes("versus") ||
      q.includes("difference")
    ) {
      const mentionedModels = models.filter((m) => {
        const name = m.model_name.toLowerCase();
        return (
          q.includes(name) ||
          q.split(" ").some((w) => w.length > 3 && name.includes(w))
        );
      });

      if (mentionedModels.length >= 2) {
        const answer =
          `Comparison of mentioned models:\n\n` +
          mentionedModels
            .map(
              (m) =>
                `**${m.model_name}** (${m.provider}):\n` +
                `  • Performance: ${m.adjusted_performance} (Rank #${m.performance_rank})\n` +
                `  • Cost: $${m.blended_cost_per_1m || "N/A"}/1M input\n` +
                `  • Coding: ${m.coding_score || "N/A"} | Reasoning: ${m.reasoning_score || "N/A"}\n` +
                `  • Context: ${m.context_window ? (m.context_window / 1000).toFixed(0) + "K" : "N/A"}`,
            )
            .join("\n\n");
        return {
          answer,
          referenced_models: mentionedModels.map((m) => m.model_name),
          data_points_used: [
            "adjusted_performance",
            "blended_cost_per_1m",
            "coding_score",
            "reasoning_score",
          ],
        };
      }
    }

    // Efficiency
        // Cost efficiency — deliberately separate from speed and latency.
    if (
      q.includes("efficien") ||
      q.includes("performance per dollar")
    ) {
      const withEff = models.filter(
        (m) => m.efficiency_rank != null,
      );

      const sorted = [...withEff]
        .sort(
          (a, b) =>
            a.efficiency_rank -
            b.efficiency_rank,
        )
        .slice(0, 5);

      if (sorted.length === 0) {
        return {
          answer:
            "This data is not available in the current dataset.",
          referenced_models: [],
          data_points_used: [],
        };
      }

      const answer =
        `The most cost-efficient models are:\n\n` +
        sorted
          .map(
            (m, i) =>
              `**${i + 1}. ${m.model_name}** (${m.provider}) — Efficiency Rank #${m.efficiency_rank}, Performance: ${m.adjusted_performance}`,
          )
          .join("\n");

      return {
        answer,
        referenced_models:
          sorted.map((m) => m.model_name),
        data_points_used: [
          "efficiency_rank",
          "adjusted_performance",
        ],
      };
    }    

    // Default: overview
    const top5 = [...models]
      .sort((a, b) => a.performance_rank - b.performance_rank)
      .slice(0, 5);
    const answer =
      `I can help you analyze model data from the LLMDEX index. Here's a quick overview of the top 5 models:\n\n` +
      top5
        .map(
          (m, i) =>
            `**${i + 1}. ${m.model_name}** (${m.provider}) — Performance: ${m.adjusted_performance}, Cost: $${m.blended_cost_per_1m || "N/A"}/1M`,
        )
        .join("\n") +
      `\n\nTry asking about:\n• Best models for coding or reasoning\n• Cheapest high-performance models\n• Context window comparisons\n• Model value rankings`;
    return {
      answer,
      referenced_models: top5.map((m) => m.model_name),
      data_points_used: ["adjusted_performance", "blended_cost_per_1m"],
    };
  }
}

//
// SORTABLE COLUMNS — Event Delegation (persistent sort state)
// ══════════════════════════════════════════════════════════════

function setupSorting(allData) {
  allDataRef = allData;

  // Use event delegation on the thead — works even after header rebuild
  const thead = document.querySelector("#models-table thead");
  if (!thead || thead.dataset.sortBound) return; // bind only once
  thead.dataset.sortBound = "true";

  thead.addEventListener("click", (e) => {
    // Ignore clicks on info icons
    if (closestElement(e.target, ".info-icon")) return;

    const th = closestElement(e.target, "th.sortable");
    if (!th) return;

    const field = th.dataset.sort;
    if (!field) return;

    // Toggle direction
    if (currentSort.field === field) {
      currentSort.direction = currentSort.direction === "asc" ? "desc" : "asc";
    } else {
      currentSort.field = field;
      currentSort.direction = "desc";
    }

    // Clear all sort indicators, set current
    thead
      .querySelectorAll("th")
      .forEach((h) => h.classList.remove("sort-asc", "sort-desc"));
    th.classList.add(
      currentSort.direction === "asc" ? "sort-asc" : "sort-desc",
    );

    leaderboardPagination.currentPage = 1;
    renderCurrentLeaderboard();
  });
}

// ══════════════════════════════════════════════════════════════
// COLUMN TOOLTIPS
// ══════════════════════════════════════════════════════════════

// ══════════════════════════════════════════════════════════════
// EXPLANATION TOOLTIP STATE MANAGER
// ══════════════════════════════════════════════════════════════

const explanationTooltipState = {
  activeTrigger: null,
  activeMode: null, // "column", "metric", or null
  hideTimeout: null,
};

function getExplanationTooltipElements() {
  return {
    tooltip: document.getElementById("column-tooltip"),
    titleEl: document.getElementById("tooltip-title"),
    defEl: document.getElementById("tooltip-definition"),
    formulaEl: document.getElementById("tooltip-formula"),
    sourcesEl: document.getElementById("tooltip-sources"),
    limEl: document.getElementById("tooltip-limitations"),
    closeBtn: document.getElementById("tooltip-close"),
  };
}

function positionExplanationTooltip(trigger) {
  const { tooltip } = getExplanationTooltipElements();
  if (!tooltip || !trigger) return;

  tooltip.classList.remove("tooltip-above");
  const rect = trigger.getBoundingClientRect();
  const tooltipW = tooltip.offsetWidth;
  const tooltipH = tooltip.offsetHeight;
  const gap = 10;
  const vpW = window.innerWidth;
  const vpH = window.innerHeight;

  const centerX = rect.left + rect.width / 2;
  let left = centerX - tooltipW / 2;
  left = Math.max(12, Math.min(left, vpW - tooltipW - 12));

  const arrowLeft = Math.max(20, Math.min(centerX - left, tooltipW - 20));
  tooltip.style.setProperty("--arrow-left", `${arrowLeft}px`);

  const spaceBelow = vpH - rect.bottom - gap;
  const spaceAbove = rect.top - gap;
  let top;
  if (spaceBelow >= tooltipH || spaceBelow >= spaceAbove) {
    top = rect.bottom + gap;
    tooltip.classList.remove("tooltip-above");
  } else {
    top = rect.top - tooltipH - gap;
    tooltip.classList.add("tooltip-above");
  }
  top = Math.max(8, Math.min(top, vpH - tooltipH - 8));

  tooltip.style.top = `${top}px`;
  tooltip.style.left = `${left}px`;
}

function cancelExplanationTooltipHide() {
  if (explanationTooltipState.hideTimeout) {
    clearTimeout(explanationTooltipState.hideTimeout);
    explanationTooltipState.hideTimeout = null;
  }
}

function hideExplanationTooltip({ restoreFocus = false } = {}) {
  cancelExplanationTooltipHide();
  const triggerToReset = explanationTooltipState.activeTrigger;
  explanationTooltipState.activeTrigger = null;
  explanationTooltipState.activeMode = null;

  if (triggerToReset && typeof triggerToReset.setAttribute === "function") {
    triggerToReset.setAttribute("aria-expanded", "false");
  }

  const { tooltip } = getExplanationTooltipElements();
  if (tooltip) {
    tooltip.style.display = "none";
  }

  if (restoreFocus && triggerToReset && typeof triggerToReset.focus === "function") {
    triggerToReset.focus();
  }
}

function scheduleExplanationTooltipHide() {
  if (explanationTooltipState.activeMode === "column") {
    cancelExplanationTooltipHide();
    explanationTooltipState.hideTimeout = setTimeout(() => {
      hideExplanationTooltip({ restoreFocus: false });
    }, 300);
  }
}

function showExplanationTooltip({
  trigger,
  mode,
  title,
  definition,
  formula,
  sources,
  limitations,
}) {
  if (!trigger) return;
  cancelExplanationTooltipHide();

  if (explanationTooltipState.activeTrigger && explanationTooltipState.activeTrigger !== trigger) {
    hideExplanationTooltip({ restoreFocus: false });
  }

  const { tooltip, titleEl, defEl, formulaEl, sourcesEl, limEl } = getExplanationTooltipElements();
  if (!tooltip) return;

  if (titleEl) titleEl.textContent = title || "";
  if (defEl) defEl.textContent = definition || "—";
  if (formulaEl) formulaEl.textContent = formula || "—";
  if (sourcesEl) sourcesEl.textContent = sources || "—";
  if (limEl) limEl.textContent = limitations || "—";

  trigger.setAttribute("aria-expanded", "true");
  explanationTooltipState.activeTrigger = trigger;
  explanationTooltipState.activeMode = mode;

  tooltip.style.display = "block";
  positionExplanationTooltip(trigger);
}

function resolveColumnExplanation(btn, columnDefs = window.__columnDefs || {}) {
  if (btn.dataset.capabilityHelp) {
    const key = btn.dataset.capabilityHelp;
    const helpMap = window.__capabilityHelpMap;
    if (helpMap && helpMap.has(key)) {
      return helpMap.get(key);
    }
  }

  const col = btn.dataset.col;
  if (!col) return null;

  const def = columnDefs[col] ||
    {
      performance: {
        label: "AA Intelligence",
        definition:
          "Artificial Analysis Intelligence Index, preserved unchanged for the Performance ranking.",
        formula: "Performance score = AA Intelligence Index",
        sources: "Artificial Analysis",
        limitations: "LLMDEX does not independently rerun this benchmark. Benchmarks test narrow capabilities.",
      },
      llmdex_score: {
        label: "LLMDEX Score",
        definition:
          "Family-level cross-source consensus score combining Artificial Analysis and LLMStats percentile ranks.",
        formula: "50% AA matched-universe percentile + 50% LLMStats General percentile",
        sources: "Artificial Analysis, LLMStats, and LLMDEX identity matching",
        limitations: "Available only for confidently matched model families. Raw source scores are not averaged.",
      },
      price: {
        label: "Price ($/1M)",
        definition:
          "Blended API price per 1,000,000 tokens based on 60% prompt input and 40% completion output pricing.",
        formula: "60% input cost + 40% output cost per 1M tokens",
        sources: "Artificial Analysis pricing observations",
        limitations: "Excludes self-hosting, hardware, electricity, engineering, and operational costs. Missing price components are not fabricated.",
      },
      cost_input: {
        label: "Price ($/1M)",
        definition:
          "Blended API price per 1,000,000 tokens based on 60% prompt input and 40% completion output pricing.",
        formula: "60% input cost + 40% output cost per 1M tokens",
        sources: "Artificial Analysis pricing observations",
        limitations: "Excludes self-hosting, hardware, electricity, engineering, and operational costs. Missing price components are not fabricated.",
      },
      speed: {
        label: "Speed (t/s)",
        definition:
          "The measured number of generated output tokens per second.",
        formula: "Generated output tokens divided by generation time",
        sources: "Artificial Analysis throughput observations",
        limitations: "Higher is better. Output throughput is distinct from time to first token (TTFT) and total response latency. May vary across providers and measurement periods.",
      },
      context: {
        label: "Context Window",
        definition:
          "Maximum listed input token capacity supported by the model or deployment.",
        formula: "Published maximum input token capacity",
        sources: "Artificial Analysis / Provider documentation",
        limitations: "Maximum listed token capacity does not guarantee equivalent retrieval accuracy or reasoning quality across the entire window.",
      },
      composite: {
        label: "Composite Score",
        definition:
          "An LLMDEX-derived ranking balancing model performance, listed API cost, and measured generation speed.",
        formula: "50% performance + 30% cost efficiency + 20% speed. Missing components are reweighted proportionally.",
        sources: "Artificial Analysis observations processed by LLMDEX",
        limitations: "The weights are a product choice and may not fit every workload or organization.",
      },
      efficiency: {
        label: "Efficiency Rank",
        definition:
          "Performance relative to the model's listed blended API price, normalized across eligible models.",
        formula: "Performance divided by blended listed API cost, converted to a percentile rank.",
        sources: "Artificial Analysis performance and pricing observations; LLMDEX-derived ranking",
        limitations: "Self-hosting, hardware, electricity, and operational costs are excluded. Models without a valid listed API price are excluded from efficiency ranking.",
      },
      confidence: {
        label: "Confidence Factor",
        definition:
          "An identity and data completeness indicator reflecting cross-source match strength and metric availability.",
        formula: "Weighted index of identity verification and source coverage",
        sources: "LLMDEX identity layer and quality pipeline",
        limitations: "Reflects structural metadata match confidence, not model response accuracy.",
      },
      latency: {
        label: "Total Response Latency",
        definition:
          "Measured duration in seconds for a complete API response payload.",
        formula: "End-to-end response time in seconds",
        sources: "Artificial Analysis latency observations",
        limitations: "Includes network transit, queue time, and processing delay. Distinct from output throughput (t/s).",
      },
      cost_index: {
        label: "Cost Efficiency Score",
        definition:
          "Percentile rank of cost efficiency based on blended API pricing.",
        formula: "Percentile rank of performance relative to cost",
        sources: "Artificial Analysis pricing observations",
        limitations: "Excludes hosting and operational infrastructure costs.",
      },
      speed_index: {
        label: "Speed Score",
        definition:
          "Percentile rank of generation speed measured in output tokens per second.",
        formula: "Percentile rank of output throughput",
        sources: "Artificial Analysis throughput observations",
        limitations: "Does not reflect time to first token or network latency.",
      },
      source_count: {
        label: "Source Coverage",
        definition:
          "Number of validated benchmark data sources contributing observations for this model.",
        formula: "Count of active sources",
        sources: "LLMDEX quality pipeline",
        limitations: "Fewer sources reduce cross-validation depth.",
      },
    }[col] || {
      title: col.charAt(0).toUpperCase() + col.slice(1).replace(/_/g, " "),
      definition: "Information unavailable",
      formula: "N/A",
      sources: "N/A",
      limitations: "N/A",
    };

  return {
    title: def.label || def.title || col,
    definition: def.definition || "—",
    formula: def.formula || "—",
    sources: def.data_sources || def.sources || "—",
    limitations: def.limitations || "—",
  };
}

function setupTooltips(columnDefs) {
  window.__columnDefs = columnDefs || window.__columnDefs || {};
  bindSharedExplanationEvents();
}

function setupMetricHelp() {
  bindSharedExplanationEvents();
}

function bindSharedExplanationEvents() {
  if (window.__explanationEventsBound) return;
  window.__explanationEventsBound = true;

  const { tooltip, closeBtn } = getExplanationTooltipElements();

  if (closeBtn) {
    closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (explanationTooltipState.activeTrigger) {
        hideExplanationTooltip({ restoreFocus: true });
      }
    });
  }

  window.addEventListener(
    "scroll",
    () => {
      if (explanationTooltipState.activeTrigger) {
        hideExplanationTooltip({ restoreFocus: false });
      }
    },
    { passive: true },
  );

  if (tooltip) {
    tooltip.addEventListener("mouseenter", cancelExplanationTooltipHide);
    tooltip.addEventListener("mouseleave", () => {
      if (explanationTooltipState.activeMode === "column") {
        scheduleExplanationTooltipHide();
      }
    });
  }

  document.addEventListener("click", (e) => {
    const metricBtn = closestElement(e.target, ".metric-info-btn");
    if (metricBtn) {
      e.preventDefault();
      e.stopPropagation();
      if (explanationTooltipState.activeTrigger === metricBtn) {
        hideExplanationTooltip({ restoreFocus: true });
      } else {
        const key = metricBtn.dataset.metricHelp;
        const help = METRIC_HELP[key];
        if (help) {
          showExplanationTooltip({
            trigger: metricBtn,
            mode: "metric",
            title: help.title,
            definition: help.definition,
            formula: help.formula,
            sources: help.sources,
            limitations: help.limitations,
          });
        }
      }
      return;
    }

    const colBtn = closestElement(e.target, ".column-info-btn") || closestElement(e.target, ".info-icon");
    if (colBtn) {
      e.preventDefault();
      e.stopPropagation();
      if (explanationTooltipState.activeTrigger === colBtn) {
        hideExplanationTooltip({ restoreFocus: true });
      } else {
        const info = resolveColumnExplanation(colBtn);
        if (info) {
          showExplanationTooltip({
            trigger: colBtn,
            mode: "column",
            title: info.title,
            definition: info.definition,
            formula: info.formula,
            sources: info.sources,
            limitations: info.limitations,
          });
        }
      }
      return;
    }

    const { tooltip: activeTooltip } = getExplanationTooltipElements();
    if (
      explanationTooltipState.activeTrigger &&
      activeTooltip &&
      activeTooltip.style.display === "block" &&
      !activeTooltip.contains(e.target)
    ) {
      hideExplanationTooltip({ restoreFocus: false });
    }
  });

  document.addEventListener(
    "mouseenter",
    (e) => {
      const colBtn = closestElement(e.target, ".column-info-btn") || closestElement(e.target, ".info-icon");
      if (colBtn && !closestElement(e.target, ".metric-info-btn")) {
        if (explanationTooltipState.activeMode !== "metric") {
          const info = resolveColumnExplanation(colBtn);
          if (info) {
            showExplanationTooltip({
              trigger: colBtn,
              mode: "column",
              title: info.title,
              definition: info.definition,
              formula: info.formula,
              sources: info.sources,
              limitations: info.limitations,
            });
          }
        }
      }
    },
    true,
  );

  document.addEventListener(
    "mouseleave",
    (e) => {
      const colBtn = closestElement(e.target, ".column-info-btn") || closestElement(e.target, ".info-icon");
      if (colBtn && !closestElement(e.target, ".metric-info-btn")) {
        if (explanationTooltipState.activeMode === "column") {
          scheduleExplanationTooltipHide();
        }
      }
    },
    true,
  );

  document.addEventListener("keydown", (e) => {
    if ((e.key === "Escape" || e.key === "Esc") && explanationTooltipState.activeTrigger) {
      hideExplanationTooltip({ restoreFocus: true });
    }
  });
}

// ══════════════════════════════════════════════════════════════
// MODEL COMPARISON
// ══════════════════════════════════════════════════════════════

function getSelectedSlugs() {
  return Array.from(selectedModelIds);
}

function getModelDisplayName(slug) {
  if (!allDataRef) return slug;
  const m = allDataRef.find(
    (d) =>
      d.model_slug === slug ||
      d.canonical_name === slug ||
      d.model_name === slug,
  );
  return m ? m.canonical_name || m.model_name || slug : slug;
}

function updateCompareBar() {
  const slugs = getSelectedSlugs();
  const bar = document.getElementById("compare-floating-bar");
  const countEl = document.getElementById("compare-count");
  const inlineBtn = document.getElementById("compare-btn");
  const selectedList = document.getElementById("compare-selected-models");
  const goBtn = document.getElementById("compare-go-btn");

  // Update the inline button count
  if (countEl) countEl.textContent = slugs.length;
  if (inlineBtn) inlineBtn.disabled = slugs.length < 2;

  // Show/hide floating bar
  if (bar) {
    if (slugs.length > 0) {
      bar.classList.add("visible");
    } else {
      bar.classList.remove("visible");
    }
  }

  // Render selected model chips
  if (selectedList) {
    selectedList.innerHTML = slugs
      .map((slug) => {
        const name = getModelDisplayName(slug);
        return `<span class="compare-chip">
        ${name}
        <button class="compare-chip-remove" data-slug="${slug}" title="Remove">×</button>
      </span>`;
      })
      .join("");

    // Bind remove buttons
    selectedList.querySelectorAll(".compare-chip-remove").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const slug = btn.dataset.slug;
        selectedModelIds.delete(slug);
        const cb = document.querySelector(
          `.model-checkbox[data-slug="${slug}"]`,
        );
        if (cb) {
          cb.checked = false;
        }
        const toggle = document.querySelector(
          `.model-compare-toggle[data-slug="${slug}"]`,
        );
        if (toggle) {
          toggle.setAttribute("aria-pressed", "false");
          toggle.innerHTML = '<i class="fas fa-plus"></i>';
        }
        updateCompareBar();
      });
    });
  }

  // Enable/disable go button
  if (goBtn) {
    goBtn.disabled = slugs.length < 2;
    goBtn.querySelector(".compare-go-count").textContent = slugs.length;
  }
}

function setupComparison(allData) {
  const section = document.getElementById("comparison-section");
  const closeBtn = document.getElementById("close-comparison");
  if (!section) return;

  // Inject floating compare bar into page
  const bar = document.createElement("div");
  bar.id = "compare-floating-bar";
  bar.className = "compare-floating-bar glass";
  bar.innerHTML = `
    <div class="compare-bar-content">
      <div class="compare-bar-left">
        <i class="fas fa-columns compare-bar-icon"></i>
        <span class="compare-bar-label">Compare Models</span>
        <div id="compare-selected-models" class="compare-selected-models"></div>
      </div>
      <div class="compare-bar-right">
        <button class="btn secondary compare-clear-btn" id="compare-clear-btn">
          <i class="fas fa-times"></i> Clear
        </button>
        <button class="btn primary compare-go" id="compare-go-btn" disabled>
          <i class="fas fa-chart-radar"></i> Compare <span class="compare-go-count">0</span>
        </button>
      </div>
    </div>
  `;
  document.body.appendChild(bar);

  // Compact +/âˆ’ controls replace a column of visible checkboxes.
  document
    .querySelector("#models-table tbody")
    .addEventListener("click", (event) => {
      const toggle = closestElement(event.target, ".model-compare-toggle");
      if (!toggle) return;
      event.preventDefault();
      const slug = toggle.dataset.slug;
      if (!slug) return;
      if (selectedModelIds.has(slug)) selectedModelIds.delete(slug);
      else selectedModelIds.add(slug);
      const selected = selectedModelIds.has(slug);
      toggle.setAttribute("aria-pressed", selected ? "true" : "false");
      toggle.innerHTML = `<i class="fas fa-${selected ? "minus" : "plus"}"></i>`;
      const checkbox = toggle.parentElement.querySelector(".model-checkbox");
      if (checkbox) checkbox.checked = selected;
      updateCompareBar();
    });

  // Also handle the inline compare button
  const inlineBtn = document.getElementById("compare-btn");
  if (inlineBtn) {
    inlineBtn.addEventListener("click", () =>
      triggerComparison(allData, section),
    );
  }

  // Floating bar go button
  document.getElementById("compare-go-btn").addEventListener("click", () => {
    triggerComparison(allData, section);
  });

  // Clear button
  document.getElementById("compare-clear-btn").addEventListener("click", () => {
    selectedModelIds.clear();
    document.querySelectorAll(".model-checkbox:checked").forEach((cb) => {
      cb.checked = false;
    });
    document.querySelectorAll(".model-compare-toggle").forEach((toggle) => {
      toggle.setAttribute("aria-pressed", "false");
      toggle.innerHTML = '<i class="fas fa-plus"></i>';
    });
    updateCompareBar();
  });

  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      section.style.display = "none";
    });
  }
}

function triggerComparison(allData, section) {
  const slugs = getSelectedSlugs();
  if (slugs.length < 2) return;

  const findModel = (slug) => {
    return allData.find(
      (d) =>
        d.model_slug === slug ||
        d.canonical_name === slug ||
        d.model_name === slug,
    );
  };

  const models = slugs.map(findModel).filter(Boolean);
  if (models.length < 2) return;

  section.style.display = "block";
  renderComparisonRadar(models);
  section.scrollIntoView({ behavior: "smooth" });
}

function renderComparisonRadar(models) {
  const theme = chartTheme();
  const colors = theme.categorical;
  const fills = [
    "rgba(59,130,246,0.15)",
    "rgba(245,158,11,0.15)",
    "rgba(16,185,129,0.15)",
    "rgba(168,85,247,0.15)",
    "rgba(236,72,153,0.15)",
  ];

  const axesDef = [
    { name: "Performance", key: "adjusted_performance" },
    { name: "Cost Efficiency", key: "cost_index" },
    { name: "Coding", key: "coding_score" },
    { name: "Reasoning", key: "reasoning_score" },
    { name: "Speed", key: "speed_index" },
  ];

  const traces = models.map((model, i) => {
    const values = axesDef.map((a) => {
      const v = model[a.key];
      return v != null ? v : 0;
    });
    values.push(values[0]);
    const labels = axesDef.map((a) => a.name);
    labels.push(labels[0]);

    return {
      type: "scatterpolar",
      r: values,
      theta: labels,
      fill: "toself",
      fillcolor: fills[i % fills.length],
      line: { color: colors[i % colors.length] },
      name: model.canonical_name || model.model_name,
    };
  });

  const isMobile = window.innerWidth <= 768;
  const layout = {
    title: {
      text: "Model Comparison",
      font: { color: theme.text, size: isMobile ? 13 : 18 },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    margin: isMobile ? { t: 45, b: 65, l: 40, r: 40 } : { t: 60, b: 30 },
    polar: {
      radialaxis: {
        visible: true,
        range: [0, 100],
        color: theme.muted,
        gridcolor: theme.grid,
        tickfont: { size: isMobile ? 6 : 12, color: theme.muted },
      },
      bgcolor: "rgba(0,0,0,0)",
      angularaxis: {
        color: theme.text,
        gridcolor: theme.grid,
        tickfont: { size: isMobile ? 7 : 12, color: theme.text },
      },
    },
    showlegend: true,
    legend: {
      font: { color: theme.text, size: isMobile ? 9 : 12 },
      orientation: isMobile ? "h" : "v",
      y: isMobile ? -0.3 : undefined,
      x: isMobile ? 0.5 : undefined,
      xanchor: isMobile ? "center" : undefined,
    },
  };

  Plotly.newPlot("comparison-radar", traces, layout, {
    responsive: true,
    displayModeBar: false,
  });
}

// ══════════════════════════════════════════════════════════════
// FAMILY GROWTH EXPLORER (Part 8 implementation)
// ══════════════════════════════════════════════════════════════

/**
 * Detect sub-family from model name (mirrors Python pipeline logic).
 */
function detectSubFamily(name, provider) {
  const n = name.toLowerCase();
  if (n.includes("claude")) {
    if (n.includes("fable")) return "Claude Fable";
    if (n.includes("opus")) return "Claude Opus";
    if (n.includes("sonnet")) return "Claude Sonnet";
    if (n.includes("haiku")) return "Claude Haiku";
    return "Claude Other";
  }
  if (n.includes("gemini")) {
    if (n.includes("pro")) return "Gemini Pro";
    if (n.includes("flash")) return "Gemini Flash";
    if (n.includes("ultra")) return "Gemini Ultra";
    if (n.includes("nano")) return "Gemini Nano";
    return "Gemini Other";
  }
  if (n.includes("gpt")) {
    if (n.includes("mini")) return "GPT Mini";
    if (n.includes("medium")) return "GPT Medium";
    if (n.includes("high")) return "GPT High";
    if (n.includes("codex")) return "GPT Codex";
    if (n.includes("pro")) return "GPT Pro";
    if (n.includes("oss")) return "GPT OSS";
    return "GPT Other";
  }
  if (n.includes("deepseek")) {
    if (n.includes("r1")) return "DeepSeek R";
    if (n.includes("speciale")) return "DeepSeek Speciale";
    return "DeepSeek V";
  }
  if (n.includes("qwen")) {
    if (n.includes("max")) return "Qwen Max";
    if (n.includes("plus")) return "Qwen Plus";
    return "Qwen Base";
  }
  if (n.includes("kimi")) return "Kimi";
  if (n.includes("glm")) return "GLM";
  if (n.includes("grok")) return "Grok";
  if (n.includes("llama")) return "Meta Llama";
  if (n.includes("minimax")) return "MiniMax";
  if (n.includes("mimo")) return "MiMo";
  if (
    provider &&
    !["unknown", "other", "null"].includes(provider.toLowerCase())
  )
    return provider;
  return name.split(" ")[0] || "Unknown";
}

/**
 * Extract the brand (top-level company) from a sub-family name.
 * e.g. "Claude Opus" → "Claude", "Gemini Flash" → "Gemini", "GPT High" → "GPT"
 */
function getBrandFromSubFamily(subFamily) {
  const brandMap = {
    Claude: [
      "Claude Opus",
      "Claude Sonnet",
      "Claude Haiku",
      "Claude Other",
      "Claude Base",
    ],
    Gemini: [
      "Gemini Pro",
      "Gemini Flash",
      "Gemini Ultra",
      "Gemini Nano",
      "Gemini Other",
      "Gemini Base",
    ],
    GPT: [
      "GPT Mini",
      "GPT Medium",
      "GPT High",
      "GPT Codex",
      "GPT Pro",
      "GPT OSS",
      "GPT Other",
      "GPT Base",
    ],
    DeepSeek: [
      "DeepSeek R",
      "DeepSeek Speciale",
      "DeepSeek V",
      "DeepSeek Base",
    ],
    Qwen: ["Qwen Max", "Qwen Plus", "Qwen Base"],
  };
  for (const [brand, subs] of Object.entries(brandMap)) {
    if (subs.includes(subFamily)) return brand;
  }
  // For single-name families like "Kimi", "GLM", the sub-family IS the brand
  return subFamily;
}

/**
 * Build family history from live index data (client-side fallback).
 */
function buildFamiliesFromIndex(allData) {
  const families = {};
  allData.forEach((row) => {
    const name = row.canonical_name || row.model_name;
    if (!name) return;
    const perf = row.adjusted_performance ?? row.performance_index;
    if (perf == null) return;
    const fam = detectSubFamily(name, row.provider);
    if (!families[fam]) families[fam] = [];
    families[fam].push({
      name,
      performance: perf,
      rank: row.performance_rank,
      provider: row.provider,
    });
  });
  const result = {};
  for (const [fam, members] of Object.entries(families)) {
    if (members.length < 2) continue;
    members.sort((a, b) => a.performance - b.performance);
    result[fam] = members;
  }
  return result;
}

// Vibrant, modern glassmorphism palette — highly distinguishable and premium
const SUB_FAMILY_COLORS = [
  { fill: "rgba(45, 212, 191, 0.95)", line: "#14b8a6" }, // teal
  { fill: "rgba(167, 139, 250, 0.95)", line: "#8b5cf6" }, // purple
  { fill: "rgba(251, 146, 60, 0.95)", line: "#f97316" }, // orange
  { fill: "rgba(56, 189, 248, 0.95)", line: "#0ea5e9" }, // sky
  { fill: "rgba(244, 114, 182, 0.95)", line: "#ec4899" }, // pink
  { fill: "rgba(250, 204, 21, 0.95)", line: "#eab308" }, // yellow
  { fill: "rgba(163, 230, 53, 0.95)", line: "#84cc16" }, // lime
];

async function setupFamilyExplorer(allData) {
  const chartDiv = document.getElementById("family-chart");
  const selector = document.getElementById("family-selector");
  const explanation = document.querySelector(".family-explanation-text");

  if (!chartDiv || !selector) return;

  // 1. Load sub-family data
  let subFamilyData = {};
  let dataSource = "static";
  try {
    const res = await fetch("../data/history/family_growth.json");
    if (res.ok) {
      subFamilyData = await res.json();
    }
  } catch (e) {
    console.warn("family_growth.json not available:", e);
  }

  // Fallback: build from live index data
  if (
    Object.keys(subFamilyData).length === 0 &&
    allData &&
    allData.length > 0
  ) {
    console.log("Building family history from live index data...");
    subFamilyData = buildFamiliesFromIndex(allData);
    dataSource = "live";
  }

  if (Object.keys(subFamilyData).length === 0) {
    chartDiv.innerHTML =
      "<p class='error-msg'>No family history data available.</p>";
    return;
  }

  // 2. Group sub-families into brands
  //    brandGroups = { "Claude": { "Claude Opus": [...], "Claude Sonnet": [...] }, ... }
  const brandGroups = {};
  for (const [subFam, members] of Object.entries(subFamilyData)) {
    const brand = getBrandFromSubFamily(subFam);
    if (!brandGroups[brand]) brandGroups[brand] = {};
    brandGroups[brand][subFam] = members;
  }

  // Only show brands that have at least 2 sub-families (so there's something to compare)
  // OR brands with 1 sub-family that has multiple variants
  const brands = Object.keys(brandGroups).sort();

  if (brands.length === 0) {
    chartDiv.innerHTML = "<p class='error-msg'>No family data available.</p>";
    return;
  }

  // 3. Populate Dropdown with brand names
  selector.innerHTML = '<option value="">Select a company / brand...</option>';

  brands.forEach((brand) => {
    const subFams = Object.keys(brandGroups[brand]);
    const totalVariants = Object.values(brandGroups[brand]).reduce(
      (sum, m) => sum + m.length,
      0,
    );
    const opt = document.createElement("option");
    opt.value = brand;
    opt.textContent = `${brand} (${subFams.length} ${subFams.length > 1 ? "families" : "family"}, ${totalVariants} models)`;
    selector.appendChild(opt);
  });

  // 4. Render Chart Function
  const renderChart = (brand) => {
    // If no brand selected, show empty state
    if (!brand || !brandGroups[brand]) {
      chartDiv.innerHTML = `
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;min-height:400px;color:var(--text-secondary);text-align:center;">
           <div style="background: rgba(255,255,255,0.03); padding: 1.5rem; border-radius: 50%; margin-bottom: 1.5rem; box-shadow: 0 4px 30px rgba(0,0,0,0.1); border: 1px solid rgba(255,255,255,0.05);">
             <i class="fas fa-chart-bar" style="font-size:3.5rem;color:var(--accent-glow);opacity:0.8;"></i>
           </div>
           <h3 style="color:#f8fafc; margin-bottom: 0.5rem; font-size: 1.3rem;">Compare Model Families</h3>
           <p style="font-size:1rem; max-width: 340px; opacity: 0.8; line-height: 1.5;">Select a company from the dropdown to compare its model families side by side — Opus vs Sonnet vs Haiku, Pro vs Flash, and more.</p>
        </div>`;
      if (explanation) explanation.style.display = "block";
      return;
    }

    const subFams = brandGroups[brand];
    const subFamNames = Object.keys(subFams).sort();

    // For each sub-family, pick the BEST performing variant as the representative,
    // plus show all variants as bars grouped by sub-family
    const traces = [];

    // Build: each sub-family becomes a trace (group) in the grouped bar chart
    // X-axis: sub-family names (Opus, Sonnet, Haiku)
    // We'll show ALL variants per sub-family as individual bars

    // Collect all variants across all sub-families, tagged with their sub-family
    const allVariants = [];
    subFamNames.forEach((sf, sfIdx) => {
      const members = [...subFams[sf]].sort(
        (a, b) => a.performance - b.performance,
      );
      members.forEach((m) => {
        allVariants.push({
          ...m,
          subFamily: sf,
          subFamilyIdx: sfIdx,
          // Extract just the sub-family type (e.g. "Opus" from "Claude Opus")
          subFamilyShort: sf.replace(brand + " ", "") || sf,
        });
      });
    });

    // Sort all variants by sub-family then by performance
    allVariants.sort((a, b) => {
      if (a.subFamilyIdx !== b.subFamilyIdx)
        return a.subFamilyIdx - b.subFamilyIdx;
      return a.performance - b.performance;
    });

    // Clean label: transform full dates into (MM/DD) to avoid identical overlapping bars
    function cleanLabel(name) {
      let s = name
        .replace(/\s*\(?20\d{2}-(\d{2})-(\d{2})\)?/g, " ($1/$2)")
        .replace(/\(Max Thinking\)/gi, "(Think.)")
        .replace(/\(Thinking\)/gi, "(Think.)")
        .replace(/\bNEW\b/gi, "")
        .replace(/\bPreview\b/gi, "")
        .trim();
      // Strip brand prefix for brevity
      const brandParts = brand.split(" ");
      brandParts.forEach((p) => {
        const regex = new RegExp("\\b" + p + "\\b", "gi");
        s = s.replace(regex, "");
      });
      s = s.replace(/\s+/g, " ").trim();
      if (s.length === 0) s = name;
      return s.length > 25 ? s.slice(0, 24) + "…" : s;
    }

    // We will use a single trace for all bars to keep them perfectly centered and wide,
    // and dummy traces for the legend items.
    const xLabelsAll = [];
    const yValuesAll = [];
    const hoverTextsAll = [];
    const markerColorsAll = [];
    const markerLineColorsAll = [];

    // Create one dummy trace per sub-family for legend + color grouping,
    // and collect all bars into the main arrays.
    subFamNames.forEach((sf, sfIdx) => {
      const members = [...subFams[sf]].sort(
        (a, b) => a.performance - b.performance,
      );
      const color = SUB_FAMILY_COLORS[sfIdx % SUB_FAMILY_COLORS.length];
      const shortName = sf.replace(brand + " ", "") || sf;

      members.forEach((m) => {
        xLabelsAll.push(cleanLabel(m.name));
        yValuesAll.push(m.performance);
        markerColorsAll.push(color.fill);
        markerLineColorsAll.push(color.line);

        const rank = m.rank != null ? `#${m.rank}` : "N/A";
        let impStr = "";
        if (m.predecessor) {
          const sign = m.improvement_abs >= 0 ? "+" : "";
          impStr = `<br>Change: <b>${sign}${m.improvement_abs.toFixed(1)} pts</b> (${sign}${m.improvement_pct}%)`;
        }
        hoverTextsAll.push(
          `<b>${m.name}</b><br>` +
            `Family: <b>${shortName}</b><br>` +
            `Performance: <b>${m.performance.toFixed(1)}</b><br>` +
            `Global Rank: ${rank}${impStr}`,
        );
      });

      // Add dummy trace for the legend
      traces.push({
        x: [null],
        y: [null],
        type: "scatter",
        mode: "markers",
        name: shortName,
        marker: {
          color: color.fill,
          symbol: "square",
          size: 15,
          line: { color: color.line, width: 1 },
        },
        hoverinfo: "none",
        showlegend: true,
      });
    });

    // Add the main unified trace containing all bars perfectly centered
    traces.push({
      x: xLabelsAll,
      y: yValuesAll,
      type: "bar",
      name: "Models",
      marker: {
        color: markerColorsAll,
        line: { color: markerLineColorsAll, width: 1 },
        cornerradius: 4,
      },
      text: yValuesAll.map((v) => v.toFixed(1)),
      textposition: "outside",
      constraintext: "none",
      textfont: {
        color: "#ffffff",
        size: 13,
        family: "Inter, system-ui, sans-serif",
      },
      hovertext: hoverTextsAll,
      hoverinfo: "text",
      cliponaxis: false,
      showlegend: false,
    });

    // Calculate Y range — generous headroom for outside text labels
    const allPerfs = allVariants.map((v) => v.performance);
    const minY = Math.min(...allPerfs);
    const maxY = Math.max(...allPerfs);
    const spread = maxY - minY;
    const rangeFloor = Math.max(0, minY - (spread > 0 ? spread * 0.25 : 10));
    const rangeCeil = maxY + (spread > 0 ? spread * 0.35 : 8);

    const isMobile = window.innerWidth <= 768;
    const layout = {
      title: {
        text: `<b>${brand}</b>${isMobile ? "" : " — Family Comparison"}`,
        font: {
          color: theme.text,
          size: isMobile ? 15 : 18,
          family: "Inter, system-ui, sans-serif",
        },
        y: 0.97,
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", color: theme.muted },
      xaxis: {
        gridcolor: theme.grid,
        tickangle: isMobile ? -45 : 0,
        automargin: true,
        showgrid: false,
        tickfont: { size: isMobile ? 10 : 13, color: theme.text },
        type: "category",
        categoryorder: "array",
        categoryarray: xLabelsAll,
        tickpad: isMobile ? 8 : 14,
        linecolor: theme.grid,
      },
      yaxis: {
        title: {
          text: isMobile ? "Score" : "Performance Score",
          font: { color: theme.muted, size: isMobile ? 10 : 11 },
        },
        gridcolor: theme.grid,
        zerolinecolor: theme.grid,
        range: [rangeFloor, rangeCeil],
        tickfont: { size: isMobile ? 10 : 11, color: theme.muted },
      },
      margin: isMobile
        ? { t: 40, r: 15, b: 120, l: 45 }
        : { t: 50, r: 20, b: 140, l: 55 },
      showlegend: true,
      legend: {
        font: {
          color: theme.text,
          size: 13,
          family: "Inter, system-ui, sans-serif",
        },
        bgcolor: "rgba(0,0,0,0)",
        orientation: "h",
        y: -0.3,
        x: 0.5,
        xanchor: "center",
      },
      hovermode: "closest",
      bargap: 0.15,
      height: 550,
    };

    chartDiv.innerHTML = "";

    // Make it horizontally scrollable: dynamically scale width based on data
    const numBars = xLabelsAll.length;
    const padding = 100;
    const pixelsPerBar = 150;
    const minWidthNeeded = numBars * pixelsPerBar + padding;
    const parentWidth = chartDiv.parentElement
      ? chartDiv.parentElement.offsetWidth
      : 800;

    layout.width = Math.max(parentWidth, minWidthNeeded);

    chartDiv.style.overflowX = "auto";
    chartDiv.style.overflowY = "hidden";

    Plotly.newPlot(chartDiv, traces, layout, {
      displayModeBar: true,
      scrollZoom: true,
      responsive: false,
    });

    // Caption
    const existingCap = chartDiv.querySelector(".family-chart-caption");
    if (!existingCap) {
      const cap = document.createElement("p");
      cap.className = "family-chart-caption";
      cap.style.cssText =
        "text-align:center;color:#94a3b8;font-size:0.8rem;margin-top:0.5rem;opacity:0.7;";
      const totalModels = allVariants.length;
      cap.textContent = `Comparing ${subFamNames.length} families, ${totalModels} models. Color-coded by family. Hover for details.`;
      chartDiv.appendChild(cap);
    }
  };

  // 5. Event Listener
  selector.addEventListener("change", (e) => {
    renderChart(e.target.value);
  });

  // Initial empty state
  renderChart("");
}

/**
 * Chronological company explorer. Release dates are cached from each model's
 * benchmark record by the publication pipeline, so score order is never
 * misrepresented as time.
 */
function sourceAgeHours(source) {
  const timestamp = Date.parse(source.last_successful_update || source.timestamp);
  return Number.isFinite(timestamp) ? Math.max(0, (Date.now() - timestamp) / 3600000) : null;
}

function ageLabel(source) {
  const hours = sourceAgeHours(source);
  return hours == null ? "age unavailable" : hours.toFixed(1) + "h old";
}

function staleSources(contract) {
  return Object.values(contract?.sources || {}).filter((source) => {
    const hours = sourceAgeHours(source);
    return hours == null || hours > 48;
  });
}

function renderDataQuality(contract) {
  const pill = document.getElementById("quality-status-pill");
  const health = document.getElementById("leaderboard-health");
  const grid = document.getElementById("quality-grid");
  const staleBanner = document.getElementById("stale-data-banner");
  if (!contract || !grid) {
    if (pill) pill.textContent = "Unavailable";
    if (health) health.innerHTML = '<span class="health-dot"></span><span>Quality contract unavailable</span>';
    return;
  }
  const stale = staleSources(contract);
  const status = stale.length ? "degraded" : contract.status || "unknown";
  if (pill) {
    pill.textContent = status === "healthy" ? "All sources healthy" : "Degraded";
    pill.className = `quality-status-pill quality-${status}`;
  }
  if (health) {
    health.className = `leaderboard-health quality-${status}`;
    health.innerHTML = `<span class="health-dot"></span><span>${status === "healthy" ? "Sources healthy" : "Source warning"} · ${escapeDisplay(contract.generated_at?.slice(0, 10) || "date unavailable")}</span>`;
  }
  const aa = contract.sources?.artificial_analysis || {};
  const llmstats = contract.sources?.llmstats || {};
  const counts = contract.counts || {};
  const qualityCard = (label, value, meta, sourceStatus = "") => `
    <div class="quality-card glass ${sourceStatus ? `source-${sourceStatus}` : ""}">
      <span>${escapeDisplay(label)}</span>
      <strong>${escapeDisplay(value ?? "—")}</strong>
      <small>${escapeDisplay(meta || "")}</small>
    </div>`;
  grid.innerHTML = [
    qualityCard(
      "Artificial Analysis",
      aa.status || "unknown",
      `${aa.rows_scraped ?? 0} rows · ${ageLabel(aa)}`,
      aa.status,
    ),
    qualityCard(
      "LLMStats",
      llmstats.status || "unknown",
      `${llmstats.rows_scraped ?? 0} rows · ${ageLabel(llmstats)}`,
      llmstats.status,
    ),
    qualityCard(
      "Consensus families",
      counts.consensus_scored_families ?? 0,
      `${counts.matched_families ?? 0} approved matches`,
    ),
    qualityCard(
      "Identity review",
      counts.identity_review_count ?? 0,
      `${counts.ambiguous_match_count ?? 0} ambiguous`,
    ),
    qualityCard(
      "AA only",
      counts.aa_only_families ?? 0,
      "Never penalized for missing LLMStats",
    ),
    qualityCard(
      "LLMStats only",
      counts.llmstats_only_families ?? 0,
      "Retained in capability views",
    ),
  ].join("");
  const warnings = [...(contract.warnings || []), ...stale.map((source) =>
    (source.source || "Source") + " snapshot: " + ageLabel(source))];
  if (staleBanner) {
    staleBanner.hidden = warnings.length === 0;
    staleBanner.innerHTML = warnings.length
      ? `<i class="fas fa-exclamation-triangle"></i><div><strong>Data quality notice</strong><ul>${warnings.map((warning) => `<li>${escapeDisplay(warning)}</li>`).join("")}</ul></div>`
      : "";
  }
}

function setupConsensusTrends(historyRows) {
  const selector = document.getElementById("consensus-family-selector");
  const chart = document.getElementById("consensus-trend-chart");
  if (!selector || !chart || !Array.isArray(historyRows)) return;
  const families = Array.from(
    new Map(
      historyRows.map((row) => [
        row.family_id,
        row.canonical_family_name || row.family_id,
      ]),
    ),
  ).sort((a, b) => a[1].localeCompare(b[1]));
  families.forEach(([familyId, name]) => {
    const option = document.createElement("option");
    option.value = familyId;
    option.textContent = name;
    selector.appendChild(option);
  });
  enhanceCustomSelect(selector, "history");
  const render = () => {
    const rows = historyRows
      .filter((row) => row.family_id === selector.value)
      .sort((a, b) =>
        String(a.snapshot_date).localeCompare(String(b.snapshot_date)),
      );
    if (!rows.length) {
      chart.innerHTML =
        '<p class="chart-empty-state">Choose a family to inspect its history.</p>';
      return;
    }
    const theme = chartTheme();
    const numberOrNull = (value) =>
      value === "" || value == null || Number.isNaN(Number(value))
        ? null
        : Number(value);
    const traces = [
      {
        x: rows.map((row) => row.snapshot_date),
        y: rows.map((row) => numberOrNull(row.llmdex_score)),
        name: "LLMDEX Score",
        mode: "lines+markers",
        line: { color: theme.strong, width: 3 },
      },
      {
        x: rows.map((row) => row.snapshot_date),
        y: rows.map((row) => numberOrNull(row.agreement)),
        name: "Agreement",
        mode: "lines+markers",
        line: { color: theme.mid, width: 2 },
      },
    ];
    Plotly.react(
      chart,
      traces,
      {
        height: 330,
        margin: { l: 48, r: 24, t: 24, b: 48 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: theme.text, family: "Space Grotesk" },
        xaxis: { gridcolor: theme.grid, title: "Snapshot date" },
        yaxis: { gridcolor: theme.grid, range: [0, 100], title: "Score / agreement" },
        legend: { orientation: "h", y: 1.14 },
        hovermode: "x unified",
      },
      { responsive: true, displayModeBar: false },
    );
  };
  selector.addEventListener("change", render);
}

async function setupFamilyExplorerModern(allData) {
  const chartDiv = document.getElementById("family-chart");
  const selector = document.getElementById("family-selector");
  const yearSelector = document.getElementById("family-year-filter");
  const explanation = document.querySelector(".family-explanation-text");
  if (!chartDiv || !selector) return;

  let familyData = {};
  try {
    const response = await fetch("../data/history/family_growth.json", {
      cache: "no-store",
    });
    if (response.ok) familyData = await response.json();
  } catch (error) {
    console.warn("Family history could not be loaded:", error);
  }
  if (!Object.keys(familyData).length) {
    familyData = buildFamiliesFromIndex(allData);
  }

  const brandForFamily = (family) => {
    if (family.startsWith("OpenAI")) return "GPT";
    if (family.startsWith("Meta ")) return "Llama";
    return family.split(" ")[0] || "Other";
  };
  const brandGroups = {};
  Object.entries(familyData).forEach(([family, members]) => {
    const brand = brandForFamily(family);
    if (!brandGroups[brand]) brandGroups[brand] = {};
    brandGroups[brand][family] = members;
  });

  const brands = Object.keys(brandGroups).sort((a, b) => a.localeCompare(b));
  selector.innerHTML = '<option value="">Choose a model company...</option>';
  brands.forEach((brand) => {
    const families = Object.keys(brandGroups[brand]);
    const releases = Object.values(brandGroups[brand]).reduce(
      (total, members) => total + members.length,
      0,
    );
    const option = document.createElement("option");
    option.value = brand;
    option.textContent = `${brand} · ${families.length} product ${families.length === 1 ? "line" : "lines"} · ${releases} releases`;
    selector.appendChild(option);
  });
  const customSelector = enhanceCustomSelect(selector, "family");
  const customYearSelector = enhanceCustomSelect(yearSelector, "year");
  let activeBrand = "";

  const validDate = (value) => {
    if (!value) return null;
    const parsed = new Date(`${value}T00:00:00Z`);
    return Number.isNaN(parsed.getTime()) ? null : parsed;
  };
  const formatDate = (value, includeDay = true) => {
    const parsed = validDate(value);
    if (!parsed) return "Release date pending";
    return new Intl.DateTimeFormat("en", {
      month: "short",
      day: includeDay ? "numeric" : undefined,
      year: "numeric",
      timeZone: "UTC",
    }).format(parsed);
  };
  const cleanFamilyLabel = (family, brand) =>
    family.replace(new RegExp(`^${brand}\\s*`, "i"), "").trim() || brand;

  const syncYearOptions = (rows) => {
    if (!yearSelector) return;
    const counts = new Map();
    rows.forEach((row) => {
      const date = validDate(row.release_date);
      if (!date) return;
      const year = String(date.getUTCFullYear());
      counts.set(year, (counts.get(year) || 0) + 1);
    });
    yearSelector.innerHTML = "";
    const allOption = document.createElement("option");
    allOption.value = "all";
    allOption.textContent = `All years · ${rows.length} releases`;
    yearSelector.appendChild(allOption);
    Array.from(counts.keys())
      .sort((left, right) => Number(right) - Number(left))
      .forEach((year) => {
        const option = document.createElement("option");
        option.value = year;
        option.textContent = `${year} · ${counts.get(year)} releases`;
        yearSelector.appendChild(option);
      });
    yearSelector.value = "all";
    customYearSelector?.refresh();
  };

  const makeTimelineSvg = (rows, families, colors, theme) => {
    const dated = rows.filter((row) => validDate(row.release_date));
    if (!dated.length) {
      return `<div class="family-date-empty">
        Release dates are still being collected for this company. The release
        cards below remain ordered by model generation.
      </div>`;
    }

    const width = 1120;
    const height = 430;
    const margin = { top: 36, right: 34, bottom: 58, left: 66 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    let minTime = Math.min(...dated.map((row) => validDate(row.release_date).getTime()));
    let maxTime = Math.max(...dated.map((row) => validDate(row.release_date).getTime()));
    if (minTime === maxTime) {
      minTime -= 1000 * 60 * 60 * 24 * 180;
      maxTime += 1000 * 60 * 60 * 24 * 180;
    }
    const scores = dated.map((row) => Number(row.performance));
    const minimumScore = Math.max(0, Math.floor((Math.min(...scores) - 5) / 10) * 10);
    const maximumScore = Math.min(
      100,
      Math.max(minimumScore + 10, Math.ceil((Math.max(...scores) + 5) / 10) * 10),
    );
    const x = (date) =>
      margin.left +
      ((validDate(date).getTime() - minTime) / (maxTime - minTime)) * plotWidth;
    const y = (score) =>
      margin.top +
      (1 - (Number(score) - minimumScore) / (maximumScore - minimumScore)) *
        plotHeight;

    const scoreTicks = [];
    for (let score = minimumScore; score <= maximumScore; score += 10) {
      scoreTicks.push(`
        <line class="family-grid-line" x1="${margin.left}" x2="${width - margin.right}" y1="${y(score)}" y2="${y(score)}"></line>
        <text class="family-axis-label" x="${margin.left - 12}" y="${y(score) + 4}" text-anchor="end">${score}</text>`);
    }

    const startYear = new Date(minTime).getUTCFullYear();
    const endYear = new Date(maxTime).getUTCFullYear();
    const yearTicks = [];
    for (let year = startYear; year <= endYear; year += 1) {
      const date = `${year}-01-01`;
      const dateMs = validDate(date).getTime();
      if (dateMs < minTime || dateMs > maxTime) continue;
      yearTicks.push(`
        <line class="family-year-line" x1="${x(date)}" x2="${x(date)}" y1="${margin.top}" y2="${height - margin.bottom}"></line>
        <text class="family-axis-label family-year-label" x="${x(date)}" y="${height - 22}" text-anchor="middle">${year}</text>`);
    }

    const series = families
      .map((family, familyIndex) => {
        const points = dated
          .filter((row) => row.family === family)
          .sort(
            (left, right) =>
              validDate(left.release_date) - validDate(right.release_date),
          );
        if (!points.length) return "";
        const color = colors[familyIndex % colors.length];
        const path = points
          .map(
            (row, index) =>
              `${index ? "L" : "M"} ${x(row.release_date).toFixed(1)} ${y(row.performance).toFixed(1)}`,
          )
          .join(" ");
        const markers = points
          .map((row) => {
            const change = row.predecessor
              ? `; ${Number(row.improvement_abs) >= 0 ? "+" : ""}${Number(row.improvement_abs).toFixed(1)} vs ${row.predecessor}`
              : "";
            return `<g class="family-point">
              <circle class="family-point-marker" tabindex="0" role="button"
                aria-label="Show ${escapeDisplay(row.name)} release details"
                data-name="${escapeDisplay(row.name)}"
                data-family="${escapeDisplay(cleanFamilyLabel(row.family, activeBrand))}"
                data-date="${escapeDisplay(formatDate(row.release_date))}"
                data-score="${Number(row.performance).toFixed(1)}"
                data-rank="${row.rank == null ? "" : Math.round(row.rank)}"
                data-change="${escapeDisplay(change.replace(/^;\s*/, "") || "First tracked release")}"
                data-variants="${Number(row.variant_count || 1)}"
                data-url="${escapeDisplay(row.model_url || "")}"
                cx="${x(row.release_date)}" cy="${y(row.performance)}" r="7"
                fill="${color}" stroke="${theme.text}" stroke-width="2">
              </circle>
            </g>`;
          })
          .join("");
        return `<path class="family-series-line" d="${path}" stroke="${color}"></path>${markers}`;
      })
      .join("");

    return `<div class="family-svg-wrap">
      <svg class="family-timeline-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Intelligence scores by model release date">
        <text class="family-axis-title" transform="translate(18 ${height / 2}) rotate(-90)" text-anchor="middle">Intelligence score</text>
        ${scoreTicks.join("")}
        ${yearTicks.join("")}
        ${series}
      </svg>
    </div>`;
  };

  const render = (brand) => {
    if (!brand || !brandGroups[brand]) {
      activeBrand = "";
      syncYearOptions([]);
      chartDiv.innerHTML = `
        <div class="chart-empty-state">
          <i class="fas fa-timeline"></i>
          <h3>Choose a model company</h3>
          <p>See releases in chronological order, grouped into recognizable product lines.</p>
        </div>`;
      if (explanation) {
        explanation.textContent =
          "Choose a company to inspect its release-level history.";
      }
      return;
    }

    const theme = chartTheme();
    const families = Object.keys(brandGroups[brand]).sort();
    const allRows = [];
    families.forEach((family, familyIndex) => {
      brandGroups[brand][family].forEach((member) => {
        allRows.push({ ...member, family, familyIndex });
      });
    });
    allRows.sort((left, right) => {
      const leftDate = validDate(left.release_date);
      const rightDate = validDate(right.release_date);
      if (leftDate && rightDate) return leftDate - rightDate;
      if (leftDate) return -1;
      if (rightDate) return 1;
      return left.name.localeCompare(right.name, undefined, { numeric: true });
    });
    if (brand !== activeBrand) {
      activeBrand = brand;
      syncYearOptions(allRows);
    }
    const selectedYear = yearSelector?.value || "all";
    const rows =
      selectedYear === "all"
        ? allRows
        : allRows.filter((row) => {
            const date = validDate(row.release_date);
            return date && String(date.getUTCFullYear()) === selectedYear;
          });
    const visibleFamilies = families.filter((family) =>
      rows.some((row) => row.family === family),
    );

    const datedRows = rows.filter((row) => validDate(row.release_date));
    const firstDate = datedRows[0]?.release_date;
    const lastDate = datedRows[datedRows.length - 1]?.release_date;
    const best = [...rows].sort(
      (left, right) => Number(right.performance) - Number(left.performance),
    )[0];
    const colors = theme.categorical;
    const legend = visibleFamilies
      .map(
        (family) => `<span class="family-legend-item">
          <span class="family-legend-dot" style="--family-color:${colors[families.indexOf(family) % colors.length]}"></span>
          ${escapeDisplay(cleanFamilyLabel(family, brand))}
        </span>`,
      )
      .join("");

    const grouped = new Map();
    rows.forEach((row) => {
      const date = validDate(row.release_date);
      const year = date ? String(date.getUTCFullYear()) : "Date pending";
      if (!grouped.has(year)) grouped.set(year, []);
      grouped.get(year).push(row);
    });
    const yearGroups = Array.from(grouped.entries())
      .map(([year, members]) => {
        const cards = members
          .map((row) => {
            const color = colors[row.familyIndex % colors.length];
            const change = row.predecessor
              ? `${Number(row.improvement_abs) >= 0 ? "+" : ""}${Number(row.improvement_abs).toFixed(1)} vs previous ${escapeDisplay(cleanFamilyLabel(row.family, brand))}`
              : `First tracked ${escapeDisplay(cleanFamilyLabel(row.family, brand))} release`;
            const variants =
              row.variant_count > 1
                ? `${row.variant_count} settings collapsed`
                : "Single release";
            const sourceLink =
              row.model_url && /^https?:\/\//.test(row.model_url)
                ? `<a class="family-release-link" href="${escapeDisplay(row.model_url)}" target="_blank" rel="noopener" aria-label="Open model record"><i class="fas fa-arrow-up-right-from-square"></i></a>`
                : "";
            return `<article class="family-release-card" style="--family-color:${color}">
              <div class="family-release-topline">
                <span class="family-release-date">${formatDate(row.release_date)}</span>
                ${sourceLink}
              </div>
              <span class="family-release-family">${escapeDisplay(cleanFamilyLabel(row.family, brand))}</span>
              <h4>${escapeDisplay(row.name)}</h4>
              <div class="family-release-score">
                <strong>${Number(row.performance).toFixed(1)}</strong>
                <span>Intelligence</span>
              </div>
              <p>${change}</p>
              <small>${variants}${row.rank != null ? ` · Global rank #${Math.round(row.rank)}` : ""}</small>
            </article>`;
          })
          .join("");
        return `<section class="family-year-group">
          <div class="family-year-heading"><span>${escapeDisplay(year)}</span></div>
          <div class="family-release-grid">${cards}</div>
        </section>`;
      })
      .join("");

    chartDiv.innerHTML = `
      <div class="family-progress-header">
        <div>
          <span class="family-kicker">COMPANY RELEASE HISTORY</span>
          <h3>${escapeDisplay(brand)} model progression</h3>
          <p>Each point is a distinct release; effort and fallback settings are collapsed.</p>
        </div>
        <div class="family-summary-grid">
          <div><span>Release span</span><strong>${firstDate && lastDate ? `${formatDate(firstDate, false)} → ${formatDate(lastDate, false)}` : "Collecting dates"}</strong></div>
          <div><span>Best score</span><strong>${best ? Number(best.performance).toFixed(1) : "N/A"}</strong></div>
          <div><span>Product lines</span><strong>${visibleFamilies.length}</strong></div>
        </div>
      </div>
      <div class="family-chart-panel">
        <div class="family-chart-title-row">
          <div><h4>${selectedYear === "all" ? "Intelligence growth by release date" : `Intelligence growth in ${escapeDisplay(selectedYear)}`}</h4><p>Move over a point for the full release details.</p></div>
          <div class="family-legend">${legend}</div>
        </div>
        ${makeTimelineSvg(rows, families, colors, theme)}
        <aside class="family-point-details" id="family-point-details" hidden aria-live="polite"></aside>
      </div>
      <div class="family-year-timeline">${yearGroups}</div>`;

    const pointDetails = chartDiv.querySelector("#family-point-details");
    let pinnedPoint = null;
    const hidePointDetails = () => {
      if (!pointDetails || pinnedPoint) return;
      pointDetails.hidden = true;
    };
    const positionPointDetails = (marker, pointerEvent = null) => {
      if (!pointDetails || !marker) return;
      const panel = pointDetails.offsetParent;
      if (!panel) return;
      const panelRect = panel.getBoundingClientRect();
      const markerRect = marker.getBoundingClientRect();
      const hasPointer =
        pointerEvent &&
        Number.isFinite(pointerEvent.clientX) &&
        Number.isFinite(pointerEvent.clientY);
      const anchorX = hasPointer
        ? pointerEvent.clientX
        : markerRect.left + markerRect.width / 2;
      const anchorY = hasPointer
        ? pointerEvent.clientY
        : markerRect.top + markerRect.height / 2;
      const gap = 18;
      const edge = 12;

      pointDetails.style.right = "auto";
      pointDetails.style.left = "0px";
      pointDetails.style.top = "0px";

      const cardWidth = pointDetails.offsetWidth;
      const cardHeight = pointDetails.offsetHeight;
      const localX = anchorX - panelRect.left;
      const localY = anchorY - panelRect.top;
      let left = localX + gap;
      if (left + cardWidth > panelRect.width - edge) {
        left = localX - cardWidth - gap;
      }
      let top = localY - Math.min(42, cardHeight * 0.22);
      left = Math.max(edge, Math.min(left, panelRect.width - cardWidth - edge));
      top = Math.max(edge, Math.min(top, panelRect.height - cardHeight - edge));

      pointDetails.style.left = `${Math.round(left)}px`;
      pointDetails.style.top = `${Math.round(top)}px`;
    };
    const showPointDetails = (marker, pin = false, pointerEvent = null) => {
      if (!pointDetails || !marker) return;
      if (pin) pinnedPoint = marker;
      const sourceLink =
        marker.dataset.url && /^https?:\/\//.test(marker.dataset.url)
          ? `<a href="${escapeDisplay(marker.dataset.url)}" target="_blank" rel="noopener">Open model record <i class="fas fa-arrow-up-right-from-square"></i></a>`
          : "";
      pointDetails.innerHTML = `
        <button class="family-point-close" type="button" aria-label="Close release details"><i class="fas fa-times"></i></button>
        <span>${escapeDisplay(marker.dataset.family)}</span>
        <h4>${escapeDisplay(marker.dataset.name)}</h4>
        <dl>
          <div><dt>Release</dt><dd>${escapeDisplay(marker.dataset.date)}</dd></div>
          <div><dt>Intelligence</dt><dd>${escapeDisplay(marker.dataset.score)}</dd></div>
          <div><dt>Global rank</dt><dd>${marker.dataset.rank ? `#${escapeDisplay(marker.dataset.rank)}` : "Unavailable"}</dd></div>
          <div><dt>Change</dt><dd>${escapeDisplay(marker.dataset.change)}</dd></div>
          <div><dt>Configurations</dt><dd>${escapeDisplay(marker.dataset.variants)}</dd></div>
        </dl>
        ${sourceLink}`;
      pointDetails.hidden = false;
      pointDetails.classList.toggle("is-pinned", Boolean(pinnedPoint));
      positionPointDetails(marker, pointerEvent);
      pointDetails.querySelector(".family-point-close")?.addEventListener(
        "click",
        () => {
          pinnedPoint = null;
          pointDetails.classList.remove("is-pinned");
          pointDetails.hidden = true;
        },
      );
    };
    chartDiv.querySelectorAll(".family-point-marker").forEach((marker) => {
      marker.addEventListener("pointerenter", (event) => {
        if (!pinnedPoint) showPointDetails(marker, false, event);
      });
      marker.addEventListener("pointerleave", hidePointDetails);
      marker.addEventListener("focus", () => showPointDetails(marker));
      marker.addEventListener("blur", hidePointDetails);
      marker.addEventListener("click", (event) => {
        event.stopPropagation();
        showPointDetails(marker, true, event);
      });
      marker.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          showPointDetails(marker, true);
        }
      });
    });

    if (explanation) {
      const scope =
        selectedYear === "all" ? "across all tracked years" : `during ${selectedYear}`;
      explanation.textContent = `${brand} has ${rows.length} distinct ${rows.length === 1 ? "release" : "releases"} across ${visibleFamilies.length} product ${visibleFamilies.length === 1 ? "line" : "lines"} ${scope}. Dates come from the model records; settings of the same release are collapsed.`;
    }
  };

  familyRenderRef = render;
  selector.addEventListener("change", (event) => {
    activeBrand = "";
    render(event.target.value);
  });
  yearSelector?.addEventListener("change", () => render(selector.value));
  const initialBrand = brands.includes("Claude") ? "Claude" : brands[0] || "";
  selector.value = initialBrand;
  customSelector?.refresh();
  render(initialBrand);
}
