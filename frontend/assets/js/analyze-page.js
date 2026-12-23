/**
 * Controller for pages/analyze-code.html.
 *
 * Wires the language selector, the paste/upload tabs, and the Analyze button
 * to the real backend. Nothing on this page renders a finding that did not
 * come from an API response.
 */

import { analyze, analyzeFile, getSupportedLanguages, getHealth, ApiError } from "./api.js";
import { renderResult, renderStatus } from "./render.js";
import { confirmAction } from "./components.js";

const $ = (id) => document.getElementById(id);

const state = {
  mode: "paste", // "paste" | "upload"
  file: null,
  busy: false,
  pasteLanguage: "auto",
  languages: [],
  hasResults: false,
};

function setStatusLine(text, tone = "neutral") {
  const line = $("cs-status-line");
  if (!line) return;

  line.textContent = text;
  line.className =
    "font-body-md " +
    (tone === "error"
      ? "text-error"
      : tone === "success"
        ? "text-primary-container"
        : "text-on-surface-variant");
}

function setBusy(busy) {
  state.busy = busy;
  document.querySelectorAll(".workspace input, .workspace select, .workspace button").forEach(control => {
    if (busy) {
      control.dataset.wasDisabled = String(control.disabled);
      control.disabled = true;
    } else {
      control.disabled = control.dataset.wasDisabled === "true";
    }
  });
  $("cs-code-editor").readOnly = busy;
  const button = $("cs-analyze-button");
  if (!button) return;

  button.disabled = busy;
  button.classList.toggle("opacity-50", busy);
  button.classList.toggle("cursor-not-allowed", busy);

  const label = $("cs-analyze-label");
  if (label) label.textContent = busy ? "Analyzing…" : "Analyze code";
}

/** Populate the language selector from the backend, never from a static list. */
async function loadLanguages() {
  const select = $("cs-language");
  if (!select) return;

  try {
    const data = await getSupportedLanguages();

    select.replaceChildren();

    data.languages.forEach((language) => {
      const option = document.createElement("option");
      option.value = language.id;
      option.textContent = language.parser_available
        ? language.label
        : `${language.label} (parser unavailable)`;
      option.disabled = !language.parser_available;
      select.appendChild(option);
    });

    const available = data.languages.filter(l => l.parser_available);
    state.languages = data.languages;
    select.prepend(new Option("Auto-detect", "auto"));
    select.value = "auto";
    $("cs-example").disabled = !available.some(l => l.id === "cpp");
    $("cs-file-input").accept = available.flatMap(l => l.extensions).join(",");
    switchMode(state.mode);
  } catch (error) {
    select.replaceChildren();
    const option = document.createElement("option");
    option.textContent = "Backend unavailable";
    option.value = "";
    select.appendChild(option);
    select.disabled = true;

    setStatusLine(
      error instanceof ApiError ? error.message : "Backend unavailable",
      "error",
    );

    renderStatus($("cs-results"), {
      icon: "cloud_off",
      title: "Backend unavailable",
      message:
        error instanceof ApiError
          ? error.message
          : "Could not load supported languages.",
      tone: "error",
    });
  }
}

function readEditorCode() {
  return $("cs-code-editor").value;
}

function updateLines() {
  const editor = $("cs-code-editor");
  const gutter = $("line-numbers");
  const count = editor.value.split("\n").length;
  if (gutter.dataset.lines !== String(count)) {
    gutter.textContent = count <= 10000 ? Array.from({ length: count }, (_, i) => i + 1).join("\n") : "";
    gutter.dataset.lines = String(count);
  }
  gutter.scrollTop = editor.scrollTop;
}

function invalidate() {
  if (!state.hasResults) return;
  state.hasResults = false;
  renderStatus($("cs-results"), { title: "Source changed", message: "Analyze again to refresh the findings." });
  setStatusLine("Ready for a new analysis");
}

function updateEditor() {
  invalidate();
  const select = $("cs-language");
  const label = select.selectedOptions[0]?.textContent || "";
  const upload = state.mode === "upload";
  const file = upload ? state.file?.name : $("cs-filename").value.trim();
  const automatic = !select.value || select.value === "auto";
  const language = state.languages.find(l => automatic
    ? file && l.extensions.some(ext => file.toLowerCase().endsWith(ext))
    : l.id === select.value);
  $("cs-editor-title").textContent = `${file || "Snippet"} · ${language?.label || label}`;
  const note = $("cs-language-note");
  if (language) {
    note.textContent = language.parser_available
      ? `${language.label} · ${language.capabilities?.limitation || "Static analysis"}`
      : `The ${language.label} parser is unavailable on this server.`;
  } else {
    note.textContent = upload
      ? "Choose a registered file extension or select the language manually."
      : "Auto-detection checks the filename first, then the code. Select a language for ambiguous snippets.";
  }
}

function switchMode(mode) {
  const select = $("cs-language");
  if (state.mode === "paste" && select.value) state.pasteLanguage = select.value;
  state.mode = mode;

  const upload = mode === "upload";
  $("cs-tab-paste").setAttribute("aria-pressed", String(!upload));
  $("cs-tab-upload").setAttribute("aria-pressed", String(upload));
  if (state.languages.length) {
    select.options[0].value = upload ? "" : "auto";
    select.options[0].textContent = upload ? "Detect from file" : "Auto-detect";
  }
  select.value = upload ? "" : state.pasteLanguage;
  $("cs-file-row").hidden = !upload;
  $("cs-editor-panel").hidden = upload;
  $("cs-filename-row").hidden = upload;
  updateEditor();

  setStatusLine(
    mode === "upload"
      ? state.file
        ? `Selected ${state.file.name}`
        : "Choose a source file to analyze"
      : "Ready · Ctrl / ⌘ + Enter to analyze",
  );
}

async function runAnalysis() {
  if (state.busy) return;

  const results = $("cs-results");
  const language = $("cs-language")?.value || "";

  // ---- validate before spending a request --------------------------------
  if (state.mode === "upload") {
    if (!state.file) {
      renderStatus(results, {
        icon: "upload_file",
        title: "No file selected",
        message: "Choose a source file, then run the analysis.",
        tone: "error",
      });
      return;
    }
  } else {
    const code = readEditorCode();

    if (!code.trim()) {
      renderStatus(results, {
        icon: "edit_note",
        title: "No code to analyze",
        message: "Paste or type some source code into the editor first.",
        tone: "error",
      });
      return;
    }

    if (!language) {
      renderStatus(results, {
        icon: "help",
        title: "No language selected",
        message: "Pick a language the backend supports.",
        tone: "error",
      });
      return;
    }
  }

  setBusy(true);
  setStatusLine("Analyzing...");
  renderStatus(results, {
    icon: "progress_activity",
    title: "Analyzing source code",
    message: "Running parser, rule engine and taint analysis.",
  });

  const started = performance.now();

  try {
    const payload =
      state.mode === "upload"
        ? await analyzeFile({ file: state.file, language: language || null })
        : await analyze({
            code: readEditorCode(),
            language,
            filename: $("cs-filename").value.trim() || null,
          });

    const elapsed = Math.round(performance.now() - started);

    renderResult(results, payload);
    state.hasResults = true;

    const count = (payload.vulnerabilities || []).length;
    const detected = state.languages.find(item => item.id === payload.language);
    setStatusLine(
      `${detected?.label || payload.language} · ${count} static finding${count === 1 ? "" : "s"} in ${elapsed} ms` +
      (payload.stored === false ? " · Not saved to history" : ""),
      count || payload.ml_prediction?.flagged ? "neutral" : "success",
    );

    try {
      sessionStorage.removeItem("codesentinel.lastResult");
      sessionStorage.setItem("codesentinel.lastResult", JSON.stringify(payload));
    } catch {
      /* Non-fatal: the details page just will not have a cached result. */
    }
  } catch (error) {
    const isApi = error instanceof ApiError;

    renderStatus(results, {
      icon:
        isApi && error.kind === "offline"
          ? "cloud_off"
          : isApi && error.kind === "timeout"
            ? "timer_off"
            : "error",
      title:
        isApi && error.kind === "offline"
          ? "Backend unavailable"
          : isApi && error.kind === "timeout"
            ? "Analysis timed out"
            : "Analysis failed",
      message: isApi ? error.message : String(error),
      tone: "error",
    });

    setStatusLine("Analysis failed", "error");
  } finally {
    setBusy(false);
  }
}

function init() {
  const results = $("cs-results");

  if (results) {
    renderStatus(results, {
      icon: "policy",
      title: "No analysis run yet",
      message:
        "Paste code or upload a file, then press Analyze Code. " +
          "Static checks can miss vulnerabilities. Model scores prioritize whole functions for review.",
    });
  }

  $("cs-analyze-button")?.addEventListener("click", runAnalysis);
  const editor = $("cs-code-editor");
  editor.addEventListener("input", () => { updateLines(); invalidate(); });
  editor.addEventListener("scroll", () => { $("line-numbers").scrollTop = editor.scrollTop; });
  editor.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      $("cs-analyze-button").click();
    }
  });
  $("cs-language").addEventListener("change", updateEditor);
  $("cs-filename").addEventListener("input", updateEditor);
  $("cs-example").addEventListener("click", async () => {
    if (editor.value && !await confirmAction("Replace source?", "The example will replace your current code.", "Replace")) return;
    $("cs-language").value = "cpp";
    $("cs-filename").value = "main.cpp";
    editor.value = "#include <cstring>\nvoid process(char* input) {\n    char buffer[64];\n    strcpy(buffer, input);\n}";
    updateLines();
    updateEditor();
    editor.focus();
  });
  $("cs-clear").addEventListener("click", () => {
    editor.value = "";
    updateLines();
    invalidate();
    $("cs-code-editor").focus();
    setStatusLine("Editor cleared");
  });
  $("cs-copy").addEventListener("click", async () => {
    const code = readEditorCode();
    if (!code) return setStatusLine("The editor is empty");
    try {
      await navigator.clipboard.writeText(code);
      setStatusLine("Code copied");
    } catch {
      $("cs-code-editor").select();
      setStatusLine("Clipboard unavailable. Use your keyboard to copy the selection.");
    }
  });
  $("cs-tab-paste")?.addEventListener("click", () => switchMode("paste"));
  $("cs-tab-upload")?.addEventListener("click", () => switchMode("upload"));

  const drop = $("cs-file-row");
  drop.addEventListener("dragover", event => {
    event.preventDefault();
    if (!state.busy) drop.classList.add("dragging");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  drop.addEventListener("drop", event => {
    event.preventDefault();
    drop.classList.remove("dragging");
    if (state.busy) return;
    const input = $("cs-file-input");
    if (event.dataTransfer.files.length !== 1) {
      input.value = "";
      state.file = null;
      updateEditor();
      return setStatusLine("Drop one source file at a time.", "error");
    }
    input.files = event.dataTransfer.files;
    input.dispatchEvent(new Event("change"));
  });
  $("cs-file-input")?.addEventListener("change", (event) => {
    state.file = event.target.files?.[0] || null;
    updateEditor();
    setStatusLine(state.file ? `Selected ${state.file.name}` : "No file selected");
  });

  loadLanguages();

  // Surface backend availability immediately rather than at first click.
  getHealth().catch(() => {
    setStatusLine("Backend unavailable — start the API on port 8000", "error");
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
