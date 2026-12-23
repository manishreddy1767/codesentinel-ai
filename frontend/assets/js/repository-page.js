/**
 * Controller for pages/repository-analysis.html.
 *
 * Uploads a ZIP archive to POST /analyze/repository and renders the
 * aggregated result: per-file table, skipped-member counts and every finding
 * tagged with its file. The archive is analyzed in memory on the backend and
 * never executed.
 */

import { analyzeRepository, reportAction } from "./api.js";
import { actionButton, el, renderResult, renderStatus } from "./render.js";

const MAX_ARCHIVE_BYTES = 20_000_000; // mirrors backend settings.max_archive_bytes

function init() {
  const form = document.getElementById("cs-repo-form");
  const input = document.getElementById("cs-repo-file");
  const button = document.getElementById("cs-repo-submit");
  const container = document.getElementById("cs-results");
  if (!form || !input || !container) return;

  renderStatus(container, {
    icon: "folder_zip",
    title: "Upload a repository archive",
    message:
      "Choose a .zip of your source tree. Every C, C++, Python, JavaScript, Java, TypeScript, Go, Rust, C#, PHP, Ruby, Kotlin and Swift file is analyzed; " +
      "vendored directories such as node_modules are skipped.",
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = input.files && input.files[0];

    if (!file) {
      renderStatus(container, { icon: "error", title: "No archive selected", message: "Choose a .zip file first.", tone: "error" });
      return;
    }
    if (!file.name.toLowerCase().endsWith(".zip")) {
      renderStatus(container, { icon: "error", title: "Not a ZIP archive", message: "Only .zip archives are supported.", tone: "error" });
      return;
    }
    if (file.size > MAX_ARCHIVE_BYTES) {
      renderStatus(container, {
        icon: "error",
        title: "Archive too large",
        message: `The limit is ${MAX_ARCHIVE_BYTES / 1_000_000} MB.`,
        tone: "error",
      });
      return;
    }

    button.disabled = true;
    renderStatus(container, {
      icon: "progress_activity",
      title: `Analyzing ${file.name}…`,
      message: "Large repositories can take a minute.",
    });

    try {
      const result = await analyzeRepository({ file });
      try {
        sessionStorage.removeItem("codesentinel.lastResult");
        sessionStorage.setItem("codesentinel.lastResult", JSON.stringify(result));
      } catch {
        /* Quota or private mode: the result is still rendered below. */
      }
      renderResult(container, result);

      if (result.stored) {
        const links = el("div", "flex justify-end mb-3");
        links.appendChild(actionButton("Download report", "download", { onClick: reportAction(result.analysis_id) }));
        container.insertBefore(links, container.firstChild);
      }
    } catch (error) {
      renderStatus(container, {
        icon: error.kind === "offline" ? "cloud_off" : "error",
        title: error.kind === "offline" ? "Backend unreachable" : "Analysis failed",
        message: error.message,
        tone: "error",
      });
    } finally {
      button.disabled = false;
    }
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
