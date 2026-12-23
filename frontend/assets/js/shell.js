import { icon } from "./components.js";

// Local navigation shared by every scanner page.
const sections = [
  ["Dashboard", "dashboard", "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"],
  ["Analyze code", "analyze-code", "m7 6-5 6 5 6m10-12 5 6-5 6M14 3l-4 18"],
  ["Repository", "repository-analysis", "M3 5h7l2 3h9v12H3z M3 11h18"],
  ["History", "history", "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l4 2"],
  ["Vulnerabilities", "vulnerability-details", "M12 3 2 21h20L12 3Zm0 7v5m0 2v.5"],
  ["Reports", "reports", "M5 3h10l4 4v14H5z M9 17v-4m3 4V8m3 9v-6"],
  ["Settings", "settings", "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 4h4v4H7zm6 6h4v4h-4zm-6 6h4v4H7z"],
];

const mark = new URL("../2eda700e-fe8b-47e8-b565-3489647a6bcb.png", import.meta.url);

export function brandLink() {
  const link = document.createElement("a");
  link.className = "brand";
  link.href = "../index.html";
  const image = new Image(44, 44);
  image.alt = "";
  image.src = mark.href;
  const wordmark = document.createElement("span");
  wordmark.textContent = "CodeSentinel";
  const suffix = document.createElement("b");
  suffix.textContent = "AI";
  link.append(image, wordmark, suffix);
  return link;
}

function navigation() {
  const nav = document.createElement("nav");
  nav.id = "navigation";
  nav.setAttribute("aria-label", "Main navigation");
  const current = location.pathname.split("/").pop();
  for (const [label, page, path] of sections) {
    const link = document.createElement("a");
    link.href = page + ".html";
    link.append(icon(path), label);
    if (current === page + ".html") link.setAttribute("aria-current", "page");
    nav.append(link);
  }
  return nav;
}

const rail = document.querySelector(".rail");
const nav = navigation();
const toggle = document.createElement("button");
toggle.id = "menu";
toggle.setAttribute("aria-controls", nav.id);
toggle.setAttribute("aria-expanded", "false");
toggle.append(icon("M3 5h18M3 12h18M3 19h18"), "Menu");
rail.append(brandLink(), toggle, nav);
function setMenu(open) {
  toggle.setAttribute("aria-expanded", String(open));
  nav.classList.toggle("open", open);
}
toggle.addEventListener("click", () => setMenu(!nav.classList.contains("open")));
window.matchMedia("(max-width: 900px)").addEventListener("change", event => {
  if (!event.matches) setMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && nav.classList.contains("open")) {
    setMenu(false);
    toggle.focus();
  }
});
for (const type of ["click", "focusin"]) {
  document.addEventListener(type, event => {
    if (nav.classList.contains("open") && !rail.contains(event.target)) setMenu(false);
  });
}
