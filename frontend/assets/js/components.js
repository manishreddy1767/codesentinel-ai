export function icon(path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "glyph");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const stroke = document.createElementNS(svg.namespaceURI, "path");
  stroke.setAttribute("d", path);
  svg.append(stroke);
  return svg;
}


export function confirmAction(title, message, action) {
  return new Promise(resolve => {
    const dialog = document.createElement("dialog");
    dialog.setAttribute("aria-labelledby", "dialog-heading");
    dialog.setAttribute("aria-describedby", "dialog-message");
    const heading = document.createElement("h2");
    heading.id = "dialog-heading";
    heading.textContent = title;
    const copy = document.createElement("p");
    copy.id = "dialog-message";
    copy.textContent = message;
    const form = document.createElement("form");
    form.method = "dialog";
    form.className = "toolbar justify-end";
    for (const [label, value] of [["Cancel", "cancel"], [action, "confirm"]]) {
      const button = document.createElement("button");
      button.value = value;
      button.textContent = label;
      if (value === "cancel") button.autofocus = true;
      else button.className = "destructive";
      form.append(button);
    }
    dialog.append(heading, copy, form);
    document.body.append(dialog);
    dialog.addEventListener("close", () => {
      dialog.remove();
      resolve(dialog.returnValue === "confirm");
    }, { once: true });
    dialog.showModal();
  });
}

let notification;
let dismissal;
export function notify(message, error = false) {
  clearTimeout(dismissal);
  notification?.remove();
  const box = document.createElement("div");
  notification = box;
  box.className = error ? "notice failure" : "notice";
  const text = document.createElement("span");
  text.setAttribute("role", error ? "alert" : "status");
  const close = document.createElement("button");
  close.textContent = "Dismiss";
  close.onclick = () => box.remove();
  box.append(text, close);
  document.body.append(box);
  text.textContent = message;
  if (!error) dismissal = setTimeout(() => box.remove(), 5000);
}

// The help text is also available by keyboard without requiring hover.
export function help(label, description, id) {
  const wrapper = document.createElement("span");
  wrapper.className = "help";
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "?";
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-describedby", id);
  const tip = document.createElement("span");
  tip.id = id;
  tip.setAttribute("role", "tooltip");
  tip.textContent = description;
  const display = visible => wrapper.classList.toggle("visible", visible);
  button.addEventListener("focus", () => display(true));
  button.addEventListener("click", () => display(true));
  button.addEventListener("blur", () => display(false));
  button.addEventListener("keydown", event => {
    if (event.key === "Escape") display(false);
  });
  wrapper.addEventListener("mouseenter", () => display(true));
  wrapper.addEventListener("mouseleave", () => {
    if (document.activeElement !== button) display(false);
  });
  wrapper.append(button, tip);
  return wrapper;
}
