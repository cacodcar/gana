// A preview belongs to the whole example, including the tutorial links.
(() => {
  const example = document.querySelector(".g-intro .battery");
  if (!example) return;
  const controls = example.querySelector(".battery-controls");
  const buttons = [...controls.querySelectorAll("button")];
  const results = example.querySelectorAll(".battery-result");
  const programs = example.querySelectorAll("pre");
  const status = example.querySelector('[role="status"]');
  const compact = matchMedia("(max-width: 820px)");
  let selected = 0;
  let shown = 0;
  let timer;

  function show(index) {
    clearTimeout(timer);
    shown = index;
    buttons.forEach((button, i) => {
      button.tabIndex = i === index ? 0 : -1;
      button.classList.toggle("preview", i === index && i !== selected);
      button.setAttribute("aria-pressed", i === selected);
      results[i].hidden = programs[i].hidden = i !== index;
    });
    // Escape also dismisses mouse previews when the pointer has no focus.
    if (shown !== selected) document.addEventListener("keydown", dismiss);
    else document.removeEventListener("keydown", dismiss);
  }

  function dismiss(event) {
    if (event.key !== "Escape") return;
    const inside = example.contains(document.activeElement);
    show(selected);
    if (inside) buttons[selected].focus();
  }

  buttons.forEach((button, index) => {
    button.addEventListener("pointerenter", event => {
      if (event.pointerType !== "mouse" || compact.matches) return;
      if (results[shown].contains(document.activeElement)) return;
      timer = setTimeout(() => show(index), 140);
    });
    button.addEventListener("pointerleave", () => clearTimeout(timer));
    button.addEventListener("focus", () => {
      if (button.matches(":focus-visible")) show(index);
    });
    button.addEventListener("click", () => {
      selected = index;
      show(index);
      const label = button.querySelector(".battery-long").textContent;
      status.textContent = label + ". " + results[index].querySelector("strong").textContent;
    });
  });

  controls.addEventListener("keydown", event => {
    const row = compact.matches ? 3 : 1;
    const step = { ArrowUp: -row, ArrowDown: row, ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const index = (buttons.indexOf(event.target) + step + buttons.length) % buttons.length;
    show(index);
    buttons[index].focus();
  });

  example.addEventListener("pointerleave", event => {
    clearTimeout(timer);
    if (event.pointerType === "mouse" && !example.querySelector(":focus-visible")) {
      show(selected);
    }
  });
  example.addEventListener("focusout", event => {
    if (!example.contains(event.relatedTarget)) show(selected);
  });
  example.querySelector(".battery-guides").hidden = true;
  controls.hidden = false;
})();
