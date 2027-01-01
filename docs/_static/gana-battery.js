// Preview a formulation without discarding the last committed selection.
(() => {
  const example = document.querySelector(".battery");
  const controls = example.querySelector(".battery-controls");
  const buttons = [...controls.querySelectorAll("button")];
  const selectedGuides = example.querySelectorAll(".battery-result");
  const programs = example.querySelectorAll(".battery-example");
  const toggles = example.querySelectorAll(".battery-toggle");
  const previewGuides = example.querySelectorAll(".battery-preview-guide");
  const status = example.querySelector('[role="status"]');
  const compact = matchMedia("(max-width: 820px)");
  let selected = 0;
  let shown = 0;
  let timer;

  function expand(index, open) {
    const toggle = toggles[index];
    const output = document.getElementById(toggle.getAttribute("aria-controls"));
    toggle.setAttribute("aria-expanded", String(open));
    toggle.lastElementChild.textContent = open ? "Hide output and equations" : "Show output and equations";
    output.hidden = !open;
    if (open && window.MathJax?.typesetPromise) {
      // Keep the MathML fallback if the external renderer is unavailable.
      window.MathJax.typesetPromise([output]).catch(() => {});
    }
  }

  function show(index, pointer = false) {
    // The explanation travels with its code. Keep the selected guide
    // available while previewing another feature with the mouse.
    const guide = pointer ? selected : index;
    clearTimeout(timer);
    shown = index;
    buttons.forEach((button, i) => {
      button.tabIndex = i === index ? 0 : -1;
      button.classList.toggle("preview", i === index && i !== selected);
      button.setAttribute("aria-pressed", i === selected);
      selectedGuides[i].hidden = i !== guide;
      previewGuides[i].hidden = i !== index || index === guide;
      programs[i].hidden = i !== index;
    });
    if (shown !== selected) document.addEventListener("keydown", dismiss);
    else document.removeEventListener("keydown", dismiss);
  }

  function commit(index) {
    if (selected !== index) expand(selected, false);
    selected = index;
    show(index);
    status.textContent = buttons[index].textContent + " selected";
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
      if (selectedGuides[shown].contains(document.activeElement) ||
          programs[shown].contains(document.activeElement)) return;
      timer = setTimeout(() => show(index, true), 140);
    });
    button.addEventListener("pointerleave", () => clearTimeout(timer));
    button.addEventListener("focus", () => {
      if (button.matches(":focus-visible")) show(index);
    });
    button.addEventListener("click", () => commit(index));
    toggles[index].addEventListener("click", () => {
      commit(index);
      expand(index, toggles[index].getAttribute("aria-expanded") === "false");
    });
    expand(index, false);
    button.hidden = toggles[index].hidden = false;
  });

  controls.addEventListener("keydown", event => {
    const index = buttons.indexOf(event.target);
    if (index < 0 || !event.key.startsWith("Arrow")) return;
    // Follow the rendered rows, including the single column at high zoom.
    const columns = buttons.filter(button => button.offsetTop === buttons[0].offsetTop).length;
    const step = { ArrowUp: -columns, ArrowDown: columns, ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    show((index + step + buttons.length) % buttons.length);
    buttons[shown].focus();
  });

  example.addEventListener("pointerleave", event => {
    clearTimeout(timer);
    if (event.pointerType === "mouse" && !example.querySelector(":focus-visible")) show(selected);
  });
  example.addEventListener("focusout", event => {
    if (!example.contains(event.relatedTarget)) show(selected);
  });
  example.querySelector(".battery-guides").hidden = true;
})();
