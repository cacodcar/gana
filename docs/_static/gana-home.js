// The exported figure owns the interaction. Only size it and style its controls.
(() => {
  const container = document.querySelector(".g-map");
  const frame = document.createElement("iframe");
  frame.title = "Interactive transportation region map";
  frame.src = container.dataset.map;
  frame.hidden = true;
  frame.addEventListener("load", () => {
    const doc = frame.contentDocument;
    if (!doc?.querySelector(".map output")?.textContent) return;
    const sheet = doc.createElement("link");
    sheet.rel = "stylesheet";
    sheet.href = new URL(container.dataset.style, document.baseURI);
    sheet.onload = () => {
      // The reader can override the system color scheme in Sphinx.
      const theme = () => {
        const style = getComputedStyle(frame);
        const root = doc.documentElement.style;
        root.colorScheme = style.colorScheme;
        for (const name of ["--ink", "--object-red", "--wash", "--plot-filter"]) {
          root.setProperty(name, style.getPropertyValue(name));
        }
      };
      theme();
      new MutationObserver(theme).observe(document.documentElement, {
        attributes: true, attributeFilter: ["data-theme"]
      });
      const main = doc.querySelector("main");
      const fit = () => { frame.height = Math.ceil(main.getBoundingClientRect().height); };
      frame.hidden = false;
      fit();
      new ResizeObserver(fit).observe(main);
    };
    doc.head.append(sheet);
  });
  container.append(frame);

  if (!navigator.clipboard) return;
  for (const button of document.querySelectorAll("[data-copy]")) {
    button.hidden = false;
    const label = button.getAttribute("aria-label");
    button.addEventListener("click", async () => {
      const source = document.getElementById(button.dataset.copy);
      try {
        await navigator.clipboard.writeText(source.textContent);
        button.setAttribute("aria-label", "Copied");
        button.classList.add("copied");
        setTimeout(() => {
          button.setAttribute("aria-label", label);
          button.classList.remove("copied");
        }, 1600);
      } catch {
        window.getSelection().selectAllChildren(source);
      }
    });
  }
})();
