// Each document owns its figures, selection and pinned reference.
(() => {
  "use strict";
  const data = JSON.parse(document.querySelector('script[type="application/json"]').textContent);
  const {cases} = data;
  const figures = Array.from(document.querySelectorAll("figure"));
  const header = document.querySelector("header");
  const section = document.querySelector("section");
  const positions = new Map();
  const selector = document.createElement("select");
  let pin = data.compare && cases.length > 1 ? 0 : null;
  let current = pin === null ? 0 : 1;
  let full = false;

  function add(parent, tag, label) {
    const node = document.createElement(tag);
    if (label !== undefined) node.textContent = label;
    parent.append(node);
    return node;
  }

  function button(parent, label, click) {
    const control = add(parent, "button", label);
    control.onclick = click;
    return control;
  }

  function select(index) {
    if (pin === index) pin = current;
    current = index;
    render();
  }

  function selectedIndex(menu, previous) {
    // A cleared menu reports -1, which at() would read as the last entry.
    return menu.selectedIndex === -1 ? previous : menu.selectedIndex;
  }

  if (cases.length > 1) {
    add(header, "label", data.selector).append(selector);
    cases.forEach(({name}, i) => selector.add(new Option(name, i)));
    selector.onchange = () => select(selectedIndex(selector, current));
    if (data.compare) {
      const toggle = button(header, "Compare", () => {
        if (pin === null) {
          pin = current;
          current = (pin + 1) % cases.length;
        } else {
          pin = null;
        }
        render();
      });
      toggle.className = "compare";
      const swap = button(header, "Swap reference", () => select(pin));
      swap.className = "swap";
    }
  }
  const precision = button(header, "Full precision", () => {
    full = !full;
    precision.textContent = full ? "Round values" : "Full precision";
    render();
  });
  precision.className = "precision";

  function format(value, delta = false) {
    if (value === null) return "Missing";
    const text = full ? String(value) : value.toLocaleString("en-US", {
      maximumFractionDigits: 3, minimumFractionDigits: 3, useGrouping: false
    });
    if (Number(text) === 0) return full ? "0" : "0.000";
    return delta && value > 0 ? "+" + text : text.replace(/^-/, "−");
  }

  function active() {
    return pin === null ? [current] : [pin, current];
  }

  // Only unique, explicitly matched quantities can be subtracted.
  function pairs(rows) {
    const first = rows.filter(r => r.case === pin);
    const second = rows.filter(r => r.case === current);
    const index = new Map();
    for (const r of second) index.set(r.key, index.has(r.key) ? null : r);
    const used = new Set();
    const result = first.map(r => {
      const match = r.key !== null && index.get(r.key);
      if (!match || first.filter(s => s.key === r.key).length !== 1) return [r, null];
      used.add(match);
      return [r, match];
    });
    for (const r of second) if (!used.has(r)) result.push([null, r]);
    return result;
  }

  function readout(parent, rows, i) {
    parent.replaceChildren();
    const both = pin !== null && rows.some(r => r.case !== rows[0].case);
    const entries = both ? pairs(rows) : rows.map(r => [r]);
    const differences = both && entries.some(([a,b]) => a && b);
    const table = add(parent, "table");
    const columns = add(add(table, "thead"), "tr");
    add(columns, "th", "Series");
    const owners = both ? active() : [rows[0].case];
    for (const id of owners) add(columns, "th", cases.length > 1 ? cases.at(id).name : "Value");
    if (differences) add(columns, "th", "Change");
    const body = add(table, "tbody");
    let panel = "";
    for (const entry of entries) {
      const r = entry.find(Boolean);
      if (r.panel && panel !== r.panel) {
        panel = r.panel;
        const label = add(add(body, "tr"), "th", panel);
        label.colSpan = columns.children.length;
        label.className = "panel";
      }
      const row = add(body, "tr");
      const unit = r.unit ? " (" + r.unit + ")" : "";
      add(row, "th", r.label + unit).scope = "row";
      const values = entry.map(item => item?.values.at(i));
      for (const value of values) add(row, "td", value === undefined ? "—" : format(value));
      if (differences) {
        const [a,b] = values;
        const valid = Number.isFinite(a) && Number.isFinite(b);
        add(row, "td", valid ? format(b-a, true) : "—");
      }
    }
    if (both && !differences) add(parent, "p", "No unique matching quantities. Values are shown separately.");
  }

  function highlight(row, i) {
    const graph = figures.at(row.case).querySelector(".graph");
    const [x,y,w,h] = row.bounds;
    const at = row.positions.at(i);
    if (at === null || at < x || at > x+w) return;
    const mark = add(graph, "i");
    mark.dataset.group = row.group;
    mark.style.left = (100*at) + "%";
    mark.style.top = (100*y) + "%";
    mark.style.height = (100*h) + "%";
  }

  function inspect(group, rows) {
    const {x, xlabel} = rows[0];
    const groupNode = add(section, "div");
    const label = add(groupNode, "label", xlabel || "Coordinate");
    const pick = add(label, "select");
    const seen = new Set();
    x.forEach((value, i) => {
      const occurrence = seen.has(value) ? " (position " + (i+1) + ")" : "";
      pick.add(new Option(value + occurrence, i));
      seen.add(value);
    });
    const output = add(groupNode, "div");
    output.setAttribute("aria-live", "polite");
    function move(i) {
      positions.set(group, i);
      pick.selectedIndex = i;
      document.querySelectorAll('i[data-group="' + group + '"]').forEach(el => el.remove());
      const drawn = new Set();
      for (const row of rows) {
        const key = [row.case, ...row.bounds].join("/");
        if (!drawn.has(key)) highlight(row, i);
        drawn.add(key);
      }
      readout(output, rows, i);
    }
    pick.onchange = () => move(selectedIndex(pick, positions.get(group)));
    move(positions.get(group) ?? 0);
    for (const r of rows) r.move = move;
  }

  function render() {
    selector.selectedIndex = current;
    const comparing = pin !== null;
    if (header.querySelector(".compare")) {
      header.querySelector(".compare").textContent = comparing ? "Unpin" : "Pin and compare";
      header.querySelector(".swap").hidden = !comparing;
    }
    document.querySelectorAll(".graph i").forEach(el => el.remove());
    figures.forEach((fig, id) => {
      fig.hidden = !active().includes(id);
      fig.style.order = id === pin ? "0" : "1";
      fig.classList.toggle("pinned", id === pin);
    });
    section.replaceChildren();
    const groups = new Map();
    for (const id of active()) {
      for (const row of cases.at(id).rows) {
        if (!groups.has(row.group)) groups.set(row.group, []);
        groups.get(row.group).push(row);
      }
    }
    for (const [id, rows] of groups) inspect(id, rows);
  }

  const tip = add(document.body, "aside");
  tip.hidden = true;
  function locate(event, rows) {
    const box = event.currentTarget.getBoundingClientRect();
    const u = (event.clientX - box.left) / box.width;
    const v = (event.clientY - box.top) / box.height;
    let nearest = null, distance = Infinity;
    for (const row of rows) {
      const [x,y,w,h] = row.bounds;
      if (u<x || u>x+w || v<y || v>y+h) continue;
      row.positions.forEach((at,i) => {
        if (at === null || at<x || at>x+w || Math.abs(u-at) >= distance) return;
        nearest = {row,i};
        distance = Math.abs(u-at);
      });
    }
    return nearest;
  }
  cases.forEach(({rows}, id) => {
    rows.forEach((row, i) => {
      row.case = id;
      if (!row.label) row.label = "Series " + (i+1);
    });
    const graph = figures.at(id).querySelector(".graph");
    graph.onclick = event => {
      const hit = locate(event, rows);
      if (hit) hit.row.move(hit.i);
      tip.hidden = true;
    };
    graph.onpointermove = event => {
      tip.hidden = true;
      if (event.pointerType !== "mouse") return;
      const hit = locate(event, rows);
      if (!hit) return;
      const {row,i} = hit;
      tip.replaceChildren();
      add(tip, "b", row.xlabel + " " + row.x.at(i));
      for (const r of rows) {
        if (r.group !== row.group || r.bounds.join() !== row.bounds.join()) continue;
        add(tip, "div", r.label + "  " + format(r.values.at(i)) + " " + r.unit);
      }
      tip.hidden = false;
      tip.style.left = Math.max(4,Math.min(innerWidth-tip.offsetWidth-8,event.clientX+14))+"px";
      tip.style.top = Math.max(4,Math.min(innerHeight-tip.offsetHeight-8,event.clientY+14))+"px";
    };
    graph.onpointerleave = () => { tip.hidden = true; };
  });
  document.addEventListener("keydown", () => { tip.hidden = true; });
  render();
})();
