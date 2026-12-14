"use strict";

function setupViewer(viewer) {
  const {pieces, sides} = JSON.parse(viewer.querySelector("#recording").textContent);
  const boards = viewer.querySelectorAll(".board");
  const scores = viewer.querySelectorAll(".score b");
  const position = viewer.querySelector("input");
  const output = viewer.querySelector("output");
  const play = viewer.querySelector("#play");
  const next = viewer.querySelector("#next");
  const prev = viewer.querySelector("#prev");
  const note = viewer.querySelector("#note");
  const fork = note.textContent;
  const zh = document.documentElement.lang === "zh-CN";
  let timer;
  let step;

  function pause() {
    clearInterval(timer);
    timer = null;
    play.setAttribute("aria-label", play.dataset.play);
    play.querySelector("use").setAttribute("href", "#i-play");
  }

  function caption(n) {
    if (n === 0) return zh ? "两版模型从同一盘面开始。" : "Both models start on the same board.";
    if (n === 6) return fork;
    if (n === pieces.length) return zh ? "第 17 块 I，新模型一次消了四行。" : "Piece 17. Round 1500 clears four rows.";
    const heights = sides.map(side => side[n].height.toFixed(1)).join(" / ");
    return zh ? "第 " + n + " 块 " + pieces[n - 1] + " · 均高 " + heights
              : "Piece " + n + " (" + pieces[n - 1] + ") · Mean height " + heights;
  }

  function show(n) {
    step = n;
    position.value = n;
    position.style.setProperty("--progress", n / pieces.length * 100 + "%");
    output.value = String(n).padStart(2, "0") + " / " + pieces.length;
    note.textContent = caption(n);
    prev.disabled = n === 0;
    next.disabled = n === pieces.length;
    boards.forEach((board, i) => {
      const frame = sides[i][n];
      scores[i].textContent = frame.lines;
      board.setAttribute("aria-label", board.dataset.label + " " + frame.height);
      for (let j = 0; j < frame.cells.length; j++) {
        const cell = board.children[j];
        const cls = "p" + frame.cells[j];
        if (cell.className !== cls) cell.className = cls;
      }
    });
    if (next.disabled) pause();
  }

  function seek(n) {
    pause();
    show(n);
  }

  play.onclick = () => {
    if (timer) return pause();
    if (next.disabled) show(0);
    play.setAttribute("aria-label", play.dataset.pause);
    play.querySelector("use").setAttribute("href", "#i-pause");
    timer = setInterval(() => show(step + 1), 800);
  };
  position.oninput = () => seek(position.valueAsNumber);
  prev.onclick = () => seek(step - 1);
  next.onclick = () => seek(step + 1);
  viewer.querySelector("#reset").onclick = () => seek(0);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  show(position.valueAsNumber);
  viewer.querySelector(".controls").hidden = false;
}

const viewer = document.querySelector("#replay");
if (viewer) setupViewer(viewer);

const group = document.querySelector(".switch");
if (group) {
  const buttons = group.querySelectorAll("button");
  for (const button of buttons) {
    button.onclick = () => {
      for (const option of buttons) {
        option.setAttribute("aria-pressed", String(option === button));
        for (const id of option.getAttribute("aria-controls").split(" ")) {
          document.getElementById(id).hidden = option !== button;
        }
      }
    };
  }
  group.hidden = false;
}

function openSection() {
  const target = document.getElementById(location.hash.slice(1));
  if (target instanceof HTMLDetailsElement) target.open = true;
}
window.addEventListener("hashchange", openSection);
openSection();
