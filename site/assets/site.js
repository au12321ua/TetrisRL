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
    if (n === pieces.length) return zh ? "第 17 块 I，第 1500 轮模型一次消了四行。" : "Piece 17. Round 1500 clears four rows.";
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


function openSection() {
  const target = document.getElementById(location.hash.slice(1));
  const parent = target?.closest("details");
  if (parent && !parent.open) {
    parent.open = true;
    target.scrollIntoView();
  }
}
window.addEventListener("hashchange", openSection);
openSection();
const choices = document.getElementById("choices");
if (choices) {
  const data = JSON.parse(choices.textContent);
  const group = document.querySelector(".pick");
  const options = group.querySelectorAll("button");
  const boards = document.querySelectorAll(".matrix");
  const counts = document.querySelectorAll(".count");
  const caption = document.querySelector(".experiment figcaption");
  const zh = document.documentElement.lang === "zh-CN";
  const captions = {
    T: caption.textContent,
    I: zh ? "竖放 I，两盘都能一次消三行。" : "Stand the I upright and both boards clear three lines.",
    O: zh ? "O 放得下，但两盘都没有能消行的落点。" : "The O fits, but no placement clears on either board.",
    L: zh ? "L 在两盘都能消行。消两行也只算一种块。" : "Both can clear with L. Two lines still count as one shape.",
    Z: zh ? "换成 Z，试遍所有朝向和列，两盘都消不了行。" : "No rotation or column lets Z clear on either board.",
    J: zh ? "J 能在左盘消一行，右盘没有能消行的落点。" : "J can clear a line on A alone.",
    S: zh ? "S 在左盘能消行。换成镜像的 Z 试试。" : "S can clear on A. Try its mirror image, Z."
  };
  function display(piece) {
    document.querySelector(".duo").dataset.active = piece;
    options.forEach(option => option.setAttribute("aria-pressed", String(option.dataset.piece === piece)));
    boards.forEach((board, side) => {
      const {cells, lines} = data[side][piece];
      Array.from(board.children).forEach((cell, i) => { cell.className = cells[i]; });
      const label = zh ? (lines ? "消 " + lines + " 行" : "未消行")
                       : (lines ? lines + (lines === 1 ? " line" : " lines") : "No clear");
      counts[side].textContent = label;
      board.setAttribute("aria-label", (side ? "B" : "A") + " · " + piece + " · " + label);
    });
    caption.textContent = captions[piece];
  }
  options.forEach(option => { option.onclick = () => display(option.dataset.piece); });
  group.hidden = false;
  document.querySelector(".try-hint").hidden = false;
  display("T");
}

function setupTrajectory(figure) {
  const plots = figure.querySelectorAll(".curve");
  const buttons = figure.querySelectorAll(".zoom button");
  const slider = figure.querySelector("input");
  const value = figure.querySelector("output");
  let points;
  let active;
  function inspect(index) {
    active?.classList.remove("inspected");
    active = points[index];
    active.classList.add("inspected");
    value.textContent = active.dataset.line;
    slider.value = index;
    slider.setAttribute("aria-valuetext", value.textContent);
  }
  function select(index) {
    plots.forEach((plot, i) => { plot.hidden = i !== index; });
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    points = Array.from(plots[index].querySelectorAll(".dot"));
    slider.max = points.length - 1;
    inspect(points.findIndex(point => point.classList.contains("picked")));
  }
  buttons.forEach((button, i) => button.onclick = () => select(i));
  slider.oninput = () => inspect(slider.valueAsNumber);
  for (const plot of plots) {
    plot.onpointermove = plot.onpointerdown = event => {
      const box = plot.getBoundingClientRect();
      const x = (event.clientX - box.left) / box.width * 100;
      const distances = points.map(point => Math.abs(parseFloat(point.style.left) - x));
      inspect(distances.indexOf(Math.min(...distances)));
    };
  }
  select(0);
  figure.querySelector(".zoom").hidden = false;
  slider.hidden = false;
}
document.querySelectorAll(".trajectory").forEach(setupTrajectory);
