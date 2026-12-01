const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewWrap = document.getElementById("previewWrap");
const previewImg = document.getElementById("previewImg");
const fileName = document.getElementById("fileName");
const btnPredict = document.getElementById("btnPredict");
const btnSample = document.getElementById("btnSample");
const btnReset = document.getElementById("btnReset");
const statusEl = document.getElementById("status");
const emptyState = document.getElementById("emptyState");
const resultBox = document.getElementById("resultBox");
const top1Label = document.getElementById("top1Label");
const top1Prob = document.getElementById("top1Prob");
const barList = document.getElementById("barList");

let currentFile = null;

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", isError);
}

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("请选择图片文件（jpg / png / bmp）", true);
    return;
  }
  if (file.size > 8 * 1024 * 1024) {
    setStatus("图片超过 8MB，请压缩后再试", true);
    return;
  }

  currentFile = file;
  previewImg.src = URL.createObjectURL(file);
  previewWrap.classList.remove("hidden");
  fileName.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  btnPredict.disabled = false;
  resultBox.classList.add("hidden");
  emptyState.classList.remove("hidden");
  setStatus("");
}

async function predict(file = currentFile) {
  if (!file) return;
  btnPredict.disabled = true;
  setStatus("正在识别，请稍候…");

  const form = new FormData();
  form.append("file", file, file.name || "image.jpg");

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!data.ok) {
      setStatus(data.error || "识别失败", true);
      btnPredict.disabled = false;
      return;
    }
    renderResult(data.top);
    setStatus("识别完成");
  } catch (e) {
    setStatus("网络错误，请确认后端已启动", true);
  } finally {
    btnPredict.disabled = false;
  }
}

function renderResult(items) {
  if (!items || !items.length) return;

  const first = items[0];
  top1Label.textContent = first.label;
  top1Prob.textContent = (first.prob * 100).toFixed(1);

  barList.innerHTML = "";
  items.forEach((item, i) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-name">${i === 0 ? "Top1" : "Top" + (i + 1)} · ${item.label}</span>
      <div class="bar-track"><div class="bar-fill"></div></div>
      <span class="bar-prob">${(item.prob * 100).toFixed(1)}%</span>
    `;
    barList.appendChild(row);
    const fill = row.querySelector(".bar-fill");
    requestAnimationFrame(() => {
      fill.style.width = Math.max(2, item.prob * 100) + "%";
    });
  });

  emptyState.classList.add("hidden");
  resultBox.classList.remove("hidden");
}

async function useSample() {
  setStatus("正在加载示例图片…");
  try {
    const res = await fetch("/sample");
    if (!res.ok) {
      setStatus("没有可用的示例图片", true);
      return;
    }
    const blob = await res.blob();
    const file = new File([blob], "示例图片.jpg", { type: "image/jpeg" });
    handleFile(file);
    await predict(file);
  } catch (e) {
    setStatus("示例加载失败，请确认后端已启动", true);
  }
}

/* ---------- 交互绑定 ---------- */
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "dragend"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  handleFile(file);
});

document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => e.preventDefault());

document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) handleFile(item.getAsFile());
});

btnPredict.addEventListener("click", () => predict());
btnSample.addEventListener("click", useSample);
btnReset.addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  previewWrap.classList.add("hidden");
  btnPredict.disabled = true;
  resultBox.classList.add("hidden");
  emptyState.classList.remove("hidden");
  setStatus("");
});

/* ---------- 演示模式：?demo=1 自动识别一张示例 ---------- */
if (new URLSearchParams(location.search).has("demo")) {
  window.addEventListener("load", () => setTimeout(useSample, 200));
}
