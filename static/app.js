'use strict';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const fruits = { apple: '苹果', banana: '香蕉', orange: '橙子' };
const states = { fresh: '新鲜', rotten: '腐坏' };
const storageKey = 'pantrylens.history.v1';
const samples = ['freshapples_5', 'freshbanana_3', 'freshoranges_1',
  'rottenapples_5', 'rottenbanana_5', 'rottenoranges_7'];
const preview = $('#preview');
const file = $('#file');
const drop = $('#drop');
const run = $('#run');
let config;
let selected;
let current;
let reviewing;
let busy = false;
let selectionId = 0;
let toastTimeout;
let records = loadRecords();

function toast(message) {
  clearTimeout(toastTimeout);
  $('#toast').textContent = message;
  $('#toast').hidden = false;
  toastTimeout = setTimeout(() => { $('#toast').hidden = true; }, 3200);
}

function error(message = '') {
  $('#error').textContent = message;
  $('#error').hidden = !message;
}

function online(connected) {
  $('#status').className = connected ? 'online' : 'offline';
  $('#status').textContent = connected ? '模型在线' : '连接中断';
}

async function connect() {
  try {
    const response = await fetch('/api/config');
    if (!response.ok) throw new Error();
    config = await response.json();
    $('#model').textContent = config.model;
    $$('.notice > span').forEach(el => {
      const split = config.notice.indexOf('，') + 1;
      const first = document.createElement('span');
      first.textContent = config.notice.slice(0, split);
      el.replaceChildren(first, config.notice.slice(split));
    });
    online(true);
  } catch {
    online(false);
    error('连接不到模型服务，请检查服务是否启动后重试。');
  }
}

function waiting(title = '等待检测', description = '上传图片并点击「开始检测」查看结果') {
  $('#result').hidden = true;
  $('#waiting').hidden = false;
  $('#waiting h3').textContent = title;
  $('#waiting p').textContent = description;
  $('#elapsed').textContent = '';
  $('#bar').style.width = '0';
}

function reset() {
  selectionId++;
  if (selected) URL.revokeObjectURL(selected.url);
  selected = current = null;
  file.value = '';
  preview.removeAttribute('src');
  preview.hidden = $('#replace').hidden = $('#clear').hidden = true;
  $('#invitation').hidden = false;
  $$('#samples button').forEach(button => button.setAttribute('aria-pressed', 'false'));
  $('#run span').textContent = '开始检测';
  error();
  waiting();
}

async function choose(imageFile, sampleButton = null) {
  if (!imageFile || busy) return;
  reset();
  const id = selectionId;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(imageFile.type)) {
    return error('图片格式不支持，请选择 JPG、PNG 或 WebP 图片。');
  }
  if (imageFile.size > (config?.max_bytes ?? 10485760)) {
    return error('图片过大，请选择 10 MB 以内的图片。');
  }
  const url = URL.createObjectURL(imageFile);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
    if (id !== selectionId || busy) return;
    if (img.naturalWidth * img.naturalHeight > (config?.max_pixels ?? 24000000)) {
      return error('图片超过 2400 万像素，请缩小后再试。');
    }
    selected = { imageFile, url };
    preview.src = url;
    preview.hidden = $('#replace').hidden = $('#clear').hidden = false;
    $('#invitation').hidden = true;
    sampleButton?.setAttribute('aria-pressed', 'true');
    waiting('图片已就绪', '点击「开始检测」识别水果和外观状态');
  } catch {
    if (id === selectionId) error('无法读取图片，请检查文件是否完整。');
  } finally {
    if (selected?.url !== url) URL.revokeObjectURL(url);
  }
}

for (const [index, name] of samples.entries()) {
  const button = document.createElement('button');
  const img = new Image();
  img.src = '/static/samples/' + name + '.jpg';
  img.alt = ['苹果', '香蕉', '橙子'][index % 3] + '示例 ' + (index < 3 ? '1' : '2');
  button.setAttribute('aria-pressed', 'false');
  button.append(img);
  button.onclick = async () => {
    const id = ++selectionId;
    try {
      const response = await fetch(img.src);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (id === selectionId) {
        await choose(new File([blob], name + '.jpg', { type: blob.type }), button);
      }
    } catch {
      if (id === selectionId) error('示例图片加载失败，请重试。');
    }
  };
  $('#samples').append(button);
}

drop.onclick = () => file.click();
file.onchange = () => {
  choose(file.files[0]);
  file.value = '';
};
$('#clear').onclick = reset;
document.addEventListener('dragover', event => event.preventDefault());
document.addEventListener('drop', event => event.preventDefault());
drop.ondragover = () => { if (!busy) drop.classList.add('drag'); };
drop.ondragleave = () => drop.classList.remove('drag');
drop.ondrop = event => {
  drop.classList.remove('drag');
  if (event.dataTransfer.files.length !== 1) return error('每次请选择一张图片。');
  choose(event.dataTransfer.files[0]);
};
document.addEventListener('paste', event => {
  if (!$('#detector').hidden && !$('dialog[open]')) choose(event.clipboardData.files[0]);
});

function percent(item) {
  return item.is_valid ? Number((item.confidence * 100).toFixed(2)) + '%' : '—';
}

function label(item) {
  return fruits[item.fruit] && states[item.state]
    ? fruits[item.fruit] + ' · ' + states[item.state] : '未识别';
}

function showResult(item) {
  $('#waiting').hidden = true;
  $('#result').hidden = false;
  $('#elapsed').textContent = '耗时 ' + (item.latency_ms / 1000).toFixed(2) + ' 秒';
  $('#fruit').textContent = fruits[item.fruit] || '未识别';
  $('#state').textContent = states[item.state] || '待核验';
  $('#state').dataset.state = item.state || '';
  $('#confidence').textContent = percent(item);
  $('#bar').style.width = item.is_valid ? percent(item) : '0';
  const note = $('#review-text');
  note.classList.toggle('caution', !item.review && item.needs_human_review);
  if (item.review) note.textContent = '已核验 · ' + label(item.review);
  else if (!item.is_valid) note.textContent = '未生成有效标签，请核验或换图重试';
  else if (item.needs_human_review) note.textContent = '置信度偏低，建议人工核验';
  else note.textContent = '请对照实物确认结果';
  $('#review').textContent = item.review ? '修改核验' : '人工核验';
}

function thumbnail() {
  const canvas = document.createElement('canvas');
  const ratio = Math.min(1, 300 / Math.max(preview.naturalWidth, preview.naturalHeight));
  canvas.width = Math.max(1, Math.round(preview.naturalWidth * ratio));
  canvas.height = Math.max(1, Math.round(preview.naturalHeight * ratio));
  canvas.getContext('2d').drawImage(preview, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', .8);
}

function setBusy(value) {
  busy = value;
  $$('.upload button').forEach(button => { button.disabled = value; });
  $('#output').classList.toggle('busy', value);
  $('#output').setAttribute('aria-busy', String(value));
  $('#run span').textContent = busy ? '正在检测…' : current ? '重新检测' : '开始检测';
}

run.onclick = async () => {
  if (busy) return;
  if (!selected) return file.click();
  setBusy(true);
  current = null;
  error();
  waiting('正在检测…', '模型正在分析照片，请稍候');
  if (matchMedia('(max-width: 740px)').matches) $('#output').scrollIntoView({ block: 'nearest' });
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);
  try {
    if (!config) await connect();
    if (!config) throw new Error('请检查模型服务并重试。');
    const data = new FormData();
    data.append('image', selected.imageFile);
    data.append('prompt', config.prompt);
    const response = await fetch('/api/predict', { method: 'POST', body: data, signal: controller.signal });
    const result = await response.json().catch(() => null);
    if (!response.ok || !result) {
      throw new Error(typeof result?.detail === 'string' ? result.detail : '检测服务暂时不可用，请稍后重试。');
    }
    online(true);
    current = { ...result, time: Date.now(), photo: thumbnail() };
    showResult(current);
    records.unshift(current);
    records = records.slice(0, 20);
    persist();
  } catch (err) {
    if (err instanceof TypeError) online(false);
    const message = err.name === 'AbortError' ? '检测超时，请稍后重试。'
      : err instanceof TypeError ? '连接中断，请检查模型服务。' : err.message;
    waiting('检测失败', message);
    error(message);
  } finally {
    clearTimeout(timeout);
    setBusy(false);
  }
};

function loadRecords() {
  try {
    return JSON.parse(localStorage.getItem(storageKey) || '[]')
      .filter(row => row?.photo?.startsWith('data:image/jpeg;base64,')).slice(0, 20);
  } catch {
    return [];
  }
}

function persist() {
  try {
    if (records.length) localStorage.setItem(storageKey, JSON.stringify(records));
    else localStorage.removeItem(storageKey);
  } catch {
    toast('浏览器存储不可用，记录仅在本次访问中保留。');
  }
  if (!$('#records').hidden) renderRecords();
}

function renderRecords() {
  const list = $('#list');
  list.replaceChildren();
  $('#clean').hidden = !records.length;
  $('.empty').hidden = !!records.length;
  for (const item of records) {
    const row = document.createElement('article');
    row.className = 'record';
    row.innerHTML = '<img alt="检测缩略图"><div><strong></strong><time></time><small></small></div>' +
      '<button class="text-button"></button><button class="delete" aria-label="删除这条记录"><svg><use href="#trash"/></svg></button>';
    row.querySelector('img').src = item.photo;
    row.querySelector('strong').textContent = label(item) + '　' + percent(item);
    row.querySelector('time').textContent = new Date(item.time).toLocaleString('zh-CN', { hour12: false });
    const review = row.querySelector('small');
    if (item.review) review.textContent = '已核验 · ' + label(item.review);
    else if (item.needs_human_review) review.textContent = '建议人工核验';
    else review.hidden = true;
    const button = row.querySelector('.text-button');
    button.textContent = item.review ? '修改核验' : '人工核验';
    button.onclick = () => openReview(item);
    row.querySelector('.delete').onclick = () => {
      records = records.filter(other => other !== item);
      if (item === current) reset();
      persist();
    };
    list.append(row);
  }
}

function openReview(item) {
  reviewing = item;
  $('#review-photo').src = item === current ? selected.url : item.photo;
  $('#prediction').textContent = '模型结果　' + label(item) + '　' + percent(item);
  const values = item.review || item;
  $('#review-form').elements.fruit.value = values.fruit || '';
  $('#review-form').elements.state.value = values.state || '';
  $('#review-dialog').showModal();
}

$('#review').onclick = () => openReview(current);
$('#review-form').onsubmit = event => {
  event.preventDefault();
  reviewing.review = Object.fromEntries(new FormData(event.currentTarget));
  if (current === reviewing) showResult(current);
  $('#review-dialog').close();
  toast('已保存核验结果');
  persist();
};

$('#clean').onclick = () => $('#confirm-dialog').showModal();
$('#remove').onclick = () => {
  records = [];
  if (current) reset();
  persist();
  $('#confirm-dialog').close();
};
$('#guide').onclick = () => $('#help-dialog').showModal();
$$('[data-close]').forEach(button => { button.onclick = () => button.closest('dialog').close(); });

function navigate() {
  const historyView = location.hash === '#records';
  $('#detector').hidden = historyView;
  $('#records').hidden = !historyView;
  $$('nav a').forEach(link => {
    if (link.hash === (historyView ? '#records' : '#detect')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  if (historyView) renderRecords();
  window.scrollTo(0, 0);
}
window.onhashchange = navigate;
navigate();
connect();
