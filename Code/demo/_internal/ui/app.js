'use strict';
const $ = id => document.getElementById(id);
const plot = waveformPlot(document.querySelector('canvas'), setRange);
let api, people = [], person, session, lengths = [], block, fs, unit;
let total = 0, start = 0, size = 0, result, active, revealed = false, busy = false;
const sec = n => String(+(n / fs).toFixed(3));
const interval = (s, n) => sec(s) + ' – ' + sec(s+n) + ' 秒';
const signed = (n, digits = 5) => (n >= 0 ? '+' : '−') + Math.abs(n).toFixed(digits);
const button = (text, fn, on) => {
  const b = document.createElement('button');
  b.textContent = text;
  b.onclick = fn;
  b.classList.toggle('active', on);
  b.setAttribute('aria-pressed', String(on));
  return b;
};

// 只允许一项读取或预测在途，换人、换段、改区间时清除旧结果。
async function task(message, fn) {
  if (busy) return;
  busy = true;
  $('workspace').inert = $('choose').disabled = true;
  $('status').classList.remove('ready');
  $('status').textContent = message;
  $('alert').hidden = true;
  try {
    await fn();
  } catch (e) {
    const msg = e.message || String(e);
    $('alert').textContent = msg.includes('找不到班级 label') ?
      '这轮没有睁闭眼状态段，请切换轮次或选择其他同学。' : msg;
    $('alert').hidden = false;
  } finally {
    busy = $('choose').disabled = false;
    $('workspace').inert = !people.length;
    $('status').classList.toggle('ready', !!people.length);
    $('status').textContent = people.length ? '本地数据 · ' + people.length + ' 人' : '等待选择目录';
    $('run').querySelector('span').textContent = '开始识别';
  }
}

function empty(title = '点击「开始识别」查看模型判断', note = '先看预测，再核对原始标签。') {
  result = null;
  revealed = false;
  $('output').hidden = $('reveal').hidden = $('truth').hidden = true;
  $('empty').hidden = false;
  $('instruction').textContent = title;
  $('explain').textContent = note;
}

async function catalog(data) {
  if (!data) return;
  ({people, fs, window:unit} = data);
  $('path').textContent = '当前目录  ' + data.path;
  $('rate').textContent = fs + ' Hz  ·  原始电压';
  $('subject').replaceChildren();
  for (const held of [true, false]) {
    const group = document.createElement('optgroup');
    const rows = people.filter(p=>p.held_out === held);
    if (!rows.length) continue;
    group.label = (held ? '留一人模型' : '未纳入实验 · 通用模型') + '  (' + rows.length + ' 人)';
    for (const p of rows) group.append(new Option(p.id,p.id));
    $('subject').append(group);
  }
  const demo = people.some(p=>p.id==='S0001' && p.sessions.includes(2));
  $('exampleA').disabled = $('exampleB').disabled = !demo;
  if (demo) await choosePerson('S0001',2,4,3.704);
  else await choosePerson(people[0].id);
}

async function choosePerson(id, round=2, part=1, from=3) {
  person = people.find(p=>p.id===id);
  session = person.sessions.includes(round) ? round : person.sessions[0];
  $('subject').value = id;
  $('prev').disabled = people.indexOf(person) === 0;
  $('next').disabled = people.indexOf(person) === people.length-1;
  $('source').textContent = person.held_out ? '留出本人 · 其余 45 人训练' : '未纳入实验 · 46 人通用模型';
  $('sessions').replaceChildren(...person.sessions.map(n =>
    button('第 '+n+' 轮',()=>task('读取记录…',()=>choosePerson(id,n)), n===session)));
  $('blocks').replaceChildren();
  $('where').textContent = id + '  /  第 ' + session + ' 轮';
  $('span').textContent = '';
  clearWaveform();
  lengths = await api.recording(id,session);
  await chooseBlock(part <= lengths.length ? part : 1, from);
}

function clearWaveform() {
  total = size = start = 0;
  plot.load([], fs, unit);
  $('run').disabled = $('randomize').disabled = $('duration').disabled = $('start').disabled = true;
  document.querySelectorAll('[data-duration]').forEach(b=>{ b.disabled=true; b.classList.remove('active'); });
  $('range').textContent = '暂无波形';
  $('hint').textContent = $('points').textContent = $('start').value = $('duration').value = '';
  empty('等待有效记录','请选择有睁闭眼状态段的轮次。');
}

async function chooseBlock(n, from = 3) {
  clearWaveform();
  block = n;
  $('blocks').replaceChildren(...lengths.map((_,i)=>
    button('第 '+(i+1)+' 段',()=>task('读取波形…',()=>chooseBlock(i+1)),i+1===block)));
  $('where').textContent = person.id+'  /  第 '+session+' 轮  /  第 '+block+' 段';
  $('span').textContent = '共 '+sec(lengths[block-1])+' 秒';
  const values = await api.waveform(block);
  total = lengths[block-1];
  plot.load(values,fs,unit);
  if (total < unit) {
    empty('当前段不足 8 秒','请换一个状态段。');
    return;
  }
  $('duration').disabled = $('start').disabled = false;
  $('start').max = sec(total-unit);
  $('duration').max = sec(total);
  setRange(Math.min(total-unit, Math.round(from*fs)),unit);
}

function setRange(offset, length) {
  start = offset;
  size = length;
  $('start').value = sec(start);
  $('duration').value = sec(size);
  updateSelection();
}

function updateSelection() {
  empty();
  const over = size % unit;
  const count = Math.ceil(size/unit);
  $('hint').classList.remove('invalid');
  $('hint').textContent = over ? count+' 个 8 秒窗，末窗重叠 '+sec(unit-over)+' 秒' :
      count===1 ? '单窗识别，每窗输入连续 8 秒' : count+' 个 8 秒窗，依次判断，无重叠';
  $('range').textContent = '选中  '+interval(start,size);
  $('points').textContent = size.toLocaleString('en-US')+' 点 / 通道';
  $('randomize').disabled = size===total;
  $('run').disabled = false;
  for (const b of document.querySelectorAll('[data-duration]')) {
    const n = b.dataset.duration==='all' ? total : +b.dataset.duration*fs;
    b.disabled = n>total;
    b.classList.toggle('active', n===size);
  }
  plot.select(start,size);
}

function readFields() {
  const s = $('start').valueAsNumber, d = $('duration').valueAsNumber;
  const a = Math.round(s*fs), n = Math.round(d*fs);
  let error = '';
  if (!Number.isFinite(s) || !Number.isFinite(d)) error='请填写起点和时长';
  else if (s<0 || d<8) error='起点不能为负，时长至少为 8 秒';
  else if (a+n>total || s+d>total/fs+1e-9) error='选区超出本段的 '+sec(total)+' 秒';
  if (error) {
    empty('请调整输入范围', error);
    $('hint').textContent = error;
    $('hint').classList.add('invalid');
    $('run').disabled = $('randomize').disabled = true;
    $('range').textContent='选区无效';
    $('points').textContent='';
    plot.select(0,0);
    return false;
  }
  start=a;
  size=n;
  updateSelection();
  return true;
}

function showWindow(index) {
  active = result.windows[index];
  const rows = result.windows;
  $('tabs').hidden = rows.length===1;
  $('tabs').replaceChildren(...rows.map((r,i)=>
    button('窗 '+(i+1)+' · '+(r.predicted || '未判定'),()=>showWindow(i),i===index)));
  $('detail').hidden = !!active.error;
  $('rejected').hidden = !active.error;
  if (active.error) {
    $('rejected').textContent = interval(active.start,unit)+'　'+active.error;
  } else {
    const closed = active.predicted==='闭眼';
    $('icon').classList.toggle('closed',closed);
    $('icon').querySelector('use').setAttribute('href',closed ? '#closed' : '#open');
    $('verdict').textContent = active.predicted;
    $('interval').textContent = interval(active.start,unit);
    $('score').textContent = signed(active.score);
    $('prob').textContent = (100/(1+Math.exp(-active.score))).toFixed(2)+'%';
  }
  const count = label => rows.filter(r=>r.predicted===label).length;
  const bad = rows.filter(r=>r.error).length;
  $('summary').textContent = rows.length === 1 ?
    (bad ? '原模型未给出判断，可更换起点再试。' : '得分 < 0 判睁眼，得分 ≥ 0 判闭眼。闭眼概率由当前得分换算。') :
    '共 '+rows.length+' 窗　睁眼 '+count('睁眼')+' 窗　闭眼 '+count('闭眼')+' 窗　未判定 '+bad+' 窗'+
      (size%unit ? '　末窗与前窗重叠 '+sec(unit-size%unit)+' 秒' : '');
  $('truth').hidden = !revealed;
  $('reveal').hidden = revealed;
  if (revealed) {
    const wrong = !active.error && result.actual !== active.predicted;
    $('truth').textContent='标签为'+result.actual+' · '+(active.error ? '未判定' : wrong ? '此窗误判' : '此窗正确');
    $('truth').classList.toggle('wrong',wrong);
  }
}

function showModal(math) {
  $('manual').hidden = math;
  $('formula').hidden = !math;
  if (math) {
    $('context').textContent = $('where').textContent+'　'+interval(active.start,unit)+'　原文件数据行 ['+active.sample+', '+(active.sample+unit)+')，从 0 计数';
    const tbody = document.querySelector('tbody');
    tbody.replaceChildren();
    const names = {L_theta:'θ 功率',L_alpha:'α 功率',L_beta:'β 功率',G_alpha:'α 峰贡献'};
    for (const t of active.terms) {
      const row = tbody.insertRow();
      for (const v of [names[t.key],t.value.toFixed(3),t.mean.toFixed(3),t.scale.toFixed(3),
                       signed(t.z,3),signed(t.weight,3),signed(t.contribution,4)]) row.insertCell().textContent=v;
    }
    $('equation').textContent = '截距 '+signed(active.intercept,4)+' 加上四项贡献，得到 '+signed(active.score)+' 分，判为'+active.predicted+'。';
  }
  $('modal').showModal();
}

$('subject').onchange = e=>task('读取记录…',()=>choosePerson(e.target.value));
for (const [id,delta] of [['prev',-1],['next',1]]) {
  $(id).onclick = ()=>task('读取记录…',()=>choosePerson(people[people.indexOf(person)+delta].id));
}
$('exampleA').onclick = ()=>task('读取示例 A…',()=>choosePerson('S0001',2,1,19.192));
$('exampleB').onclick = ()=>task('读取示例 B…',()=>choosePerson('S0001',2,4,3.704));
$('randomize').onclick = ()=>setRange(Math.floor(Math.random()*(total-size+1)),size);
for (const field of [$('start'),$('duration')]) {
  field.oninput = readFields;
  field.onchange = ()=>{ if (readFields()) setRange(start,size); };
}
for (const b of document.querySelectorAll('[data-duration]')) {
  b.onclick = ()=>{
    const n = b.dataset.duration==='all' ? total : +b.dataset.duration*fs;
    setRange(Math.min(start,total-n),n);
  };
}
$('run').onclick = ()=>task('正在识别…', async ()=>{
  setRange(start,size);
  empty('正在分析选中的信号…','计算频带功率和 α 峰贡献');
  $('run').querySelector('span').textContent = '识别中…';
  result = await api.predict(block,start,size);
  $('empty').hidden = true;
  $('output').hidden = false;
  showWindow(0);
});
$('reveal').onclick = ()=>{ revealed = true; showWindow(result.windows.indexOf(active)); };
$('help').onclick = ()=>showModal(false);
$('math').onclick = ()=>showModal(true);
$('choose').disabled = true;
window.addEventListener('pywebviewready', ()=>{
  api = window.pywebview.api;
  $('choose').onclick = ()=>task('选择目录…',async ()=>catalog(await api.choose_folder()));
  task('正在载入模型…',async ()=>catalog(await api.discover()));
});
