// 画布只显示原始信号。纵轴两路共用量程，拖动选区时不修改电压。
function waveformPlot(canvas, change) {
  const ctx = canvas.getContext('2d');
  let channels = [], total = 0, fs = 250, start = 0, size = 0, minimum = 2000;
  let left = 80, width = 0, top = 30, bottom = 0, drag = null, limit = 1;
  const x = i => left + i / total * width;
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const seconds = n => String(+(n / fs).toFixed(3));

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w || !h) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.scale(dpr, dpr);
    if (!total) return;
    width = w - left - 27;
    bottom = h - 26;
    const mid = (top + bottom) / 2, half = (bottom - top) / 4;
    const a = x(start), b = x(start + size);
    function line(x1, y1, x2, y2, color, thickness = 1) {
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
      ctx.strokeStyle = color; ctx.lineWidth = thickness; ctx.stroke();
    }
    function text(value, px, py, color, font = '12px Segoe UI', align = 'center') {
      ctx.textAlign = align; ctx.textBaseline = 'middle';
      ctx.fillStyle = color; ctx.font = font; ctx.fillText(value, px, py);
    }
    ctx.fillStyle = '#f8fafd'; ctx.fillRect(left, top, width, bottom - top);
    const step = Math.max(1, Math.ceil(total / fs / (width / 90) / 5) * 5);
    for (let i = 0; i < total; i += fs * step) {
      const px = x(i);
      line(px,top,px,bottom,'#e3ebf4');
      if (x(total) - px > 44) text(seconds(i), px, bottom + 15, '#5b708a');
    }
    text(seconds(total) + ' s', x(total), bottom + 15, '#5b708a');
    if (size) {
      ctx.fillStyle = '#e5efff'; ctx.fillRect(a,top,b-a,bottom-top);
      line(a,top,b,top,'#86aeef'); line(a,bottom,b,bottom,'#86aeef');
    }
    line(left,mid,x(total),mid,'#cfdaeb');
    text('µV',left-22,top-15,'#5b708a','13px Segoe UI');
    channels.forEach((values,k) => {
      const color = k ? '#008979' : '#245ed4', zero = mid + (k ? half : -half);
      line(left,zero,x(total),zero,'#ccd8e7');
      text('Fp'+(k+1),0,zero,color,'bold 16px Segoe UI','left');
      for (const sign of [-1,1]) {
        text((sign > 0 ? '+' : '−') + limit,left-7,zero-sign*(half-8),'#658099','12px Segoe UI','right');
      }
      ctx.strokeStyle=color; ctx.lineWidth=.95; ctx.beginPath();
      let gap=true;
      values.forEach((v,i) => {
        if (!Number.isFinite(v)) { gap=true; return; }
        const py=zero-(half-8)*v/limit;
        if (gap) ctx.moveTo(x(i),py); else ctx.lineTo(x(i),py);
        gap=false;
      });
      ctx.stroke();
    });
    if (!size) return;
    for (const edge of [a,b]) {
      line(edge,top,edge,bottom,'#255fd5',2);
      ctx.fillStyle='#215bcc'; ctx.beginPath();
      ctx.roundRect(edge-6,mid-15,12,30,5); ctx.fill();
      line(edge-1.5,mid-6,edge-1.5,mid+6,'white');
      line(edge+1.5,mid-6,edge+1.5,mid+6,'white');
    }
    text(seconds(start)+' s',a,top-15,'#164bbd','600 13px Segoe UI');
    text(seconds(start+size)+' s',b,top-15,'#164bbd','600 13px Segoe UI');
  }

  function position(e) { return e.clientX - canvas.getBoundingClientRect().left; }
  function zone(px) {
    if (Math.abs(px-x(start)) < 11) return 'left';
    if (Math.abs(px-x(start+size)) < 11) return 'right';
    return px > x(start) && px < x(start+size) ? 'move' : 'jump';
  }
  canvas.onpointerdown = e => {
    if (!size || e.button !== 0) return;
    const px = position(e);
    if (px < left-10 || px > left+width+10) return;
    const mode = zone(px);
    if (mode === 'jump') change(clamp(Math.round((px-left)/width*total-size/2),0,total-size),size);
    drag={px,start,size,mode};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = e => {
    const px = position(e);
    if (!drag) {
      const mode = zone(px);
      canvas.style.cursor = !size ? 'default' : mode==='move' ? 'grab' : mode==='jump' ? 'pointer' : 'ew-resize';
      return;
    }
    const delta = Math.round((px-drag.px)/width*total);
    const end = drag.start+drag.size;
    if (drag.mode === 'left') {
      const from = clamp(drag.start+delta,0,end-minimum);
      change(from,end-from);
    } else if (drag.mode === 'right') {
      change(drag.start,clamp(drag.size+delta,minimum,total-drag.start));
    } else {
      canvas.style.cursor = 'grabbing';
      change(clamp(drag.start+delta,0,total-drag.size),drag.size);
    }
  };
  canvas.onlostpointercapture = () => { drag=null; };
  new ResizeObserver(draw).observe(canvas);
  return {
    load(values, rate, windowSize) {
      channels=values; total=values[0]?.length || 0; fs=rate; minimum=windowSize;
      let high=0;
      for (const ch of values) for (const v of ch) if (Number.isFinite(v)) high=Math.max(high,Math.abs(v));
      limit=Math.max(1,Math.ceil(high/10)*10);
      start=size=0; drag=null; draw();
    },
    select(from,length) { start=from; size=length; draw(); }
  };
}
