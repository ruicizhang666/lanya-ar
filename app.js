// 岚芽 · 直播 AR 互动 Demo
// 架构：MediaPipe Face Landmarker（人脸 478 点 + 52 个表情系数）→ 触发器判定 → Canvas 2D 特效层
// 所有素材离线生成 / 代码绘制，实时只做「追踪 + 驱动」，不在端上跑生成模型（ROI 考虑）

const MP_VER = '0.10.14';
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`;
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/wasm`;
const MP_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const MP_POSE = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// ---------- 可调参数（触发阈值集中放这里，README 里有说明） ----------
const CFG = {
  roarJaw: 0.5,        // 张嘴系数 > 0.5
  roarHoldMs: 300,     // 且保持 300ms 才算「龙吟」，避免说话误触
  roarCooldown: 1500,
  shakeThr: 0.16,      // 摇头：yaw 往返幅度阈值
  shakeRev: 3,         // 1.1 秒内来回 3 次
  shakeWindow: 1100,
  shakeCooldown: 800,
  smileThr: 0.6,
  blinkThr: 0.5,
  tiltThr: 0.17,       // 歪头 ~10°
  // 岚芽表情模仿（只驱动挂件，不触发雪的效果）
  puckerThr: 0.5,      // 嘟嘴保持 0.25 秒 → 岚芽飞心
  browThr: 0.5,        // 挑眉（上升沿）→ 岚芽惊讶
  frownThr: 0.45,      // 皱眉保持 0.3 秒 → 岚芽生气
  puffThr: 0.4,        // 鼓腮 → 岚芽鼓成球
  lookThr: 0.3,        // 转头朝向岚芽一侧并保持 0.5 秒 → 岚芽害羞
  nodThr: 0.06,        // 点头：俯仰往返幅度（相对基线）
  // 岚芽在身上移动 + 肩膀追踪
  poseEvery: 2,        // 姿态模型每 2 帧跑一次（肩膀动得慢，省一半开销）
  shLift: 0.1,         // 姿态关节点 → 肩膀上沿的抬高量（× 脸长）
  perchTilt: 0.22,     // 歪头超过 ~13° 并保持 0.35 秒 → 岚芽滑下 / 跳上头顶
  maxFlakes: 360,      // 雪花粒子上限（性能红线）
  maxSettled: 220,     // 积雪上限
  giftMs: 7000,
  lostMs: 450,
  hoodScale: 1.15,     // 帽兜开口宽 = 脸宽 × 1.15
  hoodBrim: 0.42,      // 帽檐下沿位置：额头中心往上 0.42 个脸长（调小 = 帽子往下压）
  hornH: 0.85,         // 龙角高度 = 帽顶高度 × 0.85
  collarW: 1.0,        // 领口宽 = 脸宽 × 1.0
  trimW: 0.95,         // 肩部祥云毛边长 = 脸宽 × 0.95
};

const $ = s => document.querySelector(s);
const stage = $('#stage'), video = $('#cam'), cv = $('#fx'), ctx = cv.getContext('2d');
const TAU = Math.PI * 2;
const rand = (a, b) => a + Math.random() * (b - a);
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

let W = 0, H = 0, DPR = 1;
function resize() {
  const r = stage.getBoundingClientRect();
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = r.width; H = r.height;
  cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}
new ResizeObserver(resize).observe(stage); resize();

// ---------- 岚芽素材：加载时把白底抠掉（从边缘洪水填充，保留肚皮的米白色） ----------
const mascot = { img: null, w: 1, h: 1, eyes: [] };
// 岚芽骨骼：在原图上量出来的比例坐标。换角色图只需要改这里
const MASCOT_RIG = {
  cutX: 0.63, cutY: 0.44, fade: 0.05, // 头部区域（x < cutX，y < cutY，往下羽化 fade）；右侧是飘带，留在身体层
  neck: { x: 0.32, y: 0.46 },         // 头部转轴（脖子）
  eyes: [ // 远侧眼、近侧眼；lx/ly = 眼皮取色点
    { x: 0.233, y: 0.277, rx: 0.02, ry: 0.024, rot: -0.75, lx: 0.258, ly: 0.282, inner: 1 },
    { x: 0.31, y: 0.331, rx: 0.028, ry: 0.029, rot: -0.12, lx: 0.282, ly: 0.322, inner: -1 },
  ],
  mouth: { x: 0.262, y: 0.372, w: 0.024, rot: 0.08, sx: 0.262, sy: 0.388 },
  cheeks: [{ x: 0.214, y: 0.356, r: 0.022 }, { x: 0.338, y: 0.384, r: 0.03 }],
  top: { x: 0.36, y: 0.1 },           // 头顶（情绪符号挂点）
};
function loadMascot() {
  return new Promise(res => {
    const im = new Image();
    im.onload = () => {
      const TW = 520, s = TW / im.width, TH = Math.round(im.height * s);
      const c = document.createElement('canvas'); c.width = TW; c.height = TH;
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(im, 0, 0, TW, TH);
      const d = g.getImageData(0, 0, TW, TH), px = d.data;
      const isBg = i => px[i] > 232 && px[i + 1] > 228 && px[i + 2] > 220;
      const seen = new Uint8Array(TW * TH), stack = [];
      for (let x = 0; x < TW; x++) stack.push(x, (TH - 1) * TW + x);
      for (let y = 0; y < TH; y++) stack.push(y * TW, y * TW + TW - 1);
      while (stack.length) {
        const p = stack.pop();
        if (seen[p]) continue; seen[p] = 1;
        if (!isBg(p * 4)) continue;
        px[p * 4 + 3] = 0;
        const x = p % TW, y = (p / TW) | 0;
        if (x > 0) stack.push(p - 1); if (x < TW - 1) stack.push(p + 1);
        if (y > 0) stack.push(p - TW); if (y < TH - 1) stack.push(p + TW);
      }
      // 软化边缘：与透明像素相邻的浅色像素半透明
      for (let p = 0; p < TW * TH; p++) {
        if (px[p * 4 + 3] === 0) continue;
        const x = p % TW, y = (p / TW) | 0;
        const nb = [p - 1, p + 1, p - TW, p + TW].filter(q => q >= 0 && q < TW * TH && (q % TW !== 0 || x !== TW - 1));
        if (nb.some(q => px[q * 4 + 3] === 0) && px[p * 4] > 200) px[p * 4 + 3] = 110;
      }
      g.putImageData(d, 0, 0);
      mascot.img = c; mascot.w = TW; mascot.h = TH;
      // 五官位置（相对原图比例），用来叠加眼皮、嘴型、腮红
      const A = MASCOT_RIG;
      const sample = (x, y) => { // 取一小块平均色，叠加层用原图自己的颜色，接缝不明显
        let r = 0, g_ = 0, b = 0, n = 0;
        for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
          const i = ((Math.round(y * TH) + dy) * TW + Math.round(x * TW) + dx) * 4;
          if (px[i + 3] > 200) { r += px[i]; g_ += px[i + 1]; b += px[i + 2]; n++; }
        }
        return n ? `rgb(${r / n | 0},${g_ / n | 0},${b / n | 0})` : '#6d93bb';
      };
      mascot.eyes = A.eyes.map(e => ({ ...e, lid: sample(e.lx, e.ly) }));
      mascot.mouth = { ...A.mouth, skin: sample(A.mouth.sx, A.mouth.sy) };
      // 头身分层：头可以独立转、点、歪；身体层把头的位置挖掉，脖子处留一段重叠防止露缝
      const head = document.createElement('canvas'); head.width = TW; head.height = TH;
      const hg = head.getContext('2d'); hg.drawImage(c, 0, 0);
      hg.globalCompositeOperation = 'destination-in';
      const gr = hg.createLinearGradient(0, A.cutY * TH, 0, (A.cutY + A.fade) * TH);
      gr.addColorStop(0, '#000'); gr.addColorStop(1, 'rgba(0,0,0,0)');
      hg.fillStyle = gr; hg.fillRect(0, 0, A.cutX * TW, (A.cutY + A.fade) * TH);
      const body = document.createElement('canvas'); body.width = TW; body.height = TH;
      const bg = body.getContext('2d'); bg.drawImage(c, 0, 0);
      bg.globalCompositeOperation = 'destination-out';
      bg.fillRect(0, 0, A.cutX * TW, (A.cutY - 0.01) * TH);
      mascot.head = head; mascot.body = body;
      $('#startImg').src = c.toDataURL();
      res();
    };
    im.src = 'assets/lanya-src.webp';
  });
}

// ---------- 帽兜素材：抠白底 + 自动测量轮廓（换素材不用改代码） ----------
// 测量：脸部开口宽度（用来贴合脸宽）、帽檐下沿（对齐额头）、帽顶、外轮廓（积雪形状）、护耳切分线与转轴
const HOOD = { img: null };
function loadHood() {
  return new Promise(res => {
    const im = new Image();
    im.onload = () => {
      const TW = 600, TH = Math.round(im.height * TW / im.width);
      const c = document.createElement('canvas'); c.width = TW; c.height = TH;
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(im, 0, 0, TW, TH);
      const d = g.getImageData(0, 0, TW, TH), px = d.data;
      const isBg = i => px[i] > 225 && px[i + 1] > 225 && px[i + 2] > 225;
      const seen = new Uint8Array(TW * TH), stack = [];
      for (let x = 0; x < TW; x++) stack.push(x, (TH - 1) * TW + x);
      for (let y = 0; y < TH; y++) stack.push(y * TW, y * TW + TW - 1);
      while (stack.length) {
        const p = stack.pop(); if (seen[p]) continue; seen[p] = 1;
        if (!isBg(p * 4)) continue; px[p * 4 + 3] = 0;
        const x = p % TW, y = (p / TW) | 0;
        if (x > 0) stack.push(p - 1); if (x < TW - 1) stack.push(p + 1);
        if (y > 0) stack.push(p - TW); if (y < TH - 1) stack.push(p + TW);
      }
      for (let p = 0; p < TW * TH; p++) { // 毛边软化
        if (!px[p * 4 + 3]) continue;
        if ([p - 1, p + 1, p - TW, p + TW].some(q => q >= 0 && q < TW * TH && !px[q * 4 + 3]) && px[p * 4] > 170) px[p * 4 + 3] = 120;
      }
      g.putImageData(d, 0, 0);
      // 只认连续 ≥8 像素的实体，忽略开口里零星的灰色噪点
      const op = (x, y) => x >= 0 && y >= 0 && x < TW && y < TH && px[(y * TW + x) * 4 + 3] > 0;
      const solidX = (x, y, dx) => { for (let k = 0; k < 8; k++) if (!op(x + k * dx, y)) return false; return true; };
      const solidY = (x, y) => { for (let k = 0; k < 8; k++) if (!op(x, y + k)) return false; return true; };
      const scanX = (y, from, dx, wantSolid) => { let x = from; while (x >= 0 && x < TW && (wantSolid ? !solidX(x, y, dx) : op(x, y))) x += dx; return x; };
      // 左右护耳：从外往里扫到第一段实体，再扫到实体结束 = 开口边缘
      const row = Math.round(TH * 0.62);
      const flapLo = scanX(row, 0, 1, true), innerL = scanX(row, flapLo, 1, false);
      const flapRo = scanX(row, TW - 1, -1, true), innerR = scanX(row, flapRo, -1, false);
      const mid = Math.round((innerL + innerR) / 2);
      let domeTop = 0; while (domeTop < TH && !solidY(mid, domeTop)) domeTop++;
      let brimY = domeTop; while (brimY < TH && op(mid, brimY)) brimY++;
      const outerL = scanX(brimY - 4, 0, 1, true), outerR = scanX(brimY - 4, TW - 1, -1, true);
      const cutY = Math.round(brimY + (TH - brimY) * 0.28);
      const a = scanX(cutY, 0, 1, true), b = scanX(cutY, a, 1, false);
      const e = scanX(cutY, TW - 1, -1, true), f = scanX(cutY, e, -1, false);
      Object.assign(HOOD, { img: c, w: TW, h: TH, cx: (innerL + innerR) / 2, domeTop, brimY, innerL, innerR, outerL, outerR, cutY, pivL: (a + b) / 2, pivR: (e + f) / 2 });
      res();
    };
    im.onerror = () => res(); // 素材缺失时回退到代码绘制的帽兜
    im.src = 'assets/hood.webp';
  });
}
// ---------- 分层素材（9 张）：抠白底 → 裁到内容边界 → 自动测量锚点 ----------
// PARTS 定义见下方 STYLE_CFG
function cutout(src, TW) {
  return new Promise(res => {
    const im = new Image();
    im.onload = () => {
      const TH = Math.round(im.height * TW / im.width);
      const c = document.createElement('canvas'); c.width = TW; c.height = TH;
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(im, 0, 0, TW, TH);
      const d = g.getImageData(0, 0, TW, TH), px = d.data, N = TW * TH;
      const isBg = i => px[i] > 228 && px[i + 1] > 228 && px[i + 2] > 228;
      const seen = new Uint8Array(N), st = [];
      for (let x = 0; x < TW; x++) st.push(x, (TH - 1) * TW + x);
      for (let y = 0; y < TH; y++) st.push(y * TW, y * TW + TW - 1);
      while (st.length) {
        const p = st.pop(); if (seen[p]) continue; seen[p] = 1;
        if (!isBg(p * 4)) continue; px[p * 4 + 3] = 0;
        const x = p % TW;
        if (x > 0) st.push(p - 1); if (x < TW - 1) st.push(p + 1);
        if (p >= TW) st.push(p - TW); if (p < N - TW) st.push(p + TW);
      }
      for (let p = 0; p < N; p++) {
        if (!px[p * 4 + 3]) continue;
        if ([p - 1, p + 1, p - TW, p + TW].some(q => q >= 0 && q < N && !px[q * 4 + 3]) && px[p * 4] > 170) px[p * 4 + 3] = 120;
      }
      g.putImageData(d, 0, 0);
      // 内容边界：只算至少有 4 个不透明像素的行/列，排除零星噪点
      const rowN = new Uint16Array(TH), colN = new Uint16Array(TW);
      for (let y = 0; y < TH; y++) for (let x = 0; x < TW; x++) if (px[(y * TW + x) * 4 + 3]) { rowN[y]++; colN[x]++; }
      let x0 = 0, x1 = TW - 1, y0 = 0, y1 = TH - 1;
      while (x0 < x1 && colN[x0] < 4) x0++; while (x1 > x0 && colN[x1] < 4) x1--;
      while (y0 < y1 && rowN[y0] < 4) y0++; while (y1 > y0 && rowN[y1] < 4) y1--;
      const t = document.createElement('canvas'); t.width = x1 - x0 + 1; t.height = y1 - y0 + 1;
      t.getContext('2d').drawImage(c, -x0, -y0);
      res(t);
    };
    im.onerror = () => res(null);
    im.src = src;
  });
}
function alphaOf(c) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, W_ = c.width, H_ = c.height;
  return (x, y) => x >= 0 && y >= 0 && x < W_ && y < H_ && d[(y * W_ + x) * 4 + 3] > 0;
}
// 帽兜后层：从开口中心往外扫，量出脸部开口、帽檐、两条「腿」的底部（护耳挂点）。外圈有鬃毛花瓣也不受影响
function measureBack(c) {
  const TW = c.width, TH = c.height, op = alphaOf(c);
  const solid = (x, y, dx) => { for (let k = 0; k < 6; k++) if (!op(x + k * dx, y)) return false; return true; };
  const scan = (y, from, dx, wantSolid) => { let x = from; while (x >= 0 && x < TW && (wantSolid ? !solid(x, y, dx) : op(x, y))) x += dx; return x; };
  const row = Math.round(TH * 0.8), mid0 = TW >> 1;
  const innerL = scan(row, mid0, -1, true), innerR = scan(row, mid0, 1, true);
  const cx = (innerL + innerR) / 2, mid = Math.round(cx);
  let brimY = TH - 1; while (brimY > 0 && !op(mid, brimY)) brimY--; // 从下往上扫到拱顶 = 帽檐
  const bot = TH - 4;
  const b = scan(bot, mid, -1, true), a = scan(bot, b, -1, false);
  const f = scan(bot, mid, 1, true), e = scan(bot, f, 1, false);
  return { img: c, w: TW, h: TH, cx, domeTop: 0, brimY, innerL, innerR, outerL: 0, outerR: TW - 1, legL: [a, b], legR: [f, e] };
}
function topSpan(c) { // 护耳顶部（挂点）宽度与中点
  const op = alphaOf(c), y = 3; let a = 0; while (a < c.width && !op(a, y)) a++; let b = c.width - 1; while (b > a && !op(b, y)) b--;
  return { w: Math.max(1, b - a), mid: (a + b) / 2 };
}
function bottomAtCenter(c) { const op = alphaOf(c), m = c.width >> 1; let y = c.height - 1; while (y > 0 && !op(m, y)) y--; return y; }

// 每款帽兜的组装比例（单位：脸部开口宽 / 帽顶高），素材换了只需微调这里
const STYLE_CFG = {
  plush: {
    name: '绒绒龙角帽', icon: '🧸', dir: 'parts',
    frontW: 1.25,                 // 前沿宽 = 开口宽 × 1.25
    hornX: 0.32, hornY: 0.6,      // 龙角根部：离中线 0.32 开口宽，帽檐上方 0.6 帽顶高
    hornH: 0.85, hornA: [0.8, 0.85], // 龙角高 = 帽顶高 × 0.85；根部在素材里的位置（左角）
    flapLen: 0.6,                 // 护耳长 = 脸长 × 0.6
  },
  ornate: {
    name: '岚芽华冠', icon: '👑', dir: 'ornate',
    frontW: 1.14, hornX: 0.34, hornY: 0.5, hornH: 0.83, hornA: [0.74, 0.91], flapLen: 0.62,
    whisker: { x: 0.56, y: 0.13, w: 0.44, a: [0.97, 0.04] }, // 龙须根部位置、长度、根部在素材里的位置（左须）
  },
};
const STYLES = {};
const PARTS = { ok: false }; // 共用的身体层（领口、肩部毛边）
async function loadStyle(key) {
  const C = STYLE_CFG[key];
  const names = ['hood_back', 'hood_front', 'earflap_image_left', 'earflap_image_right', 'horn_image_left', 'horn_image_right'];
  if (C.whisker) names.push('whisker_image_left', 'whisker_image_right');
  const cs = await Promise.all(names.map(n => cutout(`assets/${C.dir}/${n}.png`, 600)));
  if (cs.some(c => !c)) return;
  const [back, front, flL, flR, hnL, hnR, whL, whR] = cs;
  STYLES[key] = {
    C, back: measureBack(back), front: { img: front, botC: bottomAtCenter(front) },
    flapL: { img: flL, ...topSpan(flL) }, flapR: { img: flR, ...topSpan(flR) },
    hornL: hnL, hornR: hnR, whL, whR,
  };
}
async function loadParts() {
  const [body] = await Promise.all([
    Promise.all(['collar', 'shoulder_trim_image_left', 'shoulder_trim_image_right'].map(n => cutout(`assets/parts/${n}.png`, 600))),
    ...Object.keys(STYLE_CFG).map(loadStyle),
  ]);
  if (body.some(c => !c) || !Object.keys(STYLES).length) return;
  Object.assign(PARTS, { ok: true, collar: body[0], trimL: body[1], trimR: body[2] });
  if (!STYLES[S.style]) S.style = Object.keys(STYLES)[0];
}
const curStyle = () => STYLES[S.style] || Object.values(STYLES)[0];
const Hd = () => PARTS.ok ? curStyle().back : HOOD;
function hoodScale() { const h_ = Hd(); return F.w * CFG.hoodScale / (h_.innerR - h_.innerL); }
function hoodOrigin(s) { const h_ = Hd(); return { x: -h_.cx * s, y: -F.h * CFG.hoodBrim - h_.brimY * s }; }

// 身体层：领口 + 两肩祥云毛边（跟随位置，不随头部旋转）
function drawBody(a) {
  const P = PARTS, { w, h } = F;
  ctx.save(); ctx.globalAlpha = a;
  for (const side of [-1, 1]) {
    // 卷云端落在肩头，尾巴旋转到沿肩线往领口方向抬起
    const t = side < 0 ? P.trimL : P.trimR, tw = w * CFG.trimW, ts = tw / t.width, th = t.height * ts;
    const ax = F.cx + side * 1.22 * w, ay = F.cy + shoulderY(side, side * 1.22 * w) - 0.06 * h;
    ctx.save(); ctx.translate(ax, ay); ctx.rotate(side * -0.55);
    ctx.drawImage(t, -(side < 0 ? 0.1 : 0.9) * tw, -0.35 * th, tw, th);
    ctx.restore();
  }
  const chin = toScreen(0, 0.5 * h), cw = w * CFG.collarW, csc = cw / P.collar.width;
  ctx.drawImage(P.collar, chin.x - cw / 2, chin.y - 0.1 * h, cw, P.collar.height * csc);
  ctx.restore();
}
// 头部层：护耳 → 帽兜后层 → 龙须 → 龙角 → 前沿（花钿）
function drawParts(now) {
  const P = curStyle(), C = P.C, B = P.back, s = hoodScale(), o = hoodOrigin(s), pop = S.outfitT < 1 ? easeOutBack(S.outfitT) : 1;
  drawBody(Math.min(1, S.outfitT * 2));
  ctx.save(); ctx.translate(F.cx, F.cy); ctx.rotate(F.roll); ctx.scale(pop, pop);
  const openW = (B.innerR - B.innerL) * s, cx = o.x + B.cx * s, brim = o.y + B.brimY * s, domeH = (B.brimY - B.domeTop) * s;
  for (const side of [-1, 1]) {
    const leg = side < 0 ? B.legL : B.legR, fl = side < 0 ? P.flapL : P.flapR;
    const fs = F.h * C.flapLen / fl.img.height; // 按护耳长度缩放（顶部可能是尖角，不能按顶宽）
    ctx.save(); ctx.translate(o.x + (leg[0] + leg[1]) / 2 * s, o.y + (B.h - 10) * s); ctx.rotate(FL[side].a);
    ctx.drawImage(fl.img, -fl.mid * fs, 0, fl.img.width * fs, fl.img.height * fs);
    ctx.restore();
  }
  ctx.drawImage(B.img, o.x, o.y, B.w * s, B.h * s);
  if (P.whL) {
    const Wc = C.whisker;
    for (const side of [-1, 1]) {
      const wh = side < 0 ? P.whL : P.whR, ww = openW * Wc.w, ws = ww / wh.width, ax = side < 0 ? Wc.a[0] : 1 - Wc.a[0];
      ctx.save(); ctx.translate(cx + side * openW * Wc.x, brim + domeH * Wc.y); ctx.rotate(WH[side].a);
      ctx.drawImage(wh, -ax * ww, -Wc.a[1] * wh.height * ws, ww, wh.height * ws);
      ctx.restore();
    }
  }
  for (const side of [-1, 1]) {
    const hn = side < 0 ? P.hornL : P.hornR, hs = domeH * C.hornH / hn.height, ax = side < 0 ? C.hornA[0] : 1 - C.hornA[0];
    ctx.save(); ctx.translate(cx + side * openW * C.hornX, brim - domeH * C.hornY);
    ctx.rotate(side * (Math.sin(now / 900) * 0.035 + S.hornKick * 0.25));
    ctx.drawImage(hn, -ax * hn.width * hs, -C.hornA[1] * hn.height * hs, hn.width * hs, hn.height * hs);
    ctx.restore();
  }
  const fw = openW * C.frontW, fsc = fw / P.front.img.width;
  ctx.drawImage(P.front.img, cx - fw / 2, brim + 0.03 * F.h - P.front.botC * fsc, fw, P.front.img.height * fsc);
  ctx.restore();
}

// 护耳：挂在帽檐下的两个单摆。目标角度 = -歪头角度（重力让它保持下垂），头部加速度 / 转头让它甩起来
const FL = { '-1': { a: 0, v: 0 }, '1': { a: 0, v: 0 }, pcx: null, vx: 0, pvx: 0, pyaw: 0, yv: 0, pyv: 0 };
function updateFlaps(dt) {
  if (FL.pcx === null) { FL.pcx = F.cx; FL.pyaw = F.yaw; }
  FL.vx = lerp(FL.vx, (F.cx - FL.pcx) / dt, 0.35); FL.pcx = F.cx;
  const ax = (FL.vx - FL.pvx) / dt; FL.pvx = FL.vx;
  FL.yv = lerp(FL.yv, (F.yaw - FL.pyaw) / dt, 0.35); FL.pyaw = F.yaw;
  const ya = (FL.yv - FL.pyv) / dt; FL.pyv = FL.yv;
  for (const side of [-1, 1]) {
    const f = FL[side];
    const acc = -55 * (f.a + F.roll) - 5 * f.v + clamp(ax / (F.w || 1), -120, 120) * 0.25 + clamp(ya, -300, 300) * 0.05;
    f.v += acc * dt; f.a = clamp(f.a + f.v * dt, -0.7, 0.7);
    // 龙须：更软、更容易被甩动，只部分受重力（本身有弹性）
    const k = WH[side];
    const acc2 = -28 * (k.a + F.roll * 0.5) - 3 * k.v + clamp(ax / (F.w || 1), -120, 120) * 0.4 + clamp(ya, -300, 300) * 0.08 + Math.sin(performance.now() / 650 + side) * 0.6;
    k.v += acc2 * dt; k.a = clamp(k.a + k.v * dt, -0.6, 0.6);
  }
}
const WH = { '-1': { a: 0, v: 0 }, '1': { a: 0, v: 0 } };
function drawHoodImg() {
  const s = hoodScale(), o = hoodOrigin(s), pop = S.outfitT < 1 ? easeOutBack(S.outfitT) : 1, H_ = HOOD;
  ctx.save(); ctx.translate(F.cx, F.cy); ctx.rotate(F.roll); ctx.scale(pop, pop);
  for (const side of [-1, 1]) {
    const pv = side < 0 ? H_.pivL : H_.pivR, sx = side < 0 ? 0 : H_.cx, sw = side < 0 ? H_.cx : H_.w - H_.cx, sy = H_.cutY - 10;
    ctx.save(); ctx.translate(o.x + pv * s, o.y + H_.cutY * s); ctx.rotate(FL[side].a);
    ctx.drawImage(H_.img, sx, sy, sw, H_.h - sy, (sx - pv) * s, (sy - H_.cutY) * s, sw * s, (H_.h - sy) * s);
    ctx.restore();
  }
  ctx.drawImage(H_.img, 0, 0, H_.w, H_.cutY, o.x, o.y, H_.w * s, H_.cutY * s);
  ctx.restore();
}

// ---------- 雪花精灵（预渲染，绘制时只 drawImage，省性能） ----------
function makeSprite(size, fn) { const c = document.createElement('canvas'); c.width = c.height = size; fn(c.getContext('2d'), size); return c; }
const SPR_DOT = makeSprite(32, (g, s) => {
  const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(.45, 'rgba(255,255,255,.85)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, s, s);
});
const SPR_CRYSTAL = makeSprite(64, (g, s) => {
  g.translate(s / 2, s / 2); g.strokeStyle = 'rgba(255,255,255,.95)'; g.lineCap = 'round';
  g.shadowColor = 'rgba(190,220,255,.9)'; g.shadowBlur = 6;
  for (let i = 0; i < 6; i++) {
    g.save(); g.rotate(i * TAU / 6);
    g.lineWidth = 3; g.beginPath(); g.moveTo(0, 0); g.lineTo(0, -26); g.stroke();
    g.lineWidth = 2; g.beginPath(); g.moveTo(0, -12); g.lineTo(-7, -19); g.moveTo(0, -12); g.lineTo(7, -19);
    g.moveTo(0, -19); g.lineTo(-5, -24); g.moveTo(0, -19); g.lineTo(5, -24); g.stroke();
    g.restore();
  }
});
const SPR_PILE = makeSprite(48, (g, s) => {
  const gr = g.createRadialGradient(s / 2, s * .45, 0, s / 2, s / 2, s / 2);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(.6, 'rgba(240,247,255,.95)'); gr.addColorStop(1, 'rgba(220,235,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, s, s);
});

// ---------- 状态 ----------
const S = {
  mode: 'idle',          // idle | cam | mock
  outfit: false, outfitT: 0,
  giftUntil: 0, lastGift: 0, combo: 0, hornKick: 0, style: "plush",
  hud: false, fps: 60, detMs: 0,
  lastTrigger: '—',
};
const F = { present: false, seen: 0, cx: 0, cy: 0, w: 0, h: 0, roll: 0, yaw: 0, jaw: 0, blink: 0, smile: 0, mx: 0, my: 0,
  pitch: 0, brow: 0, frown: 0, pucker: 0, puff: 0, squint: 0 };
const flakes = [];   // 飘落 / 飞散的雪
const settled = [];  // 积雪 {kind:'hood'|'sh', a, lay, side, r}
const hoodPile = new Array(18).fill(0);
const shPile = { '-1': new Array(8).fill(0), '1': new Array(8).fill(0) };
const rings = [];    // 龙吟冲击波
const bursts = [];   // 金色火花
const bubbles = [];  // 岚芽对话气泡
let shake = 0;       // 屏幕震动

// ---------- 人脸追踪 ----------
let tracker = null, poser = null, lastVT = -1, poseN = 0;
async function initTracker() {
  status('正在加载人脸和肩膀追踪模型…');
  const { FilesetResolver, FaceLandmarker, PoseLandmarker } = await import(MP_URL);
  const files = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = d => ({
    baseOptions: { modelAssetPath: MP_MODEL, delegate: d },
    runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: false,
  });
  const popts = d => ({ baseOptions: { modelAssetPath: MP_POSE, delegate: d }, runningMode: 'VIDEO', numPoses: 1 });
  const loadPose = async () => {
    try { poser = await PoseLandmarker.createFromOptions(files, popts('GPU')); }
    catch { try { poser = await PoseLandmarker.createFromOptions(files, popts('CPU')); } catch (e) { console.warn('姿态模型加载失败，肩膀改用估算', e); } }
  };
  const loadFace = async () => {
    try { tracker = await FaceLandmarker.createFromOptions(files, opts('GPU')); }
    catch { tracker = await FaceLandmarker.createFromOptions(files, opts('CPU')); }
  };
  await Promise.all([loadFace(), loadPose()]);
}
// 肩膀：姿态模型 11/12 号点（画面左右按屏幕坐标区分）。肩膀出画、置信度低时退回按脸估算
const SH = { ok: false, src: '估算', seen: 0, L: null, R: null };
function handlePose(res, now) {
  const P = res.landmarks && res.landmarks[0];
  if (!P) return;
  const a = P[11], b = P[12], vis = q => q.visibility === undefined ? 1 : q.visibility;
  if (Math.min(vis(a), vis(b)) < 0.5 || a.y > 0.98 || b.y > 0.98) return;
  const p = mapPt(a), q = mapPt(b), l = p.x < q.x ? p : q, r = p.x < q.x ? q : p;
  const k = SH.ok ? 0.45 : 1;
  SH.L = SH.L && SH.ok ? { x: lerp(SH.L.x, l.x, k), y: lerp(SH.L.y, l.y, k) } : l;
  SH.R = SH.R && SH.ok ? { x: lerp(SH.R.x, r.x, k), y: lerp(SH.R.y, r.y, k) } : r;
  SH.ok = true; SH.src = '姿态追踪'; SH.seen = now;
}

function mapPt(p) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const sc = Math.max(W / vw, H / vh), ox = (W - vw * sc) / 2, oy = (H - vh * sc) / 2;
  return { x: W - (p.x * vw * sc + ox), y: p.y * vh * sc + oy }; // 镜像
}

function handleResult(res, now) {
  if (!res.faceLandmarks || !res.faceLandmarks.length) return;
  const L = res.faceLandmarks[0], P = i => mapPt(L[i]);
  const a = P(234), b = P(454), top = P(10), chin = P(152), eL = P(263), eR = P(33), nose = P(1), m1 = P(13), m2 = P(14), br = P(168);
  const bs = {};
  if (res.faceBlendshapes && res.faceBlendshapes[0]) for (const c of res.faceBlendshapes[0].categories) bs[c.categoryName] = c.score;
  const w = Math.hypot(a.x - b.x, a.y - b.y), h = Math.hypot(top.x - chin.x, top.y - chin.y);
  // 点头 / 抬头：鼻尖沿「额头→鼻梁」方向的投影。用鼻梁而不是下巴，张嘴说话不会被误当成点头
  const ax = br.x - top.x, ay = br.y - top.y, L2 = ax * ax + ay * ay || 1;
  const pitch = ((nose.x - br.x) * ax + (nose.y - br.y) * ay) / L2;
  const avg = (p, q) => ((bs[p] || 0) + (bs[q] || 0)) / 2;
  feedFace({
    cx: (top.x + chin.x) / 2, cy: (top.y + chin.y) / 2, w, h,
    roll: Math.atan2(eR.y - eL.y, eR.x - eL.x),
    yaw: (nose.x - (a.x + b.x) / 2) / w * 2,
    jaw: bs.jawOpen || 0,
    blink: ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0)) / 2,
    smile: ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2,
    pitch,
    brow: Math.max(bs.browInnerUp || 0, avg('browOuterUpLeft', 'browOuterUpRight')),
    frown: avg('browDownLeft', 'browDownRight'),
    pucker: bs.mouthPucker || 0, puff: bs.cheekPuff || 0,
    squint: avg('eyeSquintLeft', 'eyeSquintRight'),
    mx: (m1.x + m2.x) / 2, my: (m1.y + m2.y) / 2,
  }, now);
}

function feedFace(r, now) {
  const k = F.present ? 0.55 : 1; // 位置做轻度平滑，抑制抖动
  for (const key of ['cx', 'cy', 'w', 'h', 'roll', 'mx', 'my']) F[key] = lerp(F[key], r[key], k);
  F.yaw = r.yaw; F.jaw = r.jaw; F.blink = r.blink; F.smile = r.smile;
  for (const key of ['brow', 'frown', 'pucker', 'puff', 'squint']) F[key] = r[key] || 0;
  // 俯仰用自适应基线（约 3 秒），每个人的脸型、摄像头角度不同也能对准
  const p = r.pitch || 0;
  F.p0 = F.p0 === undefined ? p : lerp(F.p0, p, 0.01);
  F.pitch = lerp(F.pitch, p - F.p0, k);
  F.present = true; F.seen = now;
  triggers(now);
}

// ---------- 触发器（带防误触） ----------
const T = { jawSince: 0, lastRoar: 0, lastShake: 0, lastSmile: 0, smileOn: false, sh: { ext: null, dir: 1, rev: [] } };
function triggers(now) {
  // 龙吟：张大嘴并保持
  if (F.jaw > CFG.roarJaw) {
    if (!T.jawSince) T.jawSince = now;
    if (now - T.jawSince > CFG.roarHoldMs && now - T.lastRoar > CFG.roarCooldown) { T.lastRoar = now; roar(); }
  } else T.jawSince = 0;
  // 摇头：带迟滞的往返计数，普通转头看评论不会触发
  const sh = T.sh, y = F.yaw;
  if (sh.ext === null) sh.ext = y;
  if (sh.dir >= 0 && y > sh.ext) sh.ext = y;
  if (sh.dir <= 0 && y < sh.ext) sh.ext = y;
  if (sh.dir >= 0 && sh.ext - y > CFG.shakeThr) { sh.rev.push(now); sh.dir = -1; sh.ext = y; }
  else if (sh.dir <= 0 && y - sh.ext > CFG.shakeThr) { sh.rev.push(now); sh.dir = 1; sh.ext = y; }
  sh.rev = sh.rev.filter(t => now - t < CFG.shakeWindow);
  if (sh.rev.length >= CFG.shakeRev && now - T.lastShake > CFG.shakeCooldown) { sh.rev = []; T.lastShake = now; shakeOff(); }
  // 微笑：上升沿触发一次蹦跶
  const on = F.smile > CFG.smileThr;
  if (on && !T.smileOn && now - T.lastSmile > 700) { T.lastSmile = now; M.hopV = -9; say('嘿嘿～', 900); S.lastTrigger = '微笑 → 岚芽蹦跶'; }
  T.smileOn = on;
  mascotReact(now);
  perchReact(now);
}

// ---------- 演示模式（无摄像头时用鼠标/按键模拟一张脸） ----------
const MK = { x: 0, y: 0, roll: 0, rollT: 0, shakeUntil: 0, roarUntil: 0, blinkUntil: 0, smileUntil: 0,
  nodUntil: 0, lookUntil: 0, talkUntil: 0, kissUntil: 0, browUntil: 0, frownUntil: 0, puffUntil: 0 };
function mockFace(now) {
  if (!MK.x) { MK.x = W / 2; MK.y = H * 0.4; }
  MK.roll = lerp(MK.roll, MK.rollT, 0.12);
  const w = W * 0.34;
  const shaking = now < MK.shakeUntil;
  const yaw = shaking ? Math.sin(now / 1000 * 26) * 0.4 : 0;
  const dx = shaking ? Math.sin(now / 1000 * 26) * w * 0.12 : 0;
  const on = u => now < u;
  // 转头看岚芽：1.6 秒内转过去、停一下、再转回来（只有一次往返，不会被当成摇头）
  const look = on(MK.lookUntil) ? -0.45 * Math.min(1, Math.sin((1 - (MK.lookUntil - now) / 1600) * Math.PI) * 1.6) : 0;
  const nod = on(MK.nodUntil) ? Math.sin((MK.nodUntil - now) / 1000 * 15) * 0.13 : 0;
  const talk = on(MK.talkUntil) ? 0.06 + 0.3 * Math.abs(Math.sin(now / 1000 * 11) * Math.sin(now / 1000 * 4.3)) : 0;
  feedFace({
    cx: MK.x + dx, cy: MK.y, w, h: w * 1.22, roll: MK.roll, yaw: yaw + look, pitch: nod,
    jaw: on(MK.roarUntil) ? 0.9 : Math.max(0.05, talk), blink: on(MK.blinkUntil) ? 0.9 : 0,
    smile: on(MK.smileUntil) ? 0.9 : 0.1,
    pucker: on(MK.kissUntil) ? 0.85 : 0.05, brow: on(MK.browUntil) ? 0.85 : 0.05,
    frown: on(MK.frownUntil) ? 0.7 : 0.02, puff: on(MK.puffUntil) ? 0.8 : 0.02, squint: on(MK.frownUntil) ? 0.4 : 0,
    mx: MK.x + dx - Math.sin(MK.roll) * w * 0.38, my: MK.y + Math.cos(MK.roll) * w * 0.38,
  }, now);
  // 模拟姿态模型输出：假人身体的肩关节
  SH.ok = true; SH.src = '姿态（模拟）'; SH.seen = now;
  SH.L = { x: F.cx - 1.05 * F.w, y: F.cy + 1.21 * F.h }; SH.R = { x: F.cx + 1.05 * F.w, y: F.cy + 1.21 * F.h };
}
function mockAct(k) {
  const now = performance.now();
  if (k === 'shake') MK.shakeUntil = now + 900;
  if (k === 'roar') MK.roarUntil = now + 650;
  if (k === 'blink') MK.blinkUntil = now + 180;
  if (k === 'smile') MK.smileUntil = now + 500;
  if (k === 'tilt') { MK.tiltStep = ((MK.tiltStep || 0) + 1) % 4; MK.rollT = [0, 0.32, 0, -0.32][MK.tiltStep]; } // 右歪 → 回正 → 左歪 → 回正
  if (k === 'nod') MK.nodUntil = now + 900;
  if (k === 'look') MK.lookUntil = now + 1600;
  if (k === 'talk') MK.talkUntil = now + 2500;
  if (k === 'kiss') MK.kissUntil = now + 1400;
  if (k === 'brow') MK.browUntil = now + 700;
  if (k === 'frown') MK.frownUntil = now + 1300;
  if (k === 'puff') MK.puffUntil = now + 1500;
}
function drawMockFace() {
  const { cx, cy, w, h, roll, jaw, blink, yaw, pitch, brow, frown, pucker, puff, smile } = F;
  ctx.save(); ctx.translate(cx, cy);
  ctx.fillStyle = '#2a2f40'; ctx.beginPath(); ctx.ellipse(0, h * 1.75, w * 1.5, h * 0.9, 0, Math.PI, TAU); ctx.fill();
  ctx.fillStyle = '#e9c6a8'; ctx.fillRect(-w * 0.16, h * 0.4, w * 0.32, h * 0.55);
  ctx.rotate(roll);
  ctx.beginPath(); ctx.ellipse(0, 0, w * 0.5 * (1 + puff * 0.06), h * 0.55, 0, 0, TAU); ctx.fill();
  const ox = yaw * w * 0.3, oy = pitch * h * 1.2; // 五官随转头 / 点头平移
  ctx.fillStyle = '#3a2a22'; ctx.strokeStyle = '#3a2a22'; ctx.lineWidth = w * 0.025; ctx.lineCap = 'round';
  for (const s of [-1, 1]) {
    ctx.beginPath(); ctx.ellipse(ox + s * w * 0.18, oy - h * 0.05, w * 0.05, w * 0.05 * (1 - blink * 0.9), 0, 0, TAU); ctx.fill();
    const by = oy - h * 0.17 - brow * h * 0.06;
    ctx.beginPath(); ctx.moveTo(ox + s * w * 0.1, by + frown * h * 0.05); ctx.lineTo(ox + s * w * 0.27, by - frown * h * 0.02); ctx.stroke();
  }
  if (puff > 0.3) { ctx.fillStyle = 'rgba(240,120,120,.35)'; for (const s of [-1, 1]) { ctx.beginPath(); ctx.arc(ox + s * w * 0.3, oy + h * 0.15, w * 0.1, 0, TAU); ctx.fill(); } }
  ctx.fillStyle = '#9c3a3a';
  if (pucker > 0.4) { ctx.beginPath(); ctx.arc(ox, oy + h * 0.28, w * 0.05, 0, TAU); ctx.fill(); }
  else if (smile > 0.5 && jaw < 0.3) { ctx.strokeStyle = '#9c3a3a'; ctx.beginPath(); ctx.arc(ox, oy + h * 0.2, w * 0.14, 0.4, Math.PI - 0.4); ctx.stroke(); }
  else { ctx.beginPath(); ctx.ellipse(ox, oy + h * 0.28, w * 0.12, w * 0.02 + jaw * w * 0.1, 0, 0, TAU); ctx.fill(); }
  ctx.restore();
}

// ---------- 动作效果 ----------
function sc() { return F.w ? F.w / 200 : W / 600; }
function roar() {
  S.lastTrigger = '张嘴保持 → 龙吟震雪';
  const ox = F.mx, oy = F.my, s = sc();
  rings.push({ x: ox, y: oy, t: 0 });
  S.hornKick = 1; // 龙吟时龙角向外一抖
  shake = 0.35;
  M.hopV = PM.at === 'top' && S.outfit ? -16 : -6; say('嗷呜～！', 900);
  // 积雪全部震飞
  for (const p of settled.splice(0)) {
    const q = settledPos(p); const dx = q.x - ox, dy = q.y - oy, d = Math.hypot(dx, dy) || 1;
    spawnDebris(q.x, q.y, dx / d * rand(700, 1100) * s, dy / d * rand(700, 1100) * s - 200 * s, q.r, d / (1400 * s));
  }
  hoodPile.fill(0); shPile['-1'].fill(0); shPile['1'].fill(0);
  // 空中的雪：按距离延迟吹开，形成波纹感
  for (const f of flakes) {
    if (f.debris) continue;
    const dx = f.x - ox, dy = f.y - oy, d = Math.hypot(dx, dy) || 1;
    f.blowAt = performance.now() + d / (1400 * s) * 1000;
    f.bvx = dx / d * rand(500, 900) * s; f.bvy = dy / d * rand(500, 900) * s;
  }
}
function shakeOff() {
  S.lastTrigger = '摇头 → 甩飞积雪';
  const s = sc(), dir = Math.sign(F.yaw) || 1;
  for (const p of settled.splice(0)) {
    const q = settledPos(p), side = Math.sign(q.x - F.cx) || dir;
    spawnDebris(q.x, q.y, side * rand(350, 900) * s, -rand(250, 650) * s, q.r, 0);
  }
  hoodPile.fill(0); shPile['-1'].fill(0); shPile['1'].fill(0);
  if (S.outfit) say('雪甩掉啦～', 900);
  if (canPerch() && PM.at === 'top') {
    const side = Math.random() < 0.5 ? 'L' : 'R';
    moveTo(side, 'thrown'); say('哇啊啊——', 900); S.lastTrigger = '摇头 → 积雪和岚芽一起被甩飞';
  }
}
function spawnDebris(x, y, vx, vy, r, delay) {
  if (flakes.length >= CFG.maxFlakes) flakes.shift();
  flakes.push({ x, y, vx, vy, r, rot: rand(0, TAU), vr: rand(-6, 6), debris: true, wait: delay, life: 1.6, crystal: false });
}
function gift() {
  const now = performance.now();
  S.combo = now - S.lastGift < 3000 ? S.combo + 1 : 1; S.lastGift = now;
  S.giftUntil = Math.max(S.giftUntil, now) + CFG.giftMs * (S.combo > 1 ? 0.5 : 1);
  $('#combo').textContent = 'x' + S.combo;
  const b = $('#banner'); b.classList.add('show'); clearTimeout(gift.t); gift.t = setTimeout(() => b.classList.remove('show'), 2600);
  chat('小雪', '送出了 冬日雪花 ❄️');
  M.hopV = -10; M.lookUp = 1.2; emote('heart'); setTimeout(() => emote('heart'), 200);
  say(S.outfit ? '谢谢小雪的雪花！' : '下雪啦～谢谢小雪！', 1600);
  if (canPerch() && PM.at !== 'top') setTimeout(() => { if (canPerch()) { moveTo('top', 'jump'); say('我去头顶接雪！', 1200); } }, 500);
  S.lastTrigger = '观众送礼 → 下雪';
}
function setOutfit(on) {
  S.outfit = on; S.outfitT = 0;
  $('#voteLabel').textContent = on ? '卸下装扮' : '换装投票';
  $('#btnVote').dataset.tip = on ? '卸下装扮，岚芽回到角落' : '发起观众投票，选主播的岚芽装';
  if ($('#btnStyle')) $('#btnStyle').style.display = on && Object.keys(STYLES).length > 1 ? '' : 'none';
  if (on) {
    M.fly = 0; M.from = { x: M.x, y: M.y };
    for (let i = 0; i < 40; i++) bursts.push({ x: F.cx || W / 2, y: (F.cy || H * .4) - (F.h || 200) * .6, vx: rand(-1, 1) * 420 * sc(), vy: rand(-1.2, .4) * 420 * sc(), t: 0, life: rand(.5, 1) });
    say('换好啦，我来陪你！', 1500);
    tip('换装完成 · 点「冬日雪花」模拟观众送礼，雪会积在帽兜上');
  } else {
    settled.length = 0; hoodPile.fill(0); shPile['-1'].fill(0); shPile['1'].fill(0);
    M.fly = 0; M.from = { x: M.x, y: M.y };
    tip('点右侧「换装投票」，或直接点岚芽，让观众决定主播换什么装');
  }
  ropes.forEach(r => r.init = false);
  PM.at = 'L'; PM.to = null; PM.armed = false;
}

// ---------- 积雪几何 ----------
// 帽兜外轮廓：头部局部坐标系下的椭圆（随头旋转）
function hoodGeom() {
  const { w, h } = F;
  if (PARTS.ok || HOOD.img) { // 用素材实测的帽顶 / 帽檐 / 外轮廓拟合积雪椭圆
    const h_ = Hd(), s = hoodScale(), o = hoodOrigin(s), top = o.y + h_.domeTop * s, brim = o.y + h_.brimY * s, ocy = brim + (brim - top) * 0.3;
    return { ocy, orx: (h_.outerR - h_.outerL) / 2 * s * 0.97, ory: ocy - top, icy: 0.04 * h, irx: 0.56 * w, iry: 0.66 * h };
  }
  return { ocy: -0.12 * h, orx: 0.8 * w, ory: 0.85 * h, icy: 0.04 * h, irx: 0.56 * w, iry: 0.66 * h }; }
function toLocal(x, y) { const c = Math.cos(F.roll), s = Math.sin(F.roll), dx = x - F.cx, dy = y - F.cy; return { x: dx * c + dy * s, y: -dx * s + dy * c }; }
function toScreen(lx, ly) { const c = Math.cos(F.roll), s = Math.sin(F.roll); return { x: F.cx + lx * c - ly * s, y: F.cy + lx * s + ly * c }; }
function shoulderY(side, lx) { // 肩线：优先用姿态模型的真实肩膀，否则由脸宽/脸长估算
  const { w, h } = F, x0 = 0.5 * w, x1 = 1.4 * w, y0 = 0.86 * h, y1 = 1.02 * h;
  const est = lerp(y0, y1, clamp((Math.abs(lx) - x0) / (x1 - x0), 0, 1));
  const sp = SH.ok && (side < 0 ? SH.L : SH.R);
  if (!sp) return est;
  const ox = Math.abs(sp.x - F.cx), oy = sp.y - F.cy - CFG.shLift * h; // 肩膀上沿（相对脸中心）
  if (ox < x0 + 0.1 * w) return est;
  const iy = Math.min(y0, oy - 0.04 * h); // 脖子根
  const t = (Math.abs(lx) - x0) / (ox - x0);
  return t <= 0 ? iy : t >= 1 ? oy + (t - 1) * 0.08 * h : lerp(iy, oy, t);
}
function settledPos(p) {
  if (p.kind === 'hood') {
    const g = hoodGeom(), k = 1 + p.lay * 0.05;
    const l = toScreen(Math.cos(p.a) * g.orx * k, g.ocy + Math.sin(p.a) * g.ory * k);
    return { x: l.x, y: l.y, r: p.r };
  }
  const lx = p.side * lerp(0.52, 1.38, p.a) * F.w;
  return { x: F.cx + lx, y: F.cy + shoulderY(p.side, lx) - p.lay * p.r * 0.7, r: p.r };
}
function trySettle(f) {
  if (!S.outfit || !F.present || S.outfitT < 1 || settled.length >= CFG.maxSettled) return false;
  const g = hoodGeom(), l = toLocal(f.x, f.y);
  // 帽兜
  const u = l.x / g.orx, v = (l.y - g.ocy) / g.ory;
  if (v < -0.1) {
    const a = Math.atan2(v, u), bi = clamp(Math.floor((a + Math.PI) / Math.PI * 18), 0, 17);
    const lay = hoodPile[bi];
    if (Math.hypot(u, v) <= 1 + lay * 0.05 && lay < 7) {
      if (Math.abs(Math.cos(a)) > 0.86) { f.vx += Math.sign(u) * 60 * sc(); return false; } // 太陡，滑下去
      hoodPile[bi]++; settled.push({ kind: 'hood', a: a + rand(-0.04, 0.04), lay, r: f.r * 1.5 }); return true;
    }
  }
  // 肩膀（不随头部旋转）
  const lx = f.x - F.cx, ly = f.y - F.cy, side = Math.sign(lx) || 1, ax = Math.abs(lx);
  if (ax > 0.52 * F.w && ax < 1.38 * F.w) {
    const t = (ax / F.w - 0.52) / 0.86, bi = clamp(Math.floor(t * 8), 0, 7), lay = shPile[side][bi];
    if (lay < 5 && ly >= shoulderY(side, lx) - lay * f.r * 1.05) {
      shPile[side][bi]++; settled.push({ kind: 'sh', side, a: t, lay, r: f.r * 1.5 }); return true;
    }
  }
  return false;
}

// ---------- 绳索物理（龙须 / 红丝带披帛） ----------
class Rope {
  constructor(n, grav, damp) { this.n = n; this.grav = grav; this.damp = damp; this.p = Array.from({ length: n }, () => ({ x: 0, y: 0, px: 0, py: 0 })); this.init = false; }
  step(ax, ay, dx, dy, seg, dt, stiff) {
    const p = this.p, n = this.n;
    if (!this.init) { for (let i = 0; i < n; i++) { p[i].x = p[i].px = ax + dx * seg * i; p[i].y = p[i].py = ay + dy * seg * i; } this.init = true; }
    const g = this.grav * dt * dt, wind = Math.sin(performance.now() / 700) * 30 * dt * dt;
    for (let i = 1; i < n; i++) {
      const q = p[i], vx = (q.x - q.px) * this.damp, vy = (q.y - q.py) * this.damp;
      q.px = q.x; q.py = q.y; q.x += vx + wind; q.y += vy + g;
    }
    for (let it = 0; it < 8; it++) {
      p[0].x = ax; p[0].y = ay;
      // 根部有一定硬度：前两节朝向固定方向，像真的龙须/披帛
      p[1].x = lerp(p[1].x, ax + dx * seg, stiff); p[1].y = lerp(p[1].y, ay + dy * seg, stiff);
      for (let i = 1; i < n; i++) {
        const a = p[i - 1], b = p[i], ex = b.x - a.x, ey = b.y - a.y, d = Math.hypot(ex, ey) || 1e-4, df = (d - seg) / d;
        if (i === 1) { b.x -= ex * df; b.y -= ey * df; }
        else { a.x += ex * df * .5; a.y += ey * df * .5; b.x -= ex * df * .5; b.y -= ey * df * .5; }
      }
    }
  }
}
const ropes = [new Rope(9, 520, 0.95), new Rope(9, 520, 0.95), new Rope(9, 900, 0.972), new Rope(9, 900, 0.972)];

// ---------- 岚芽挂件 ----------
const M = {
  x: 0, y: 0, vx: 0, vy: 0, rot: 0, hop: 0, hopV: 0, face: -1, fly: 1, from: null, lookUp: 0, size: 0,
  // E = 平滑后的「被模仿」表情；shy/angry/surprise = 岚芽自己的情绪（会慢慢消退）
  E: { jaw: 0, smile: 0, blink: 0, brow: 0, frown: 0, pucker: 0, puff: 0, squint: 0, yaw: 0, pitch: 0, roll: 0 },
  shy: 0, angry: 0, surprise: 0, lost: 0, nod: 0, pts: null,
};
// ---------- 岚芽在主播身上移动：左肩 / 头顶 / 右肩 ----------
// 主播的身体就是岚芽的「地形」：三个站位每帧都由追踪数据重新计算，人怎么动，岚芽都站得住
const PM = { at: 'L', to: null, from: 'L', kind: '', t: 0, dur: 0.6, rot: 0, armed: false, tiltSince: 0 };
const canPerch = () => S.outfit && F.present && S.outfitT >= 1 && M.fly >= 1 && !PM.to;
function perchPos(name) {
  const { w, h } = F, base = w * 0.95;
  if (name === 'top') { // 帽顶（用素材实测的帽兜轮廓），两只龙角中间
    const g = hoodGeom(), p = toScreen(0, g.ocy - g.ory + 0.05 * h);
    return { x: p.x, y: p.y, size: base * 0.7, face: M.face < 0 ? -1 : 1 };
  }
  const side = name === 'L' ? -1 : 1, size = base * (side < 0 ? 1 : 0.82);
  // 有真实肩膀时站在脖子和肩头中间；右侧避开直播间按钮
  const sp = SH.ok && (side < 0 ? SH.L : SH.R);
  let x = F.cx + side * (sp ? Math.max(0.75 * w, Math.abs(sp.x - F.cx) * 0.72) : 0.98 * w);
  x = side < 0 ? Math.max(x, size * 0.72) : Math.min(x, W - 64 - size * 0.5);
  return { x, y: F.cy + shoulderY(side, x - F.cx) + 0.04 * h, size, face: side < 0 ? -1 : 1 };
}
function moveTo(to, kind) {
  if (PM.to || to === PM.at) return false;
  PM.from = PM.at; PM.to = to; PM.kind = kind; PM.t = 0;
  PM.dur = { jump: 0.6, slide: 0.85, thrown: 1.0 }[kind];
  PM.start = { x: M.x, y: M.y };
  return true;
}
const bez = (a, c, b, t) => (1 - t) * (1 - t) * a + 2 * (1 - t) * t * c + t * t * b;
function updateMove(dt) {
  PM.t = Math.min(1, PM.t + dt / PM.dur);
  const e = PM.t, end = perchPos(PM.to), side = PM.to === 'R' ? 1 : PM.to === 'L' ? -1 : Math.sign(end.x - M.x) || 1;
  M.size = lerp(M.size, end.size, 0.12);
  // 起点也跟着身体走（人在动时不会「跳空」）
  const st0 = perchPos(PM.from), st = { x: lerp(PM.start.x, st0.x, Math.min(1, e * 3)), y: lerp(PM.start.y, st0.y, Math.min(1, e * 3)) };
  if (PM.kind === 'slide') { // 沿帽兜外轮廓滑下（越滑越快），滑到边缘再落到肩上
    const g = hoodGeom(), k = 1.04;
    if (e < 0.55) {
      const u = Math.pow(e / 0.55, 2), a = -Math.PI / 2 + side * u * (Math.PI / 2 - 0.15);
      const p = toScreen(Math.cos(a) * g.orx * k, g.ocy + Math.sin(a) * g.ory * k);
      M.x = p.x; M.y = p.y; PM.rot = F.roll + side * u * 0.9;
    } else {
      const a = -Math.PI / 2 + side * (Math.PI / 2 - 0.15), p = toScreen(Math.cos(a) * g.orx * k, g.ocy + Math.sin(a) * g.ory * k);
      const u = (e - 0.55) / 0.45, cx = p.x + side * 0.25 * F.w, cy = p.y - 0.12 * F.h;
      M.x = bez(p.x, cx, end.x, u); M.y = bez(p.y, cy, end.y, u); PM.rot = side * 0.9 * (1 - u);
    }
  } else if (PM.kind === 'thrown') { // 被甩飞：高抛 + 空翻一圈
    const u = 1 - Math.pow(1 - e, 2), cx = end.x + side * 0.35 * F.w, cy = Math.min(st.y, end.y) - 0.9 * F.h;
    M.x = bez(st.x, cx, end.x, u); M.y = bez(st.y, cy, end.y, u); PM.rot = side * TAU * u;
  } else { // 跳：抛物线
    const u = e < 0.5 ? 2 * e * e : 1 - Math.pow(-2 * e + 2, 2) / 2, cy = Math.min(st.y, end.y) - 0.55 * F.h;
    M.x = bez(st.x, (st.x + end.x) / 2, end.x, u); M.y = bez(st.y, cy, end.y, u); PM.rot = side * 0.25 * Math.sin(Math.PI * e);
  }
  // 朝移动方向；落地后转向主播
  const dx = end.x - st.x;
  if (Math.abs(dx) > 4) M.face = lerp(M.face, dx > 0 ? -1 : 1, 0.25);
  M.vx = M.vy = 0;
  if (e >= 1) {
    PM.at = PM.to; PM.to = null; M.hopV = -6;
    if (PM.at === 'top') { PM.armed = false; say(PM.kind === 'jump' ? '头顶视野好好～' : '上来啦！', 1000); }
    else if (PM.kind === 'thrown') { emote('q'); say('晕……', 900); }
    else say('着陆！', 700);
  }
}
// 歪头：在头顶时顺着歪的方向滑下去；在肩上时头压向岚芽 → 被挤得跳上头顶
function perchReact(now) {
  const r = F.roll;
  if (Math.abs(r) < CFG.tiltThr * 0.6) PM.armed = true; // 头回正后才接受下一次歪头，防止连续触发
  if (Math.abs(r) > CFG.perchTilt) { if (!PM.tiltSince) PM.tiltSince = now; } else PM.tiltSince = 0;
  if (!canPerch() || !PM.armed || !PM.tiltSince || now - PM.tiltSince < 350) return;
  const dir = Math.sign(r);
  if (PM.at === 'top') {
    moveTo(dir > 0 ? 'R' : 'L', 'slide'); PM.armed = false;
    say('哇——滑下去啦', 1000); S.lastTrigger = '歪头 → 岚芽从头顶滑下';
  } else if ((PM.at === 'L' && dir < 0) || (PM.at === 'R' && dir > 0)) {
    moveTo('top', 'jump'); PM.armed = false;
    say('挤到我啦！上去～', 1000); S.lastTrigger = '歪头压向岚芽 → 跳上头顶';
  }
}

function mascotTarget() {
  if (M.debugBig) return { x: W * 0.45, y: H * 0.78, size: W * 0.95, face: -1 }; // 调试：放大看五官
  if (S.outfit && F.present) return perchPos(PM.at);
  return { x: W * 0.2, y: H * 0.8, size: Math.min(W * 0.32, 220), face: -1 };
}
function updateMascot(dt, now) {
  const t = mascotTarget();
  M.size = lerp(M.size || t.size, t.size, 0.1);
  const moving = PM.to && M.fly >= 1 && S.outfit && F.present;
  if (moving) updateMove(dt);
  else if (M.fly < 1) {
    M.fly = Math.min(1, M.fly + dt / 1.1);
    const e = 1 - Math.pow(1 - M.fly, 3), cx = (M.from.x + t.x) / 2, cy = Math.min(M.from.y, t.y) - H * 0.25;
    M.x = (1 - e) * (1 - e) * M.from.x + 2 * (1 - e) * e * cx + e * e * t.x;
    M.y = (1 - e) * (1 - e) * M.from.y + 2 * (1 - e) * e * cy + e * e * t.y;
    M.vx = M.vy = 0;
    if (M.fly > 0.5) M.face = lerp(M.face, t.face, 0.2);
  } else {
    // 略欠阻尼的弹簧：跟随主播时有一点拖拽感
    const k = 90, d = 13;
    M.vx += ((t.x - M.x) * k - M.vx * d) * dt; M.vy += ((t.y - M.y) * k - M.vy * d) * dt;
    M.x += M.vx * dt; M.y += M.vy * dt;
    M.face = lerp(M.face, t.face, 0.15);
  }
  M.hopV += (-M.hop * 160 - M.hopV * 10) * dt; M.hop += M.hopV * dt * 10;

  // ---- 表情模仿：人脸系数 → 岚芽（眼睛跟得最快，头部姿态稍慢，像「学」而不是「贴」）----
  const E = M.E, live = F.present, kf = 1 - Math.exp(-dt * 30), k = 1 - Math.exp(-dt * 14), kh = 1 - Math.exp(-dt * 9);
  E.blink = lerp(E.blink, live ? F.blink : ((now % 4200) < 140 ? 1 : 0), kf);
  for (const key of ['jaw', 'smile', 'brow', 'frown', 'pucker', 'puff', 'squint']) E[key] = lerp(E[key], live ? F[key] || 0 : 0, k);
  let yawT = 0, pitchT = 0, rollT = 0;
  const lostMode = S.mode === 'cam' && tracker && !live;
  if (live) { yawT = F.yaw; pitchT = F.pitch; rollT = F.roll; }
  else if (lostMode) { yawT = Math.sin(now / 650) * 0.55; pitchT = -0.03; } // 主播离开：左右张望找人
  E.yaw = lerp(E.yaw, yawT, kh); E.pitch = lerp(E.pitch, pitchT, kh); E.roll = lerp(E.roll, rollT, kh);
  // 离开 / 回来
  if (lostMode) {
    M.lost += dt;
    if (M.lost > 1.2 && M.lost - dt <= 1.2) { emote('q'); say('主播去哪啦？', 1600); }
  } else {
    if (live && M.lost > 1.2) { M.hopV = -9; say('回来啦～', 1000); emote('heart'); }
    M.lost = 0;
  }
  M.shy = Math.max(0, M.shy - dt * 0.6); M.angry = Math.max(0, M.angry - dt * 0.7);
  M.surprise = Math.max(0, M.surprise - dt * 1.2); M.nod = Math.max(0, M.nod - dt * 2);

  // 站在肩上：身体跟一半歪头；站在头顶：整个跟着头歪（脚下的「地面」就是头）
  const tiltT = S.outfit && F.present ? F.roll * (PM.at === 'top' ? 1 : 0.45) : 0;
  if (moving) M.rot = PM.rot;
  else M.rot = lerp(M.rot, tiltT + Math.sin(now / 900) * 0.04 - M.lookUp * 0.12 + clamp(M.vx * 0.0006, -0.3, 0.3), 0.15);
  M.lookUp = Math.max(0, M.lookUp - dt);
  updateEmotes(dt);
}

// 岚芽自己的情绪反应（只驱动挂件）。和雪的触发一样：阈值 + 保持时长 / 上升沿 + 冷却
const R = { puckerSince: 0, lastHeart: 0, lastKiss: 0, browOn: false, lastBrow: 0, frownSince: 0, lastFrown: 0,
  puffOn: false, lastPuff: 0, lookSince: 0, lastShy: 0, nod: { ext: null, dir: 1, rev: [] }, lastNod: 0 };
function mascotReact(now) {
  // 嘟嘴 → 连续飞心
  if (F.pucker > CFG.puckerThr) {
    if (!R.puckerSince) R.puckerSince = now;
    if (now - R.puckerSince > 250 && now - R.lastHeart > 450) {
      R.lastHeart = now; emote('heart');
      if (now - R.lastKiss > 3000) { R.lastKiss = now; say('mua～', 900); S.lastTrigger = '嘟嘴 → 岚芽飞心'; }
    }
  } else R.puckerSince = 0;
  // 挑眉 → 惊讶（上升沿）
  const bOn = F.brow > CFG.browThr && F.jaw < CFG.roarJaw;
  if (bOn && !R.browOn && now - R.lastBrow > 1500) { R.lastBrow = now; M.surprise = 1; M.hopV = -7; emote('bang'); say('哇！', 800); S.lastTrigger = '挑眉 → 岚芽惊讶'; }
  R.browOn = bOn;
  // 皱眉保持 → 生气
  if (F.frown > CFG.frownThr) {
    if (!R.frownSince) R.frownSince = now;
    if (now - R.frownSince > 300 && now - R.lastFrown > 2500) { R.lastFrown = now; M.angry = 1.4; emote('anger'); say('哼！谁惹主播了', 1200); S.lastTrigger = '皱眉 → 岚芽生气'; }
  } else R.frownSince = 0;
  // 鼓腮 → 鼓成球（持续跟随，进入时说一句）
  const pOn = F.puff > CFG.puffThr;
  if (pOn && !R.puffOn && now - R.lastPuff > 1500) { R.lastPuff = now; say('鼓鼓～', 800); S.lastTrigger = '鼓腮 → 岚芽鼓成球'; }
  R.puffOn = pOn;
  // 转头看向岚芽（画面左侧）并停留 → 害羞
  if (F.yaw < -CFG.lookThr && now - T.lastShake > 1000) {
    if (!R.lookSince) R.lookSince = now;
    if (now - R.lookSince > 500 && now - R.lastShy > 6000) { R.lastShy = now; M.shy = 1.6; M.hopV = -5; emote('heart'); say('看我干嘛～', 1200); S.lastTrigger = '看向岚芽 → 害羞'; }
  } else R.lookSince = 0;
  // 点头：俯仰来回 2 次（和摇头同样的迟滞计数），摇头期间不算
  const nd = R.nod, p = F.pitch;
  if (nd.ext === null) nd.ext = p;
  if (nd.dir >= 0 && p > nd.ext) nd.ext = p;
  if (nd.dir <= 0 && p < nd.ext) nd.ext = p;
  if (nd.dir >= 0 && nd.ext - p > CFG.nodThr) { nd.rev.push(now); nd.dir = -1; nd.ext = p; }
  else if (nd.dir <= 0 && p - nd.ext > CFG.nodThr) { nd.rev.push(now); nd.dir = 1; nd.ext = p; }
  nd.rev = nd.rev.filter(t => now - t < 900);
  if (nd.rev.length >= 2 && now - R.lastNod > 1500 && now - T.lastShake > 1000 && Math.abs(F.yaw) < 0.2) {
    nd.rev = []; R.lastNod = now; M.nod = 1;
    if (canPerch() && PM.at !== 'top') { moveTo('top', 'jump'); say('嗯嗯！我上去看看～', 1000); S.lastTrigger = '点头 → 岚芽跳上头顶'; }
    else { say('嗯嗯！', 800); S.lastTrigger = '点头 → 岚芽附和'; }
  }
}

// ---- 情绪小符号：飞心 / ！/ 💢 / ？ / 星星 ----
const emotes = [];
function emote(type) {
  if (emotes.length > 24) emotes.shift();
  emotes.push({ type, t: 0, life: type === 'heart' ? 1.6 : 1.2, dx: rand(-0.4, 0.4), sw: rand(0, TAU) });
}
function updateEmotes(dt) { for (let i = emotes.length - 1; i >= 0; i--) { emotes[i].t += dt; if (emotes[i].t > emotes[i].life) emotes.splice(i, 1); } }
function heartPath(x, y, s) {
  ctx.beginPath(); ctx.moveTo(x, y - s * 0.2);
  ctx.bezierCurveTo(x, y - s * 0.5, x - s * 0.5, y - s * 0.55, x - s * 0.5, y - s * 0.15);
  ctx.bezierCurveTo(x - s * 0.5, y + s * 0.15, x - s * 0.1, y + s * 0.3, x, y + s * 0.5);
  ctx.bezierCurveTo(x + s * 0.1, y + s * 0.3, x + s * 0.5, y + s * 0.15, x + s * 0.5, y - s * 0.15);
  ctx.bezierCurveTo(x + s * 0.5, y - s * 0.55, x, y - s * 0.5, x, y - s * 0.2); ctx.closePath();
}
function drawEmotes() {
  const P = M.pts; if (!P) return;
  const u = M.size / 6;
  for (const e of emotes) {
    const k = e.t / e.life, a = Math.min(1, (1 - k) * 4, e.t * 8), pop = e.t < 0.15 ? easeOutBack(e.t / 0.15) : 1;
    ctx.save(); ctx.globalAlpha = a;
    if (e.type === 'heart') { // 从嘴边飘起，左右轻摆
      const x = P.mouth.x - M.face * u * 0.5 + e.dx * u + Math.sin(e.t * 5 + e.sw) * u * 0.35 - M.face * e.t * u * 0.6, y = P.mouth.y - e.t * u * 2.6;
      const s = u * (0.55 + k * 0.35) * pop;
      heartPath(x, y, s); ctx.fillStyle = '#e8566b'; ctx.fill();
      ctx.lineWidth = Math.max(1.5, s * 0.1); ctx.strokeStyle = '#fff5ec'; ctx.stroke();
    } else {
      const x = P.top.x + (e.type === 'anger' ? -M.face * u * 0.9 : M.face * -u * 0.2), y = P.top.y - u * 0.5 - e.t * u * 0.3, s = u * pop;
      ctx.translate(x, y);
      if (e.type === 'anger') {
        ctx.rotate(Math.sin(e.t * 30) * 0.08);
        ctx.strokeStyle = '#d4483b'; ctx.lineWidth = s * 0.16; ctx.lineCap = 'round';
        for (let i = 0; i < 4; i++) { ctx.save(); ctx.rotate(i * TAU / 4); ctx.beginPath(); ctx.moveTo(s * 0.12, -s * 0.48); ctx.quadraticCurveTo(s * 0.12, -s * 0.12, s * 0.48, -s * 0.12); ctx.stroke(); ctx.restore(); }
      } else { // ！ / ？
        ctx.font = `900 ${Math.round(s * 1.2)}px -apple-system,"PingFang SC",sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.lineWidth = s * 0.16; ctx.strokeStyle = '#fff5ec'; ctx.fillStyle = e.type === 'bang' ? '#e6b85c' : '#4f7fae';
        const ch = e.type === 'bang' ? '!' : '?';
        ctx.rotate(e.type === 'q' ? Math.sin(e.t * 6) * 0.2 : 0);
        ctx.strokeText(ch, 0, 0); ctx.fillText(ch, 0, 0);
        if (e.type === 'bang') { // 惊讶的放射线
          ctx.strokeStyle = '#e6b85c'; ctx.lineWidth = s * 0.08;
          for (const an of [-0.9, -0.45, 0.45, 0.9]) { ctx.beginPath(); ctx.moveTo(Math.sin(an) * s * 0.75, -Math.cos(an) * s * 0.75); ctx.lineTo(Math.sin(an) * s * 1.05, -Math.cos(an) * s * 1.05); ctx.stroke(); }
        }
      }
    }
    ctx.restore();
  }
}

function drawMascot(now) {
  if (!mascot.img) return;
  const A = MASCOT_RIG, E = M.E, wdt = M.size, hgt = wdt * mascot.h / mascot.w, fs = Math.sign(M.face) || 1;
  const X = x => x * wdt, Y = y => y * hgt;
  const squash = clamp(1 - M.hopV * 0.012, 0.85, 1.15);
  const puff = clamp((E.puff - 0.15) / 0.4, 0, 1), inflate = 1 + puff * 0.07;
  const shiver = M.angry > 0.6 ? Math.sin(now / 22) * wdt * 0.006 : 0;
  M.hoverT = lerp(M.hoverT || 0, M.hover && !PM.to ? 1 : 0, 0.2);
  const hv = M.hoverT;
  if (hv > 0.02) { // 悬停光圈：告诉用户「岚芽可以点」
    ctx.save(); ctx.globalAlpha = hv;
    const gr = ctx.createRadialGradient(M.x, M.y, 0, M.x, M.y, wdt * 0.45);
    gr.addColorStop(0, 'rgba(230,184,92,.55)'); gr.addColorStop(1, 'rgba(230,184,92,0)');
    ctx.fillStyle = gr; ctx.beginPath(); ctx.ellipse(M.x, M.y, wdt * 0.45, wdt * 0.12, M.rot, 0, TAU); ctx.fill();
    ctx.restore();
  }
  ctx.save();
  ctx.translate(M.x + shiver, M.y + M.hop * sc() * 3 + Math.sin(now / 600) * 2);
  ctx.rotate(M.rot);
  ctx.scale(M.face * (2 - squash) * inflate * (1 + hv * 0.05), squash * inflate * (1 + hv * 0.05));
  ctx.translate(-wdt * 0.42, -hgt);
  ctx.drawImage(mascot.body, 0, 0, wdt, hgt);

  // ---- 头：绕脖子转。镜像后局部旋转方向相反，所以乘 fs ----
  const nod = M.nod > 0 ? Math.sin((1 - M.nod) * Math.PI * 4) * 0.12 * M.nod : 0;
  const headRot = clamp(fs * E.roll * 0.9 - E.pitch * 2.6 + M.surprise * 0.12 - M.angry * 0.06 - nod + M.shy * 0.08 * Math.sin(now / 300), -0.5, 0.5);
  const yaw = clamp(E.yaw, -0.6, 0.6);
  ctx.translate(X(A.neck.x), Y(A.neck.y));
  ctx.rotate(headRot);
  ctx.translate(fs * yaw * wdt * 0.04, 0);
  ctx.scale(1 - Math.abs(yaw) * 0.1, 1);
  ctx.translate(-X(A.neck.x), -Y(A.neck.y));
  ctx.drawImage(mascot.head, 0, 0, wdt, hgt);

  // 腮红：微笑 / 害羞 / 嘟嘴 / 鼓腮
  const pk = clamp((E.pucker - 0.25) / 0.4, 0, 1), sm = clamp((E.smile - 0.3) / 0.4, 0, 1);
  const blush = clamp(Math.max(sm * 0.75, M.shy, pk * 0.6, puff * 0.7), 0, 1);
  if (blush > 0.03) for (const c of A.cheeks) {
    const r = X(c.r) * (1 + puff * 0.35), g = ctx.createRadialGradient(X(c.x), Y(c.y), 0, X(c.x), Y(c.y), r);
    g.addColorStop(0, `rgba(240,110,120,${0.6 * blush})`); g.addColorStop(1, 'rgba(240,110,120,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.ellipse(X(c.x), Y(c.y), r, r * 0.7, 0, 0, TAU); ctx.fill();
  }

  // 眼睛：眼皮按眨眼系数连续盖下（半眯也能跟）；大笑变 ^ ^
  const lw = Math.max(1.5, wdt * 0.011);
  const cover = clamp(E.blink * 1.25 + E.squint * 0.35 + M.angry * 0.25 + puff * 0.2, 0, 1);
  const happy = cover < 0.6 && sm > 0.75;
  mascot.eyes.forEach((e, i) => {
    const ex = X(e.x), ey = Y(e.y), rx = X(e.rx), ry = Y(e.ry);
    ctx.save(); ctx.translate(ex, ey); ctx.rotate(e.rot);
    ctx.strokeStyle = '#3b2a22'; ctx.lineWidth = lw; ctx.lineCap = 'round';
    if (happy || cover > 0.04) {
      const cv = happy ? 1 : cover;
      ctx.save(); ctx.beginPath(); ctx.ellipse(0, 0, rx * 1.2, ry * 1.2, 0, 0, TAU); ctx.clip();
      const yb = -ry * 1.25 + cv * ry * 2.5;
      ctx.fillStyle = e.lid; ctx.fillRect(-rx * 1.4, -ry * 1.4, rx * 2.8, yb + ry * 1.4);
      ctx.restore();
      ctx.beginPath();
      if (happy) ctx.arc(0, ry * 0.55, rx * 0.95, Math.PI + 0.45, TAU - 0.45);       // ^
      else if (cv > 0.9) ctx.arc(0, -ry * 0.35, rx * 1.0, 0.3, Math.PI - 0.3);         // 闭眼 ∪
      else { const hw = rx * 1.2 * Math.sqrt(Math.max(0, 1 - (yb / (ry * 1.2)) ** 2)); ctx.moveTo(-hw, yb); ctx.quadraticCurveTo(0, yb + ry * 0.18, hw, yb); }
      ctx.stroke();
    }
    ctx.restore();
    // 眉毛：生气时往鼻梁方向压低，惊讶时挑高
    const ba = Math.max(M.angry, 0), bs = M.surprise;
    if (ba > 0.05 || bs > 0.05) {
      ctx.save(); ctx.globalAlpha = clamp(Math.max(ba, bs) * 1.5, 0, 1);
      ctx.strokeStyle = '#3b2a22'; ctx.lineWidth = lw * 1.3; ctx.lineCap = 'round';
      const by = ey - ry * (1.55 + bs * 0.5), dIn = e.inner * ry * 0.45 * ba - ry * 0.25 * bs;
      ctx.beginPath(); ctx.moveTo(ex - rx * 0.9, by + (e.inner > 0 ? -dIn : dIn)); ctx.quadraticCurveTo(ex, by - ry * 0.3 * bs, ex + rx * 0.9, by + (e.inner > 0 ? dIn : -dIn)); ctx.stroke();
      ctx.restore();
    }
  });

  // 嘴：张嘴（跟说话同步）/ 嘟嘴 / 微笑 / 生气 / 鼓腮。没表情时保留原画的嘴
  const mo = mascot.mouth, open = clamp((E.jaw - 0.07) / 0.5, 0, 1), fr = clamp(M.angry, 0, 1);
  const act = Math.max(open, pk, sm, fr, puff, M.surprise);
  if (act > 0.05) {
    const mw = X(mo.w);
    ctx.save(); ctx.translate(X(mo.x), Y(mo.y)); ctx.rotate(mo.rot);
    ctx.globalAlpha = clamp(act * 3, 0, 1);
    ctx.fillStyle = mo.skin; ctx.beginPath(); ctx.ellipse(mw * 0.1, 0, mw * 1.3, mw * 0.42, 0, 0, TAU); ctx.fill();
    ctx.strokeStyle = '#5a3426'; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    if (pk > 0.3) { // 嘟嘴：小圆嘴往前凑
      ctx.fillStyle = '#7a2e2e'; ctx.beginPath(); ctx.ellipse(-mw * 0.55, 0, mw * 0.22, mw * 0.27, 0, 0, TAU); ctx.fill();
      ctx.strokeStyle = '#e07a7a'; ctx.lineWidth = lw * 1.6; ctx.stroke();
    } else if (open > 0.05 || M.surprise > 0.3) { // 张嘴：深色口腔 + 舌头
      const o = Math.max(open, M.surprise * 0.5), ow = mw * (0.95 - sm * 0.1), oh = mw * (0.12 + o * 0.75);
      ctx.beginPath(); ctx.moveTo(-ow, -oh * 0.1); ctx.quadraticCurveTo(0, -oh * 0.35 - sm * mw * 0.2, ow, -oh * 0.15);
      ctx.quadraticCurveTo(ow * 0.6, oh * 1.2, -ow * 0.2, oh); ctx.quadraticCurveTo(-ow * 0.9, oh * 0.8, -ow, -oh * 0.1); ctx.closePath();
      ctx.fillStyle = '#7a2e2e'; ctx.fill();
      ctx.save(); ctx.clip(); ctx.fillStyle = '#e88a8a'; ctx.beginPath(); ctx.ellipse(0, oh * 0.95, ow * 0.6, oh * 0.45, 0, 0, TAU); ctx.fill(); ctx.restore();
      ctx.stroke();
    } else if (puff > 0.3) { // 鼓腮：抿成一条短线
      ctx.beginPath(); ctx.moveTo(-mw * 0.6, 0); ctx.quadraticCurveTo(0, mw * 0.08, mw * 0.5, -mw * 0.02); ctx.stroke();
    } else if (fr > 0.3) { // 生气：嘴角往下
      ctx.beginPath(); ctx.moveTo(-mw, mw * 0.15); ctx.quadraticCurveTo(0, -mw * 0.3, mw, mw * 0.2); ctx.stroke();
    } else { // 微笑：嘴角上扬
      ctx.beginPath(); ctx.moveTo(-mw, -mw * 0.05); ctx.quadraticCurveTo(-mw * 0.1, mw * (0.15 + sm * 0.35), mw * 1.05, -mw * (0.1 + sm * 0.25)); ctx.stroke();
    }
    ctx.restore();
  }

  // 记录屏幕坐标，给情绪符号和气泡用
  const Tm = ctx.getTransform(), sp = (x, y) => { const q = Tm.transformPoint(new DOMPoint(X(x), Y(y))); return { x: q.x / DPR, y: q.y / DPR }; };
  M.pts = { mouth: sp(mo.x, mo.y), top: sp(A.top.x, A.top.y) };
  ctx.restore();
  drawEmotes();
  if (hv > 0.05 && !bubbles.length) { // 悬停提示
    const txt = S.outfit ? '点我卸下装扮' : voting ? '投票进行中…' : '点我发起换装投票';
    ctx.save(); ctx.globalAlpha = hv;
    ctx.font = `600 ${Math.round(clamp(W * 0.03, 11, 13))}px -apple-system,"PingFang SC",sans-serif`;
    const tw = ctx.measureText(txt).width + 18, bx = clamp(M.x - tw / 2, 8, W - tw - 8), by = Math.max(60, M.y - hgt * 1.02 - 34 + (1 - hv) * 6);
    ctx.fillStyle = 'rgba(16,18,28,.78)'; roundRect(bx, by, tw, 24, 12); ctx.fill();
    ctx.strokeStyle = 'rgba(230,184,92,.8)'; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.textBaseline = 'middle'; ctx.fillText(txt, bx + 9, by + 12);
    ctx.restore();
  }
  // 对话气泡
  for (let i = bubbles.length - 1; i >= 0; i--) {
    const b = bubbles[i]; if (now > b.until) { bubbles.splice(i, 1); continue; }
    const a = Math.min(1, (b.until - now) / 250, (now - b.at) / 150);
    ctx.save(); ctx.globalAlpha = a;
    ctx.font = `600 ${Math.round(clamp(W * 0.034, 12, 16))}px -apple-system,"PingFang SC",sans-serif`;
    const tw = ctx.measureText(b.text).width + 20, bx = clamp(M.x - tw / 2, 8, W - tw - 8), by = M.y - hgt - 40 + M.hop * sc() * 3;
    ctx.fillStyle = 'rgba(255,250,240,.95)'; roundRect(bx, by, tw, 28, 14); ctx.fill();
    ctx.fillStyle = '#2b3550'; ctx.textBaseline = 'middle'; ctx.fillText(b.text, bx + 10, by + 14);
    ctx.restore();
  }
}
function say(text, ms) { bubbles.length = 0; const n = performance.now(); bubbles.push({ text, at: n, until: n + ms }); }
function roundRect(x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }

// ---------- 龙角帽兜（代码绘制占位，之后可换成 AIGC 素材） ----------
function drawHood(now) {
  const { w, h } = F, g = hoodGeom();
  const pop = S.outfitT < 1 ? easeOutBack(S.outfitT) : 1;
  ctx.save(); ctx.translate(F.cx, F.cy); ctx.rotate(F.roll); ctx.scale(pop, pop);
  ctx.lineJoin = 'round';
  // 背后的鬃毛
  ctx.fillStyle = '#3d6690';
  for (let i = 0; i <= 12; i++) {
    const a = Math.PI * (1.08 + i * 0.07), r = w * (0.13 + 0.03 * Math.sin(i * 1.7));
    ctx.beginPath(); ctx.arc(Math.cos(a) * g.orx * 1.02, g.ocy + Math.sin(a) * g.ory * 1.02, r, 0, TAU); ctx.fill();
  }
  // 耳朵
  for (const s of [-1, 1]) {
    ctx.save(); ctx.translate(s * g.orx * 0.98, -0.32 * h); ctx.rotate(s * 0.9);
    ctx.fillStyle = '#4f7fae'; ctx.beginPath(); ctx.ellipse(0, 0, w * 0.1, w * 0.2, 0, 0, TAU); ctx.fill();
    ctx.fillStyle = '#e98a7a'; ctx.beginPath(); ctx.ellipse(0, w * 0.02, w * 0.055, w * 0.13, 0, 0, TAU); ctx.fill();
    ctx.restore();
  }
  // 龙角
  for (const s of [-1, 1]) {
    const a = -Math.PI / 2 + s * 0.5, bx = Math.cos(a) * g.orx * 0.92, by = g.ocy + Math.sin(a) * g.ory * 0.92;
    const sway = Math.sin(now / 800 + s) * 0.03;
    ctx.save(); ctx.translate(bx, by); ctx.rotate(s * (0.35 + sway));
    const hornPath = () => { ctx.beginPath(); ctx.moveTo(0, 0); ctx.bezierCurveTo(0, -h * .25, s * w * .22, -h * .42, s * w * .1, -h * .5); ctx.arc(s * w * .02, -h * .44, w * .09, -Math.PI / 3, s > 0 ? Math.PI * 0.9 : Math.PI * 0.1, s < 0); };
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#8a5a2b'; ctx.lineWidth = w * 0.11; hornPath(); ctx.stroke();
    ctx.strokeStyle = '#e6b85c'; ctx.lineWidth = w * 0.08; hornPath(); ctx.stroke();
    ctx.strokeStyle = 'rgba(255,240,200,.7)'; ctx.lineWidth = w * 0.02; ctx.beginPath(); ctx.moveTo(-s * w * .01, -h * .05); ctx.bezierCurveTo(-s * w * .01, -h * .22, s * w * .15, -h * .38, s * w * .08, -h * .45); ctx.stroke();
    ctx.restore();
  }
  // 帽兜主体（外椭圆 - 脸部开口），下沿裁到下巴附近
  ctx.save(); ctx.beginPath(); ctx.rect(-w * 2, -h * 2, w * 4, h * 2 + 0.44 * h); ctx.clip();
  ctx.beginPath();
  ctx.moveTo(g.orx, g.ocy); ctx.ellipse(0, g.ocy, g.orx, g.ory, 0, 0, TAU);
  ctx.moveTo(g.irx, g.icy); ctx.ellipse(0, g.icy, g.irx, g.iry, 0, 0, TAU);
  const gr = ctx.createLinearGradient(0, g.ocy - g.ory, 0, 0.44 * h);
  gr.addColorStop(0, '#7ea8d2'); gr.addColorStop(.6, '#5584b3'); gr.addColorStop(1, '#3f6a96');
  ctx.fillStyle = gr; ctx.fill('evenodd');
  ctx.strokeStyle = 'rgba(80,45,25,.55)'; ctx.lineWidth = w * 0.012; ctx.stroke();
  // 金色祥云纹
  ctx.strokeStyle = '#e6b85c'; ctx.lineWidth = w * 0.022; ctx.lineCap = 'round';
  for (const s of [-1, 1]) cloud(s * w * 0.66, 0.12 * h, w * 0.07, s);
  // 内沿米白毛边
  ctx.beginPath(); ctx.ellipse(0, g.icy, g.irx, g.iry, 0, 0, TAU);
  ctx.strokeStyle = '#f3e6cf'; ctx.lineWidth = w * 0.07; ctx.stroke();
  ctx.restore();
  // 额头花钿
  ctx.save(); ctx.translate(0, g.icy - g.iry - w * 0.005); ctx.rotate(Math.PI / 4);
  ctx.fillStyle = '#d4483b'; ctx.fillRect(-w * .035, -w * .035, w * .07, w * .07); ctx.restore();
  ctx.restore();
}
function cloud(x, y, r, s) {
  ctx.beginPath(); ctx.arc(x, y, r, Math.PI * .2, Math.PI * 1.8); ctx.stroke();
  ctx.beginPath(); ctx.arc(x + s * r * 1.3, y + r * .3, r * .7, Math.PI, Math.PI * 2.4); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x - r * 1.4, y + r * 1.05); ctx.lineTo(x + r * 2.2, y + r * 1.05); ctx.stroke();
}
const easeOutBack = t => { const c = 1.9; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); };

function updateRopes(dt) {
  const { w, h } = F, g = hoodGeom();
  // 龙须：从帽兜两侧伸出
  for (const [i, s] of [[0, -1], [1, 1]]) {
    const a = toScreen(s * g.irx * 1.08, 0.02 * h), d = rot(s * 0.9, -0.25);
    ropes[i].step(a.x, a.y, d.x, d.y, h * 0.05, dt, 0.6);
  }
  // 红丝带披帛：从两肩垂下
  for (const [i, s] of [[2, -1], [3, 1]]) {
    const ax = F.cx + s * 0.72 * w, ay = F.cy + shoulderY(s, s * 0.72 * w);
    ropes[i].step(ax, ay, s * 0.55, 1, h * 0.075, dt, 0.4);
  }
}
function rot(x, y) { const c = Math.cos(F.roll), s = Math.sin(F.roll), d = Math.hypot(x, y); return { x: (x * c - y * s) / d, y: (x * s + y * c) / d }; }
function drawRope(r, w0, w1, col, edge) {
  const p = r.p;
  for (const [cw, cc] of edge ? [[1.0, edge], [0.62, col]] : [[1, col]]) {
    ctx.strokeStyle = cc; ctx.lineCap = 'round';
    for (let i = 1; i < p.length; i++) {
      ctx.lineWidth = lerp(w0, w1, i / p.length) * cw;
      ctx.beginPath(); ctx.moveTo(p[i - 1].x, p[i - 1].y);
      if (i < p.length - 1) ctx.quadraticCurveTo(p[i].x, p[i].y, (p[i].x + p[i + 1].x) / 2, (p[i].y + p[i + 1].y) / 2);
      else ctx.lineTo(p[i].x, p[i].y);
      ctx.stroke();
    }
  }
}

// ---------- 雪 ----------
let spawnAcc = 0;
function updateSnow(dt, now) {
  const s = sc();
  if (now < S.giftUntil) {
    spawnAcc += dt * (28 + S.combo * 10);
    while (spawnAcc > 1) {
      spawnAcc--;
      if (flakes.length >= CFG.maxFlakes) break;
      const crystal = Math.random() < 0.18;
      flakes.push({ x: rand(-20, W + 20), y: -20, vx: rand(-10, 10), vy: rand(50, 110) * (H / 800), r: crystal ? rand(7, 12) * s : rand(2.5, 5.5) * s, rot: rand(0, TAU), vr: rand(-1, 1), crystal, ph: rand(0, TAU), debris: false, life: 1 });
    }
  }
  for (let i = flakes.length - 1; i >= 0; i--) {
    const f = flakes[i];
    if (f.debris) {
      if (f.wait > 0) { f.wait -= dt; continue; }
      f.vy += 1500 * s * dt; f.x += f.vx * dt; f.y += f.vy * dt; f.rot += f.vr * dt; f.life -= dt * 0.7;
      if (f.life <= 0 || f.y > H + 40 || f.x < -60 || f.x > W + 60) flakes.splice(i, 1);
      continue;
    }
    if (f.blowAt && now >= f.blowAt) { f.debris = true; f.vx = f.bvx; f.vy = f.bvy; f.wait = 0; f.life = 1.2; continue; }
    f.x += (f.vx + Math.sin(now / 900 + f.ph) * 22) * dt; f.y += f.vy * dt; f.rot += f.vr * dt;
    if (!f.crystal && trySettle(f)) { flakes.splice(i, 1); continue; }
    if (f.y > H + 30) flakes.splice(i, 1);
  }
}
function drawSnow() {
  for (const f of flakes) {
    if (f.debris && f.wait > 0) continue;
    ctx.globalAlpha = f.debris ? clamp(f.life, 0, 1) : 0.95;
    const spr = f.crystal ? SPR_CRYSTAL : SPR_DOT, d = f.crystal ? f.r * 2.4 : f.r * 2.6;
    if (f.crystal) { ctx.save(); ctx.translate(f.x, f.y); ctx.rotate(f.rot); ctx.drawImage(spr, -d / 2, -d / 2, d, d); ctx.restore(); }
    else ctx.drawImage(spr, f.x - d / 2, f.y - d / 2, d, d);
  }
  ctx.globalAlpha = 1;
}
function drawSettled() {
  for (const p of settled) { const q = settledPos(p), d = q.r * 2.4; ctx.drawImage(SPR_PILE, q.x - d / 2, q.y - d * 0.55, d, d * 0.8); }
}
function drawRings(dt) {
  const s = sc();
  for (let i = rings.length - 1; i >= 0; i--) {
    const r = rings[i]; r.t += dt; if (r.t > 0.9) { rings.splice(i, 1); continue; }
    const R = r.t * 1400 * s, a = 1 - r.t / 0.9;
    ctx.save(); ctx.globalAlpha = a;
    ctx.strokeStyle = '#ffd98a'; ctx.lineWidth = 10 * s * a + 2; ctx.shadowColor = '#e6b85c'; ctx.shadowBlur = 18;
    ctx.beginPath(); ctx.arc(r.x, r.y, R, 0, TAU); ctx.stroke();
    ctx.lineWidth = 3 * s; ctx.strokeStyle = '#e6b85c';
    for (let k = 0; k < 10; k++) { const ang = k / 10 * TAU + r.t; cloud(r.x + Math.cos(ang) * R, r.y + Math.sin(ang) * R, 9 * s, 1); }
    ctx.restore();
  }
  for (let i = bursts.length - 1; i >= 0; i--) {
    const b = bursts[i]; b.t += dt; if (b.t > b.life) { bursts.splice(i, 1); continue; }
    b.vy += 500 * s * dt; b.x += b.vx * dt; b.y += b.vy * dt;
    ctx.globalAlpha = 1 - b.t / b.life; ctx.fillStyle = '#ffe2a0';
    ctx.beginPath(); ctx.arc(b.x, b.y, 3 * s, 0, TAU); ctx.fill();
  }
  ctx.globalAlpha = 1;
}

// ---------- 主循环 ----------
let last = performance.now(), fpsAcc = 0, fpsN = 0;
function frame(now) {
  const dt = Math.min(0.033, (now - last) / 1000); last = now;
  fpsAcc += dt; fpsN++; if (fpsAcc > 0.5) { S.fps = fpsN / fpsAcc; fpsAcc = fpsN = 0; }

  if (S.mode === 'cam' && tracker && video.readyState >= 2 && video.currentTime !== lastVT) {
    lastVT = video.currentTime;
    const t0 = performance.now();
    handleResult(tracker.detectForVideo(video, t0), now);
    S.detMs = lerp(S.detMs, performance.now() - t0, 0.1);
    if (poser && poseN++ % CFG.poseEvery === 0) {
      const t1 = performance.now();
      handlePose(poser.detectForVideo(video, t1), now);
      S.poseMs = lerp(S.poseMs || 0, performance.now() - t1, 0.1);
    }
  } else if (S.mode === 'mock') mockFace(now);
  if (F.present && now - F.seen > CFG.lostMs) F.present = false;
  if (SH.ok && now - SH.seen > 600) { SH.ok = false; SH.src = '估算'; }
  $('#lost').classList.toggle('show', S.mode === 'cam' && !!tracker && !F.present);

  if (S.outfit && S.outfitT < 1) S.outfitT = Math.min(1, S.outfitT + dt / 0.5);
  S.hornKick = Math.max(0, S.hornKick - dt * 2.5);
  updateSnow(dt, now);
  updateMascot(dt, now);
  if (S.outfit && F.present) { updateRopes(dt); updateFlaps(dt); }

  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (shake > 0) { shake -= dt; ctx.translate(rand(-1, 1) * shake * 18, rand(-1, 1) * shake * 18); }
  if (S.mode === 'mock') drawMockFace();
  if (S.outfit && F.present) {
    if (PARTS.ok) {
      drawParts(now);
      drawSettled();
      drawRope(ropes[3], 30 * sc(), 16 * sc(), '#c8432f', '#e6b85c');
    } else if (HOOD.img) {
      drawHoodImg();
      drawSettled();
      // 和效果图一致：一条红丝带从画面右肩（岚芽在左肩）垂下
      drawRope(ropes[3], 30 * sc(), 16 * sc(), '#c8432f', '#e6b85c');
    } else {
      drawHood(now);
      drawSettled();
      drawRope(ropes[0], 4 * sc(), 1, '#f3e6cf');
      drawRope(ropes[1], 4 * sc(), 1, '#f3e6cf');
      drawRope(ropes[2], 26 * sc(), 14 * sc(), '#d4483b', '#e6b85c');
      drawRope(ropes[3], 26 * sc(), 14 * sc(), '#d4483b', '#e6b85c');
    }
  }
  drawSnow();
  drawRings(dt);
  drawMascot(now);
  if (S.hud) drawHud();
  requestAnimationFrame(frame);
}

// ---------- UI ----------
function status(t) { $('#status').textContent = t; }
function tip(t) { $('#tip').textContent = t; }
function chat(name, text) {
  const box = $('#chat'), el = document.createElement('div');
  el.className = 'msg'; el.innerHTML = `<em>${name}</em> ${text}`;
  box.appendChild(el); while (box.children.length > 4) box.firstChild.remove();
}
function drawHud() {
  const bar = (n, v) => `<div class="m"><span>${n}</span><div><b style="width:${clamp(v, 0, 1) * 100}%"></b></div></div>`;
  $('#hud').innerHTML =
    `FPS ${S.fps.toFixed(0)} · 检测 ${S.detMs.toFixed(1)}ms<br>粒子 ${flakes.length}/${CFG.maxFlakes} · 积雪 ${settled.length}<br>` +
    bar('张嘴', F.jaw) + bar('微笑', F.smile) + bar('眨眼', F.blink) + bar('歪头', Math.abs(F.roll) / 0.5) + bar('转头', Math.abs(F.yaw) / 0.6) + bar('点头', Math.abs(F.pitch) / 0.15) +
    bar('挑眉', F.brow) + bar('皱眉', F.frown) + bar('嘟嘴', F.pucker) + bar('鼓腮', F.puff) +
    `肩膀：${SH.src}${poser ? ` · 姿态 ${(S.poseMs || 0).toFixed(1)}ms` : ''}<br>岚芽站位：${{ L: '左肩', top: '头顶', R: '右肩' }[PM.to || PM.at]}${PM.to ? '（移动中）' : ''}<br>` +
    `最近触发：${S.lastTrigger}`;
}

let voting = false;
function startVote() {
  if (S.outfit) { setOutfit(false); return; }
  if (voting) return; voting = true;
  const sheet = $('#vote'); sheet.classList.add('show'); $('#voteRow').style.display = 'none';
  $('#voteSub').innerHTML = '观众投票中… <span id="voteCount">0</span> 人参与';
  const names = ['阿柚', '北北', '小雪', '鹿鹿', 'momo', '团子'];
  const keys = Object.keys(STYLES).length >= 2 ? ['plush', 'ornate'] : [S.style, S.style];
  const lab = k => `${STYLE_CFG[k].icon} ${STYLE_CFG[k].name}`;
  $('#optA').textContent = lab(keys[0]); $('#optB').textContent = lab(keys[1]);
  const bias = rand(0.3, 0.7); // 每次投票结果随机，两款都有机会赢
  let a = 0, b = 0, n = 0;
  const id = setInterval(() => {
    const k = Math.floor(rand(8, 30)), ka = Math.round(k * clamp(bias + rand(-0.15, 0.15), 0, 1)); a += ka; b += k; n++;
    const pa = Math.round(a / b * 100);
    $('#voteCount').textContent = b; $('#barA').style.width = pa + '%'; $('#barB').style.width = (100 - pa) + '%';
    $('#pctA').textContent = pa + '%'; $('#pctB').textContent = (100 - pa) + '%';
    if (n % 3 === 0) chat(names[n % names.length], '投给了 ' + lab(ka > k / 2 ? keys[0] : keys[1]));
    if (n > 14) {
      clearInterval(id);
      const win = pa >= 50 ? keys[0] : keys[1];
      voteWin = win;
      $('#voteSub').textContent = `投票结束 · ${Math.max(pa, 100 - pa)}% 观众选了「${STYLE_CFG[win].name}」，等待主播确认`;
      $('#voteOk').textContent = `换上「${STYLE_CFG[win].name}」`;
      $('#voteRow').style.display = 'flex';
    }
  }, 160);
}
let voteWin = 'plush';
$('#voteOk').onclick = () => {
  $('#vote').classList.remove('show'); voting = false;
  S.style = STYLES[voteWin] ? voteWin : S.style; setOutfit(true);
  chat('系统', `主播换上了 ${STYLE_CFG[S.style].icon} ${STYLE_CFG[S.style].name}`);
};
// 主播端「换款」：已换装时在两款之间切换，方便对比
($('#btnStyle') || {}).onclick = () => {
  if (!S.outfit) return;
  const ks = Object.keys(STYLES), next = ks[(ks.indexOf(S.style) + 1) % ks.length];
  if (next === S.style) return;
  S.style = next; S.outfitT = 0;
  settled.length = 0; hoodPile.fill(0); shPile['-1'].fill(0); shPile['1'].fill(0);
  say(`换成${STYLE_CFG[next].name}啦`, 1200);
  chat('系统', `主播换上了 ${STYLE_CFG[next].icon} ${STYLE_CFG[next].name}`);
};
$('#voteLater').onclick = () => { $('#vote').classList.remove('show'); voting = false; };
$('#btnVote').onclick = startVote;
$('#btnGift').onclick = gift;
$('#btnHud').onclick = () => { S.hud = !S.hud; $('#hud').classList.toggle('show', S.hud); $('#btnHud').classList.toggle('on', S.hud); };
// 按键反馈：键盘快捷键也让对应按钮「按下」一下
function flash(el) { if (!el) return; el.classList.add('hit'); clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove('hit'), 180); }
const mascotHit = (x, y) => { const hw = M.size, hh = hw * mascot.h / mascot.w; return Math.abs(x - M.x) < hw * 0.55 && y < M.y + 10 && y > M.y - hh; };
const ptr = e => { const r = cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
let dragging = false;
cv.addEventListener('pointerdown', e => {
  const { x, y } = ptr(e);
  if (mascotHit(x, y)) { startVote(); return; } // 挂件 = 换装入口
  if (S.mode === 'mock') { MK.x = x; MK.y = y; dragging = true; cv.style.cursor = 'grabbing'; }
});
cv.addEventListener('pointermove', e => {
  const { x, y } = ptr(e);
  if (S.mode === 'mock' && e.buttons && dragging) { MK.x = x; MK.y = y; return; }
  M.hover = mascotHit(x, y);
  cv.style.cursor = M.hover ? 'pointer' : S.mode === 'mock' ? 'grab' : 'default';
});
addEventListener('pointerup', () => { if (dragging) { dragging = false; cv.style.cursor = S.mode === 'mock' ? 'grab' : 'default'; } });
cv.addEventListener('pointerleave', () => { M.hover = false; });
document.querySelectorAll('#mock button').forEach(b => b.onclick = () => mockAct(b.dataset.k));
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return; // 不抢 Cmd+R 之类的浏览器快捷键
  const k = { s: 'shake', r: 'roar', b: 'blink', m: 'smile', t: 'tilt', n: 'nod', l: 'look', v: 'talk', k: 'kiss', e: 'brow', f: 'frown', p: 'puff' }[e.key.toLowerCase()];
  if (k && S.mode === 'mock') { mockAct(k); flash(document.querySelector(`#mock [data-k="${k}"]`)); }
  if (e.key.toLowerCase() === 'g') { gift(); flash($('#btnGift')); }
  if (e.key.toLowerCase() === 'd') { $('#btnHud').click(); flash($('#btnHud')); }
});

$('#goMock').onclick = () => {
  S.mode = 'mock'; $('#start').remove(); $('#mock').classList.add('show'); stage.classList.add('mockmode');
  chat('系统', '演示模式：拖动画面移动"脸"，下方按钮模拟表情');
};
$('#goCam').onclick = async () => {
  try {
    status('正在请求摄像头权限…');
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = stream; await video.play();
    await initTracker();
    S.mode = 'cam'; $('#start').remove();
    chat('系统', '欢迎来到岚芽的冬日直播间 ❄️');
  } catch (err) {
    console.error(err);
    status(err && err.name === 'NotAllowedError' ? '摄像头权限被拒绝，可以先用演示模式体验' : '摄像头或模型加载失败：' + (err.message || err) + '，可以先用演示模式');
  }
};

Promise.all([loadMascot(), loadHood(), loadParts()]).then(() => { M.x = W * 0.2; M.y = H * 0.8; requestAnimationFrame(frame); });

window.__dbg = { PM, SH, moveTo, perchPos, R, emotes, mockAct, MASCOT_RIG, mascot, S, F, M, settled, flakes, feedFace, HOOD, FL, PARTS, STYLES };
