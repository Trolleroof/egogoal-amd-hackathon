const pptxgen = require('pptxgenjs');
const path = require('path');

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'MESSI';
pptx.subject = 'AMD Developer Hackathon - Unicorn Track';
pptx.title = 'MESSI: From one penalty kick to a humanoid that scores';
pptx.company = 'AMD Developer Hackathon';
pptx.lang = 'en-US';

// Colors matched exactly from the website's CSS variables
const C = {
  ink: '17211C',       // --ink: #17211c (dark forest black)
  moss: '244736',      // --moss: #244736 (deep moss green)
  lime: 'D7F15A',      // --lime: #d7f15a (electric lime)
  paper: 'F1F0E8',     // --paper: #f1f0e8 (warm off-white)
  line: 'B7BDB1',      // --line: #b7bdb1 (soft border gray)
  orange: 'F05A30',    // --orange: #f05a30 (vibrant orange)
  muted: '607067',     // --muted: #607067 (sage gray)
  white: 'FFFFFF'
};

pptx.theme = {
  headFontFace: 'DM Sans',
  bodyFontFace: 'DM Sans',
  lang: 'en-US'
};

// Define Light Master (Beige paper theme matching website homepage)
pptx.defineSlideMaster({
  title: 'LIGHT_MASTER',
  background: { color: C.paper },
  objects: [
    { rect: { x: 0, y: 7.15, w: 13.333, h: 0.02, fill: { color: C.line }, line: { color: C.line } } },
    { text: { text: 'MESSI / SOCCERKICKS TO G1 IN MUJOCO', options: { x: 0.62, y: 7.22, w: 7.0, h: 0.15, fontFace: 'DM Mono', fontSize: 7, color: C.muted, bold: true, margin: 0 } } }
  ],
  slideNumber: { x: 12.45, y: 7.22, color: C.muted, fontFace: 'DM Mono', fontSize: 7 }
});

// Define Dark Master (Dark forest theme matching website footer and sections)
pptx.defineSlideMaster({
  title: 'DARK_MASTER',
  background: { color: C.ink },
  objects: [
    { rect: { x: 0, y: 7.15, w: 13.333, h: 0.02, fill: { color: '24322B' }, line: { color: '24322B' } } },
    { text: { text: 'MESSI / SOCCERKICKS TO G1 IN MUJOCO', options: { x: 0.62, y: 7.22, w: 7.0, h: 0.15, fontFace: 'DM Mono', fontSize: 7, color: C.line, bold: true, margin: 0 } } }
  ],
  slideNumber: { x: 12.45, y: 7.22, color: C.line, fontFace: 'DM Mono', fontSize: 7 }
});

const root = __dirname;
const img = (p) => path.join(root, p);
const frame = img('outputs/validation_frames/zy83M97XuTM_t120.jpg');
const frame2 = img('outputs/validation_frames/yfvj7E14lAM_t90.jpg');
const source = img('outputs/soccerkicks_frames/12_penalty.jpg');

// Parses Markdown-style '*' markers into pptxgenjs rich text runs
// Words wrapped in '*' will use the serif italic "Instrument Serif" font
function parseRichText(str, defaultOpts = {}) {
  const runs = [];
  const parts = str.split('*');
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      // Italic / serif part (e.g. *find the net.*)
      runs.push({
        text: part,
        options: {
          fontFace: 'Instrument Serif',
          italic: true,
          bold: false,
          color: defaultOpts.italicColor || defaultOpts.color || C.ink
        }
      });
    } else {
      // Sans-serif / bold part
      runs.push({
        text: part,
        options: {
          fontFace: defaultOpts.fontFace || 'DM Sans',
          bold: defaultOpts.bold !== undefined ? defaultOpts.bold : true,
          italic: false,
          color: defaultOpts.color || C.ink
        }
      });
    }
  });
  return runs;
}

// Custom text utility to render parsed rich text with default layouts
function text(slide, str, x, y, w, h, opts = {}) {
  let textObj;
  const isString = typeof str === 'string';
  
  if (isString && str.includes('*')) {
    textObj = parseRichText(str, opts);
  } else {
    textObj = str;
  }
  
  const addTextOpts = {
    x, y, w, h,
    margin: 0,
    fontFace: opts.fontFace || 'DM Sans',
    fontSize: opts.fontSize || 18,
    color: opts.color || C.ink,
    bold: opts.bold || false,
    italic: opts.italic || false,
    fit: 'shrink',
    valign: opts.valign || 'middle',
    align: opts.align || 'left',
    paraSpaceAfterPt: opts.paraSpaceAfterPt || 0,
    breakLine: false
  };
  
  if (opts.bullet) {
    addTextOpts.bullet = opts.bullet;
  }
  
  slide.addText(textObj, addTextOpts);
}

// Renders the section headers matching the website typography and spacing
function title(slide, kicker, heading, sub, isDark = false) {
  const kickerColor = isDark ? C.line : C.muted;
  const headingColor = isDark ? C.paper : C.ink;
  const subColor = isDark ? C.line : C.muted;
  const italicColor = isDark ? C.lime : C.ink;
  
  text(slide, kicker.toUpperCase(), 0.62, 0.4, 8.0, 0.2, { fontSize: 9, color: kickerColor, bold: true, fontFace: 'DM Mono' });
  text(slide, heading, 0.62, 0.68, 10.0, 1.1, { fontSize: 32, bold: true, color: headingColor, italicColor });
  if (sub) {
    text(slide, sub, 0.62, 1.88, 11.0, 0.4, { fontSize: 13, color: subColor, fontFace: 'DM Sans', bold: false });
  }
}

// Renders visual badges / pills
function pill(slide, label, x, y, w, isDark = false, color = C.orange) {
  const textColor = (color === C.lime) ? C.ink : C.paper;
  slide.addShape(pptx.ShapeType.roundRect, { x, y, w, h: 0.28, rectRadius: 0.08, fill: { color }, line: { color } });
  text(slide, label.toUpperCase(), x, y + 0.01, w, 0.22, { fontSize: 7.5, bold: true, color: textColor, align: 'center', fontFace: 'DM Mono' });
}

// Renders minor footnotes
function note(slide, str, x, y, w, isDark = false) {
  text(slide, str, x, y, w, 0.25, { fontSize: 8.5, color: isDark ? C.line : C.muted });
}

// ----------------------------------------------------
// Slide 1: Cover (Light Paper Theme with Hero Card)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  
  // Left Column
  text(s, 'EMBODIED MOTION RESEARCH / 2026', 0.62, 1.0, 6.0, 0.25, { fontSize: 10, color: C.muted, fontFace: 'DM Mono', bold: true });
  text(s, 'Teach a humanoid\nto *find the net.*', 0.62, 1.45, 6.8, 1.6, { fontSize: 38, color: C.ink, bold: true });
  text(s, 'MESSI — Motion Estimation for Soccer Skill Imitation', 0.62, 3.2, 6.8, 0.35, { fontSize: 15, color: C.muted, bold: true });
  
  pill(s, 'TUNED ON AMD MI300X', 0.62, 3.8, 2.2, false, C.orange);
  pill(s, 'VERIFIED IN MUJOCO', 3.0, 3.8, 2.2, false, C.moss);
  
  text(s, 'From one recorded penalty kick to a humanoid that reliably scores — tuned via ROCm on AMD MI300X.', 0.62, 4.4, 6.5, 0.8, { fontSize: 14, color: C.muted, bold: false });
  
  // Right Column: Hero Visual Card (matches CSS styling of website)
  s.addShape(pptx.ShapeType.rect, { x: 7.95, y: 1.15, w: 4.8, h: 5.2, fill: { color: C.lime }, line: { color: C.lime } });
  s.addShape(pptx.ShapeType.rect, { x: 7.8, y: 1.0, w: 4.8, h: 5.2, fill: { color: C.moss }, line: { color: C.moss } });
  
  text(s, 'G1 / 29 DOF', 8.0, 1.2, 2.5, 0.25, { fontSize: 9, color: C.lime, fontFace: 'DM Mono', bold: true });
  text(s, 'TARGET: GOAL LINE', 8.0, 5.8, 3.5, 0.25, { fontSize: 9, color: C.lime, fontFace: 'DM Mono', bold: true });
  
  s.addShape(pptx.ShapeType.ellipse, { x: 11.2, y: 1.2, w: 1.1, h: 1.1, fill: { color: C.moss }, line: { color: C.lime, width: 1.5 } });
  text(s, 'MI300X\nROCm', 11.2, 1.2, 1.1, 1.1, { fontSize: 10, color: C.lime, fontFace: 'DM Mono', bold: true, align: 'center' });
  
  if (source) {
    s.addImage({ path: source, x: 8.0, y: 1.7, w: 4.4, h: 3.8 });
  }
}

// ----------------------------------------------------
// Slide 2: The Thesis (Light Paper Theme)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  title(s, '01 / The thesis', 'Start small.\nMake it *real.*', 'One recorded clip. One humanoid. One outcome that matters: does the ball cross the goal line?');
  
  s.addShape(pptx.ShapeType.line, { x: 0.62, y: 2.5, w: 12.1, h: 0, line: { color: C.line, width: 1 } });
  
  const cols = [
    ['WHY THIS TASK', 'A penalty kick is compact, legible, and easy to score. One motion, one ball, one outcome.'],
    ['HOW WE APPROACHED IT', "Use the dataset's supplied pose, map it onto G1, then refine the trajectory on MI300X instead of inventing motion from scratch."],
    ['WHAT COUNTS AS SUCCESS', 'Zero proxy metrics. The kick only works if the ball crosses the goal line in MuJoCo physics.']
  ];
  
  cols.forEach((c, i) => {
    const x = 0.62 + i * 4.15;
    text(s, `0${i + 1}`, x, 2.8, 1.0, 0.35, { fontSize: 22, color: C.orange, bold: true, fontFace: 'DM Mono' });
    text(s, c[0], x, 3.3, 3.5, 0.25, { fontSize: 10, color: C.ink, bold: true });
    text(s, c[1], x, 3.7, 3.5, 1.6, { fontSize: 14, color: C.muted, bold: false, valign: 'top' });
  });
  
  // Center circle stamp question mark
  s.addShape(pptx.ShapeType.ellipse, { x: 10.5, y: 5.4, w: 1.3, h: 1.3, fill: { color: C.lime }, line: { color: C.lime } });
  text(s, '?', 10.5, 5.4, 1.3, 1.3, { fontSize: 45, color: C.ink, bold: true, align: 'center' });
  text(s, 'THE TEST', 10.5, 6.7, 1.3, 0.2, { fontSize: 8.5, color: C.muted, bold: true, align: 'center', fontFace: 'DM Mono' });
}

// ----------------------------------------------------
// Slide 3: The Pipeline (Light Paper Theme)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  title(s, '02 / Pipeline', 'From source clip\nto *replay.*', 'The story is a sequence of concrete transformations, not a black box.');
  
  const steps = [
    ['01', 'READ THE MOTION', 'Uses SoccerKicks 3D pose outputs. No pose-estimation claim: the project parses the supplied annotations.'],
    ['02', 'RETARGET TO G1', 'Maps the reference motion into a Unitree G1 joint-control trajectory, preserving the signature swing.'],
    ['03', 'TUNE ON MI300X', 'ROCm-based trajectory refinement searches for better power, aim, and contact timing.'],
    ['04', 'VERIFY IN PHYSICS', 'Replays the result in MuJoCo with a real ball, goal geometry, and grass-like rolling friction.']
  ];
  
  steps.forEach((v, i) => {
    const x = 0.62 + i * 3.1;
    const isROCm = (i === 2);
    const boxBg = isROCm ? C.moss : C.paper;
    const borderCol = isROCm ? C.orange : C.line;
    const borderW = isROCm ? 2.5 : 1;
    const numColor = isROCm ? C.lime : C.orange;
    const titleColor = isROCm ? C.paper : C.ink;
    const descColor = isROCm ? C.paper : C.muted;
    
    s.addShape(pptx.ShapeType.roundRect, {
      x, y: 2.7, w: 2.8, h: 3.6,
      rectRadius: 0.05,
      fill: { color: boxBg },
      line: { color: borderCol, width: borderW }
    });
    
    text(s, v[0], x + 0.2, 2.9, 0.8, 0.35, { fontSize: 20, color: numColor, bold: true, fontFace: 'DM Mono' });
    text(s, v[1], x + 0.2, 3.4, 2.4, 0.4, { fontSize: 13, color: titleColor, bold: true });
    text(s, v[2], x + 0.2, 4.0, 2.4, 2.0, { fontSize: 11, color: descColor, fontFace: 'DM Sans', valign: 'top' });
    
    if (i < 3) {
      text(s, '→', x + 2.8, 4.2, 0.3, 0.4, { fontSize: 24, color: C.orange, bold: true, align: 'center' });
    }
  });
}

// ----------------------------------------------------
// Slide 4: Evidence (Light Paper Theme with Shadow Offset)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  title(s, '03 / Evidence', 'See the retargeted\nkick *run.*', 'Generated artifacts make the pipeline visible: source motion, retargeted control, and physics validation.');
  
  const imgY = 2.65;
  const imgW = 3.7;
  const imgH = 2.5;
  
  // 1. Source Image
  s.addShape(pptx.ShapeType.rect, { x: 0.62, y: imgY, w: imgW, h: imgH, fill: { color: C.white }, line: { color: C.line, width: 1 } });
  if (source) s.addImage({ path: source, x: 0.62, y: imgY, w: imgW, h: imgH });
  text(s, 'SOURCE / SOCCERKICKS', 0.62, imgY + imgH + 0.15, imgW, 0.25, { fontSize: 9, color: C.muted, bold: true, fontFace: 'DM Mono' });
  
  // 2. Replay Frame (Hero image with orange shadow!)
  s.addShape(pptx.ShapeType.rect, { x: 4.82 + 0.1, y: imgY + 0.1, w: imgW, h: imgH, fill: { color: C.orange }, line: { color: C.orange } });
  s.addShape(pptx.ShapeType.rect, { x: 4.82, y: imgY, w: imgW, h: imgH, fill: { color: C.white }, line: { color: C.ink, width: 1.5 } });
  if (frame) s.addImage({ path: frame, x: 4.82, y: imgY, w: imgW, h: imgH });
  text(s, 'REPLAY / G1 IN MUJOCO', 4.82, imgY + imgH + 0.15, imgW, 0.25, { fontSize: 9, color: C.orange, bold: true, fontFace: 'DM Mono' });
  
  // 3. Validation Frame
  s.addShape(pptx.ShapeType.rect, { x: 9.02, y: imgY, w: imgW, h: imgH, fill: { color: C.white }, line: { color: C.line, width: 1 } });
  if (frame2) s.addImage({ path: frame2, x: 9.02, y: imgY, w: imgW, h: imgH });
  text(s, 'TUNING / PYTORCH + ROCm', 9.02, imgY + imgH + 0.15, imgW, 0.25, { fontSize: 9, color: C.moss, bold: true, fontFace: 'DM Mono' });
  
  note(s, 'The current artifacts are real execution outputs, not concept renders or storyboard frames.', 0.62, 6.2, 10.0);
}

// ----------------------------------------------------
// Slide 5: AMD Platform (Dark Forest Green/Ink Theme)
// ----------------------------------------------------
{
  const s = pptx.addSlide('DARK_MASTER');
  title(s, '04 / AMD Platform', 'ROCm-tuned\n*performance.*', 'The MI300X is the engine for the parallel trajectory search, not a logo.', true);
  
  // Left side: Large brand box
  s.addShape(pptx.ShapeType.roundRect, { x: 0.62, y: 2.7, w: 5.5, h: 3.5, rectRadius: 0.05, fill: { color: C.moss }, line: { color: C.orange, width: 2 } });
  text(s, 'MI300X', 1.0, 3.1, 4.7, 0.7, { fontSize: 44, color: C.paper, bold: true });
  text(s, 'PyTorch / ROCm', 1.0, 3.9, 4.7, 0.35, { fontSize: 18, color: C.lime, bold: true, fontFace: 'DM Mono' });
  text(s, 'Refining penalty kick trajectories in parallel using hardware-accelerated physics proxies.', 1.0, 4.4, 4.7, 1.4, { fontSize: 14, color: C.paper, bold: false, valign: 'top' });
  
  // Right side: Bullet list
  const bullets = [
    'Differentiable physics proxy runs entirely on GPU',
    'Parallel batch search adjusts kick power, aim, and timing',
    'Honest profiling: rocm-smi usage and wall-clock logs',
    'Focused boundary: no pose-estimation GPU acceleration claimed'
  ];
  
  bullets.forEach((b, i) => {
    const y = 2.8 + i * 0.75;
    text(s, '•', 6.6, y, 0.25, 0.35, { fontSize: 20, color: C.lime, bold: true });
    text(s, b, 7.0, y, 5.7, 0.35, { fontSize: 15, color: C.paper, bold: i === 1 });
  });
  
  note(s, 'Pose annotations are supplied by SoccerKicks; our GPU workload is the trajectory optimization.', 7.0, 5.9, 5.7, true);
}

// ----------------------------------------------------
// Slide 6: Unicorn Track Fit (Light Paper Theme)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  title(s, '05 / Unicorn Track Fit', 'Four pillars of\n*Unicorn Track.*', 'The framing maps directly to the official judging pillars.');
  
  const cards = [
    ['CREATIVITY & ORIGINALITY', 'Dataset → humanoid execution', 'An under-explored bridge from soccer motion data to a concrete robot skill.'],
    ['PRODUCT / MARKET POTENTIAL', 'A foundation for video-to-skill', 'Sports training, embodied AI, entertainment, and robotics research.'],
    ['COMPLETENESS', 'One tight core deliverable', 'Retarget → GPU-tune → verify in real MuJoCo physics. No half-finished features.'],
    ['USE OF AMD PLATFORMS', 'Meaningful MI300X work', 'The scoring-tune optimization runs on PyTorch / ROCm on Radeon GPU.']
  ];
  
  cards.forEach((c, i) => {
    const x = 0.62 + (i % 2) * 6.15;
    const y = 2.65 + Math.floor(i / 2) * 1.8;
    const isSpecial = (i === 2 || i === 3); 
    const bg = isSpecial ? 'EBF1EE' : C.paper; 
    const borderCol = isSpecial ? C.orange : C.line;
    const borderW = isSpecial ? 1.5 : 1;
    
    s.addShape(pptx.ShapeType.roundRect, {
      x, y, w: 5.9, h: 1.5,
      rectRadius: 0.05,
      fill: { color: bg },
      line: { color: borderCol, width: borderW }
    });
    
    text(s, c[0], x + 0.25, y + 0.15, 5.4, 0.2, { fontSize: 8.5, color: C.orange, bold: true, fontFace: 'DM Mono' });
    text(s, c[1], x + 0.25, y + 0.45, 5.4, 0.35, { fontSize: 17, color: C.ink, bold: true });
    text(s, c[2], x + 0.25, y + 0.85, 5.4, 0.55, { fontSize: 11, color: C.muted, valign: 'top' });
  });
}

// ----------------------------------------------------
// Slide 7: Product Vision & Roadmap (Light Paper Theme)
// ----------------------------------------------------
{
  const s = pptx.addSlide('LIGHT_MASTER');
  title(s, '06 / Product Vision', 'What comes\n*next.*', 'The core stays narrow; the platform can expand once the first scoring result is reliable.');
  
  // Left Column
  text(s, 'NOW', 0.62, 2.8, 1.5, 0.25, { fontSize: 10, color: C.orange, bold: true, fontFace: 'DM Mono' });
  text(s, 'One reference clip.\nOne G1 skill.\nOne measurable outcome.', 0.62, 3.2, 4.0, 1.8, { fontSize: 24, bold: true, color: C.ink });
  
  text(s, '→', 4.8, 3.6, 0.7, 0.5, { fontSize: 36, color: C.orange, bold: true, align: 'center' });
  
  // Right Column (Roadmap)
  text(s, 'NEXT / ROADMAP', 5.6, 2.8, 3.0, 0.25, { fontSize: 10, color: C.moss, bold: true, fontFace: 'DM Mono' });
  text(s, 'Reach goals are explicit future work, keeping the core demo honest.', 5.6, 3.1, 7.0, 0.3, { fontSize: 12, color: C.muted });
  
  const tags = [
    ['More reference clips', C.moss],
    ['Multi-target aiming', C.moss],
    ['Goalkeeper avoidance', C.orange], 
    ['Learned residual policy', C.moss],
    ['Sim-to-real research', C.moss]
  ];
  
  tags.forEach((t, i) => {
    // x alignment balances margins exactly: px starts at 5.6 and spans to 5.6 + 3.6 + 3.5 = 12.7
    const px = 5.6 + (i % 2) * 3.6;
    const py = 3.6 + Math.floor(i / 2) * 0.75;
    pill(s, t[0], px, py, 3.5, false, t[1]);
  });
  
  note(s, 'Future work is strictly additive and will be developed once the core kick is solid.', 5.6, 5.8, 7.0);
}

// ----------------------------------------------------
// Slide 8: Close (Dark Forest Theme with Verified Stamp)
// ----------------------------------------------------
{
  const s = pptx.addSlide('DARK_MASTER');
  
  text(s, 'THE CORE CLAIM', 0.62, 1.2, 5.0, 0.25, { fontSize: 10, color: C.line, fontFace: 'DM Mono', bold: true });
  text(s, 'From one recorded penalty kick\nto a humanoid that *reliably scores.*', 0.62, 1.7, 8.5, 1.8, { fontSize: 36, color: C.paper, bold: true });
  text(s, 'Retargeted. Tuned on AMD MI300X. Verified in MuJoCo.', 0.62, 3.7, 8.5, 0.45, { fontSize: 18, color: C.lime, fontFace: 'Instrument Serif', italic: true });
  
  // Stamp visual
  s.addShape(pptx.ShapeType.ellipse, { x: 9.3, y: 1.8, w: 3.2, h: 3.2, fill: { color: C.ink }, line: { color: C.lime, width: 2 } });
  text(s, 'GOAL\nLINE', 9.3, 2.5, 3.2, 1.0, { fontSize: 32, color: C.lime, bold: true, align: 'center' });
  text(s, 'VERIFIED IN MUJOCO', 9.3, 3.7, 3.2, 0.35, { fontSize: 9, color: C.paper, bold: true, align: 'center', fontFace: 'DM Mono' });
  
  text(s, 'MESSI / AMD DEVELOPER HACKATHON ACT II', 0.62, 6.2, 6.0, 0.25, { fontSize: 9, color: C.line, fontFace: 'DM Mono', bold: true });
}

pptx.writeFile({ fileName: path.join(root, 'MESSI_AMD_Hackathon_Strategy.pptx') });
