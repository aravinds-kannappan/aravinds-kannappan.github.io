// An illustrative star field, independent of the measured evaluation results.
(() => {
  const canvas = document.querySelector('.sky canvas');
  const pen = canvas.getContext('2d');
  if (!pen) return;
  const controls = document.querySelector('.sky [role=group]');
  const buttons = [...controls.children];
  const motion = matchMedia('(prefers-reduced-motion: no-preference)');
  let shape = 0;
  const tau = 2 * Math.PI;
  const ink = '#172a3b', orange = '#e35421';
  let seed;
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const noise = () => (random() + random() + random() - 1.5) * 2;
  function star(x, y, r, color) {
    pen.fillStyle = color;
    pen.beginPath();
    pen.moveTo(x, y-r);
    for (let i=0; i<4; i++) {
      const a = tau*i/4;
      pen.quadraticCurveTo(x, y, x+Math.cos(a)*r, y+Math.sin(a)*r);
    }
    pen.fill();
  }
  function draw() {
    seed = 93;
    pen.setTransform(2,0,0,2,600,470);
    pen.clearRect(-300,-235,600,470);
    pen.strokeStyle = '#81868b';
    pen.lineWidth = .65;
    for (const x of [-264,264]) for (const y of [-189,189]) {
      pen.beginPath();
      pen.moveTo(x-5,y); pen.lineTo(x+5,y);
      pen.moveTo(x,y-5); pen.lineTo(x,y+5);
      pen.stroke();
    }
    pen.save();
    pen.rotate(-.48);
    for (let i=0; i<3; i++) {
      pen.beginPath();
      pen.setLineDash(i===1 ? [2,5] : []);
      pen.globalAlpha = i===1 ? .9 : .55;
      pen.ellipse(0,0,286-i*33,158-i*18,0,0,tau);
      pen.stroke();
    }
    pen.setLineDash([]);
    // Project the disk onto a tilted plane. Keep the print-like grain stable on redraw.
    for (let i=0; i<29000; i++) {
      let x,y;
      const r = Math.pow(random(),1.25);
      const scatter = random();
      if (shape === 0) {
        const arm = i%3;
        const angle = arm*tau/3 - 5.6*Math.sqrt(r+.05) + noise()*(.095+.065*r) + (scatter<.25 ? tau*random() : 0);
        const scale = 250*r + noise()*(5+8*r);
        x = scale*Math.cos(angle);
        y = .53*scale*Math.sin(angle) + noise()*(6+6*r);
      } else if (shape === 1) {
        const angle = tau*random();
        x = 235*r*Math.cos(angle) + 12*noise();
        y = 130*r*Math.sin(angle) + 12*noise();
      } else {
        const a = i%9*2.4, d = 40 + i%9*19;
        x = d*Math.cos(a) + noise()*(21+40*r);
        y = d*Math.sin(a)*.54 + noise()*(12+30*r);
      }
      const size = .32 + random()**3 * 1.08;
      pen.globalAlpha = (.22+.78*random()) * (1-.75*r**4);
      pen.fillStyle = random() < .115 ? orange : ink;
      pen.fillRect(x,y,size,size);
    }
    for (let i=0; i<650; i++) {
      const x = noise()*121, y = noise()*80;
      pen.globalAlpha = random()*.8+.2;
      if (Math.abs(x)<248 && Math.abs(y)<140) star(x,y,random()**4*3.6+.6,i%6 ? ink : orange);
    }
    pen.restore();
    for (const [x,y,size,color] of [[-192,-99,9,ink],[151,-154,13,orange],[217,55,7,ink],[-144,146,11,orange],[-48,-165,5,ink],[79,152,6,ink],[231,-79,5,orange],[-225,24,6,orange]]) {
      star(x,y,size,color);
    }
  }
  buttons.forEach((button,index) => button.addEventListener('click', () => {
    if (index === shape) return;
    shape = index;
    buttons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    canvas.setAttribute('aria-label', button.textContent + ' galaxy illustration');
    draw();
    if (motion.matches) canvas.animate([{opacity: .4},{opacity: 1}], {duration: 360});
  }));
  controls.hidden = false;
  draw();
})();
