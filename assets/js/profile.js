(() => {
  const menu = document.querySelector('.menu');
  const nav = document.querySelector('#sections');
  const setMenu = open => {
    menu.setAttribute('aria-expanded', String(open));
    menu.textContent = open ? 'Close' : 'Menu';
  };
  menu.hidden = false;
  menu.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
  nav.addEventListener('click', () => setMenu(false));
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      setMenu(false);
      menu.focus();
    }
  });

  const bar = document.querySelector('.progress');
  const links = [...nav.querySelectorAll('a')];
  const sections = links.map(link => document.querySelector(link.hash));
  const studies = [...document.querySelectorAll('.study')];
  const stories = studies.map(study => study.querySelector('.story'));
  const group = document.querySelector('.studies');
  // Build the outline from the actual post headings, preserving their fragment URLs.
  const essays = [...document.querySelectorAll('.essay')].map(essay => {
    const outline = essay.querySelector('.contents');
    const headings = [...essay.querySelectorAll('.prose h2[id]')];
    const contents = outline.querySelector('ol');
    const anchors = headings.map(heading => {
      const link = document.createElement('a');
      link.href = '#' + encodeURIComponent(heading.id);
      link.textContent = heading.textContent;
      const item = document.createElement('li');
      item.append(link);
      contents.append(item);
      return link;
    });
    if (headings.length > 1) {
      outline.hidden = false;
      const panel = outline.querySelector('details');
      panel.open = matchMedia('(min-width: 62rem)').matches;
      panel.addEventListener('toggle', queue);
    }
    return {essay, headings, anchors};
  });
  const archive = document.querySelector('.writing-year');
  let pending = false;

  // Use the content midpoint, so shorter projects get the same treatment as long ones.
  function sync() {
    pending = false;
    const end = document.documentElement.scrollHeight - innerHeight;
    const fraction = end > 0 ? Math.max(0, Math.min(1, scrollY / end)) : 0;
    bar.style.transform = 'scaleX(' + fraction + ')';
    const article = essays.find(item => item.essay.getClientRects().length);
    if (article || archive?.getClientRects().length) {
      links.forEach(link => {
        if (link.hash === '#writing') link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
      if (article) {
        const {headings, anchors} = article;
        let index = -1;
        headings.forEach((heading, i) => {
          if (heading.getBoundingClientRect().top <= innerHeight * .3) index = i;
        });
        if (fraction === 1) index = headings.length - 1;
        anchors.forEach((anchor, i) => {
          if (index === i) anchor.setAttribute('aria-current', 'location');
          else anchor.removeAttribute('aria-current');
        });
      }
      return;
    }
    if (!group?.getClientRects().length) {
      links.forEach(link => link.removeAttribute('aria-current'));
      return;
    }
    const center = innerHeight / 2;
    let distance = Infinity, nearest = 0, current = 0;
    stories.forEach((story, index) => {
      const box = story.getBoundingClientRect();
      const delta = Math.abs(box.top + box.height / 2 - center);
      if (delta < distance) { nearest = index; distance = delta; }
    });
    sections.forEach((section, index) => {
      if (section.getBoundingClientRect().top <= innerHeight * .34) current = index;
    });
    if (fraction === 1) current = links.length - 1;
    studies.forEach((study, index) => study.classList.toggle('active', index === nearest));
    links.forEach((link, index) => {
      if (index === current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  function queue() {
    if (!pending) requestAnimationFrame(sync);
    pending = true;
  }
  group?.classList.add('guided');
  sync();
  addEventListener('scroll', queue, {passive: true});
  addEventListener('resize', queue);
  addEventListener('pageshow', queue);
  document.querySelector('#experience details')?.addEventListener('toggle', queue);
})();
