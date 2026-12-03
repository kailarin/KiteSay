(() => {
  const players = [...document.querySelectorAll('audio[src]')];
  if (!players.length) return;
  const styles = document.createElement('style');
  styles.textContent = `
    .speaker-button { font: inherit; margin-block: .4rem; padding: .2rem .75rem; }
    .speaker-button:focus-visible { outline: 2px solid #185667; outline-offset: 3px; }
  `;
  document.head.append(styles);
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  status.textContent = 'اگر صدای مرورگر را نمی‌شنوید، «پخش از خروجی سیستم» را بزنید.';
  const stop = document.createElement('button');
  stop.type = 'button';
  stop.className = 'speaker-button';
  stop.textContent = 'توقف پخش';
  stop.disabled = true;
  document.querySelector('main h1').after(status, stop);

  const buttons = [];
  let nativeSample = null;
  let timer;
  let pending = false;

  async function request(path, data) {
    const response = await fetch(path, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    if (!response.ok) throw new Error('Playback request failed');
    return response.json();
  }

  function updateControls() {
    stop.disabled = pending || !(nativeSample || players.some(player => !player.paused));
    for (const [button, player, title] of buttons) {
      button.disabled = pending;
      const active = player.getAttribute('src') === nativeSample;
      button.textContent = active ? 'توقف پخش این نمونه' : 'پخش از خروجی سیستم';
      button.setAttribute('aria-label', `${button.textContent} — ${title}`);
      button.setAttribute('aria-pressed', String(active));
    }
  }

  async function playNative(player, title) {
    pending = true;
    updateControls();
    players.forEach(clip => clip.pause());
    try {
      const sample = player.getAttribute('src');
      const result = await request('/local-playback', {sample});
      nativeSample = sample;
      status.textContent = `در حال پخش از خروجی سیستم — ${title}`;
      clearTimeout(timer);
      timer = setTimeout(() => {
        nativeSample = null;
        status.textContent = 'پخش نمونه پایان یافت.';
        updateControls();
      }, result.seconds * 1000 + 300);
    } catch {
      status.textContent = 'خروجی سیستم پاسخ نداد. پخش‌کنندهٔ مرورگر یا پیوند دریافت فایل را امتحان کنید.';
    } finally {
      pending = false;
      updateControls();
    }
  }

  async function stopNative() {
    if (!nativeSample) return;
    await request('/local-playback/stop', {});
    nativeSample = null;
    clearTimeout(timer);
  }

  async function stopPlayback() {
    pending = true;
    updateControls();
    players.forEach(player => player.pause());
    try {
      await stopNative();
      status.textContent = 'پخش متوقف شد.';
    } catch {
      status.textContent = 'توقف پخش از خروجی سیستم تأیید نشد.';
    } finally {
      pending = false;
      updateControls();
    }
  }
  stop.addEventListener('click', stopPlayback);

  for (const player of players) {
    const title = document.getElementById(player.getAttribute('aria-labelledby'))?.textContent.trim() || 'نمونه';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'speaker-button';
    button.textContent = 'پخش از خروجی سیستم';
    button.setAttribute('aria-label', `پخش از خروجی سیستم — ${title}`);
    player.before(button);
    buttons.push([button, player, title]);
    button.addEventListener('click', () => {
      if (player.getAttribute('src') === nativeSample) return stopPlayback();
      return playNative(player, title);
    });
    player.addEventListener('playing', async () => {
      if (pending) {
        player.pause();
        return;
      }
      players.forEach(clip => { if (clip !== player) clip.pause(); });
      try {
        await stopNative();
        status.textContent = `پخش در مرورگر — ${title}`;
      } catch {
        player.pause();
        status.textContent = 'توقف پخش از خروجی سیستم تأیید نشد.';
      }
      updateControls();
    });
    player.addEventListener('pause', updateControls);
    player.addEventListener('ended', () => {
      if (!nativeSample) status.textContent = 'پخش نمونه پایان یافت.';
      updateControls();
    });
    player.addEventListener('error', () => {
      status.textContent = 'مرورگر فایل را پخش نکرد. «پخش از خروجی سیستم» را بزنید.';
    });
  }
})();
