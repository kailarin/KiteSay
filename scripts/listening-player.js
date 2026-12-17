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
  const heading = document.querySelector('main h1') || document.querySelector('h1');
  if (heading) {
    heading.after(status, stop);
  } else {
    document.body.prepend(status, stop);
  }

  const buttons = [];
  let nativeSample = null;
  let nativeError = null;
  let availableSamples;
  let pending = false;
  let refreshing = false;

  function samplePath(player) {
    const path = new URL(player.src).pathname.slice(1);
    try {
      return decodeURIComponent(path);
    } catch {
      return path;
    }
  }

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
      const name = samplePath(player);
      const available = !availableSamples || availableSamples.has(name);
      button.disabled = pending || !available;
      player.hidden = !available;
      const active = name === nativeSample;
      button.textContent = active ? 'توقف پخش این نمونه' : 'پخش از خروجی سیستم';
      button.setAttribute('aria-label', `${button.textContent} — ${title}`);
      button.setAttribute('aria-pressed', String(active));
    }
  }

  async function refreshNative() {
    if (pending || refreshing) return;
    refreshing = true;
    try {
      const response = await fetch('/local-playback/status');
      if (!response.ok) throw new Error('Playback status failed');
      const state = await response.json();
      if (pending) return;
      availableSamples = new Set(state.samples);
      const newFailure = state.error && state.error !== nativeError;
      nativeError = state.error || null;
      if (newFailure) {
        nativeSample = null;
        status.textContent = nativeError;
      } else if (state.sample !== nativeSample) {
        nativeSample = state.sample;
        const active = buttons.find(([, player]) => samplePath(player) === nativeSample);
        status.textContent = active ? `در حال پخش از خروجی سیستم — ${active[2]}`
          : nativeSample ? 'در حال پخش از خروجی سیستم.' : 'پخش سیستم پایان یافت.';
      }
      updateControls();
    } catch {
      // The next refresh can recover once the server is reachable.
    } finally {
      refreshing = false;
    }
  }

  async function playNative(player, title) {
    pending = true;
    updateControls();
    players.forEach(clip => clip.pause());
    try {
      const sample = samplePath(player);
      const result = await request('/local-playback', {sample});
      nativeSample = result.sample;
      nativeError = null;
      status.textContent = nativeSample === sample ? `در حال پخش از خروجی سیستم — ${title}`
        : 'پخش نمونه پایان یافت.';
    } catch {
      status.textContent = 'خروجی سیستم پاسخ نداد. پخش‌کنندهٔ مرورگر را امتحان کنید.';
    } finally {
      pending = false;
      updateControls();
    }
  }

  async function stopNative() {
    if (!nativeSample) return;
    await request('/local-playback/stop', {});
    nativeSample = null;
    nativeError = null;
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
    const title = player.getAttribute('aria-label') ||
      document.getElementById(player.getAttribute('aria-labelledby'))?.textContent.trim() || 'نمونه';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'speaker-button';
    button.textContent = 'پخش از خروجی سیستم';
    button.setAttribute('aria-label', `پخش از خروجی سیستم — ${title}`);
    player.before(button);
    buttons.push([button, player, title]);
    button.addEventListener('click', () => {
      if (samplePath(player) === nativeSample) return stopPlayback();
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
    player.addEventListener('loadstart', updateControls);
    player.addEventListener('ended', () => {
      if (!nativeSample) status.textContent = 'پخش نمونه پایان یافت.';
      updateControls();
    });
    player.addEventListener('error', () => {
      status.textContent = 'مرورگر فایل را پخش نکرد. «پخش از خروجی سیستم» را بزنید.';
    });
  }
  refreshNative();
  setInterval(() => { if (!document.hidden) refreshNative(); }, 1000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshNative(); });
})();
