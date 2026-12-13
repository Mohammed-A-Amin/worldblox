function initializeGenerationWalkthrough() {
  const figure = document.querySelector('#generation-walkthrough');
  if (!figure) return;

  // Keep these times aligned with the chapter frames in the encoded walkthrough.
  const stages = [
    { key: 'map', start: 0, edges: ['map-terrain', 'map-jev'] },
    { key: 'terrain', start: 2.8, edges: ['map-terrain'] },
    { key: 'roads', start: 5.32, edges: ['terrain-roads'] },
    { key: 'jev', start: 8.12, inspect: 14.5, edges: ['map-jev'] },
    { key: 'mesh', start: 21.24, edges: ['roads-mesh', 'jev-mesh'] },
    { key: 'studio', start: 24.76, edges: ['mesh-studio'] },
  ];
  const jevPhases = [
    { key: 'jev-inputs', start: 8.12, edges: ['map-jev'] },
    { key: 'jev', start: 13.04, edges: ['map-jev'] },
    { key: 'jev-recipes', start: 17.96, edges: ['jev-mesh'] },
  ];
  // On a paused chapter, show the settled image just past the film's transition.
  const chapterOffset = .8;

  const video = figure.querySelector('#generation-video');
  const dissolve = figure.querySelector('.replay-dissolve');
  const frameContext = dissolve.getContext('2d', { alpha: false });
  const playButton = figure.querySelector('[data-replay-play]');
  const clock = figure.querySelector('[data-replay-clock]');
  const readout = figure.querySelector('.replay-readout');
  const captionPanel = figure.querySelector('#generation-caption');
  const title = figure.querySelector('[data-replay-title]');
  const method = figure.querySelector('[data-replay-method]');
  const description = figure.querySelector('[data-replay-copy]');
  const announcement = figure.querySelector('[data-replay-announcement]');
  const transcript = figure.querySelector('.replay-transcript');
  const chapterLinks = [...figure.querySelectorAll('[data-replay-deep-link]')];
  const buttons = new Map([...figure.querySelectorAll('[data-replay-stage]')]
    .map(button => [button.dataset.replayStage, button]));
  const descriptions = new Map([...transcript.querySelectorAll('[data-replay-description]')]
    .map(item => [item.dataset.replayDescription, item]));
  const network = figure.querySelector('.replay-network');
  const edges = [...network.querySelectorAll('[data-replay-edge]')];
  for (const edge of edges) {
    const current = edge.cloneNode(false);
    current.removeAttribute('data-replay-edge');
    current.removeAttribute('marker-end');
    current.setAttribute('class', 'replay-current');
    current.setAttribute('pathLength', '100');
    edge.after(current);
  }
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');

  let allowAutoplay = true;
  let inView = false;
  let requestedTime = null;
  let frameRequest = null;
  let displayedStep = '';
  let displayedPhase;
  let seekFade = null;
  let captionFade = null;
  let loadingSeekSource = false;
  let seekSourceURL = '';
  let hasError = false;
  let transcriptWasOpen = false;

  function clearSeekFrame() {
    seekFade?.cancel();
    seekFade = null;
    dissolve.hidden = true;
  }

  function holdSeekFrame() {
    if (motionPreference.matches || !frameContext || typeof dissolve.animate !== 'function') return;
    if (video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
    // If another jump interrupts the fade, hold the composite the viewer actually sees.
    frameContext.globalAlpha = dissolve.hidden ? 1 : 1 - Number(getComputedStyle(dissolve).opacity);
    try {
      frameContext.drawImage(video, 0, 0, dissolve.width, dissolve.height);
    } catch {
      clearSeekFrame();
      return;
    } finally {
      frameContext.globalAlpha = 1;
    }
    seekFade?.cancel();
    seekFade = null;
    dissolve.hidden = false;
  }

  function revealSeekFrame() {
    if (dissolve.hidden || seekFade || video.seeking || requestedTime !== null ||
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
    const fade = dissolve.animate([{ opacity: 1 }, { opacity: 0 }], {
      duration: 440, easing: 'ease-in-out', fill: 'forwards'
    });
    seekFade = fade;
    fade.onfinish = () => {
      if (seekFade === fade) clearSeekFrame();
    };
  }

  let displayedSecond = -1;
  function clockTime(seconds) {
    return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
  }

  function render(time = requestedTime ?? video.currentTime) {
    if (hasError) return;
    const second = Math.floor(time);
    if (second !== displayedSecond && Number.isFinite(video.duration)) {
      displayedSecond = second;
      clock.textContent = clockTime(second) + ' / ' + clockTime(Math.floor(video.duration));
    }
    const index = stages.findLastIndex(stage => time >= stage.start);
    const stage = stages[Math.max(index, 0)];
    const phase = stage.key === 'jev' ? jevPhases.findLast(item => time >= item.start) : stage;
    if (stage.key !== displayedStep) {
      displayedStep = stage.key;
      for (const [key, button] of buttons) {
        if (key === stage.key) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      }
      if (method) method.textContent = buttons.get(stage.key).querySelector('.stage-method').textContent;
    }
    if (displayedPhase !== phase.key) {
      for (const edge of edges) {
        edge.classList.toggle('is-active', phase.edges.includes(edge.dataset.replayEdge));
      }
      const caption = descriptions.get(phase.key);
      title.textContent = caption.dataset.replayHeading ?? buttons.get(stage.key).querySelector('.stage-name').textContent;
      description.replaceChildren(...Array.from(caption.childNodes, node => node.cloneNode(true)));
      if (displayedPhase && !motionPreference.matches && typeof captionPanel.animate === 'function') {
        captionFade?.cancel();
        captionFade = captionPanel.animate([{ opacity: .65 }, { opacity: 1 }], {
          duration: 210, easing: 'ease-out'
        });
      }
      displayedPhase = phase.key;
    }
    if (!motionPreference.matches) {
      network.style.setProperty('--current-offset', -(time * 65 % 100));
    }
  }

  function jumpTo(time) {
    holdSeekFrame();
    requestedTime = time;
    applySeek();
    render(time);
  }

  function applySeek() {
    if (requestedTime === null || video.readyState < HTMLMediaElement.HAVE_METADATA) return;
    const target = Math.min(requestedTime, Math.max(0, video.duration - .04));
    // Some static hosts stream the MP4 but do not serve byte-range requests.
    // Buffer the film once when the host cannot seek to this chapter.
    const canSeek = video.seekable.length && target <= video.seekable.end(video.seekable.length - 1);
    if (target > 0 && !canSeek && !seekSourceURL) {
      if (!loadingSeekSource) loadSeekSource();
      return;
    }
    video.currentTime = target;
    requestedTime = null;
  }

  async function loadSeekSource() {
    loadingSeekSource = true;
    try {
      // Use a separate request so the browser can finish it while the media preload is paused.
      const fullFile = new URL(video.querySelector('source').src);
      fullFile.searchParams.set('playback', 'full');
      const response = await fetch(fullFile);
      if (!response.ok) throw new Error('Walkthrough download failed');
      seekSourceURL = URL.createObjectURL(await response.blob());
      video.src = seekSourceURL;
    } catch {
      showMediaError();
    } finally {
      loadingSeekSource = false;
    }
  }

  function updatePlaybackButton() {
    const action = video.paused ? 'Play' : 'Pause';
    playButton.setAttribute('aria-label', action);
    playButton.title = action;
    playButton.toggleAttribute('data-playing', !video.paused);
  }

  function animate() {
    frameRequest = null;
    render();
    if (!video.paused) frameRequest = requestAnimationFrame(animate);
  }

  function startPlayback() {
    if (hasError) return;
    video.play().catch(updatePlaybackButton);
  }

  function updateAutoplay() {
    if (!inView || !allowAutoplay || motionPreference.matches || requestedTime !== null) return;
    if (video.paused) startPlayback();
  }

  function openLinkedChapter() {
    const link = chapterLinks.find(item => item.hash === location.hash);
    if (hasError || !link) return;
    const stage = stages.find(item => item.key === link.dataset.replayDeepLink);
    video.pause();
    allowAutoplay = !motionPreference.matches;
    const start = stage.start + chapterOffset;
    jumpTo(motionPreference.matches ? stage.inspect ?? start : start);
    updateAutoplay();
  }

  function showMediaError() {
    if (hasError) return;
    hasError = true;
    clearSeekFrame();
    captionFade?.cancel();
    video.pause();
    video.controls = true;
    playButton.hidden = true;
    chapterLinks.forEach(link => { link.hidden = true; });
    buttons.forEach(button => { button.disabled = true; });
    transcript.open = true;
    title.textContent = 'Walkthrough video unavailable';
    if (method) method.textContent = '';
    description.textContent = 'Open the GIF or read the six stages below.';
  }

  video.muted = true;
  video.controls = false;
  readout.hidden = false;
  playButton.hidden = false;
  chapterLinks.forEach(link => { link.hidden = false; });
  transcript.open = false;
  for (const stage of stages) {
    const button = buttons.get(stage.key);
    button.disabled = false;
    button.addEventListener('click', () => {
      allowAutoplay = false;
      video.pause();
      jumpTo(stage.inspect ?? stage.start + chapterOffset);
      announcement.textContent = 'Paused at ' + title.textContent + '. ' + description.textContent;
    });
  }

  playButton.addEventListener('click', () => {
    if (video.paused) {
      allowAutoplay = true;
      startPlayback();
    } else {
      allowAutoplay = false;
      video.pause();
    }
  });
  video.addEventListener('loadedmetadata', () => {
    applySeek();
    render();
    updateAutoplay();
  });
  video.addEventListener('seeked', () => {
    render();
    revealSeekFrame();
  });
  video.addEventListener('play', () => {
    updatePlaybackButton();
    if (frameRequest === null) frameRequest = requestAnimationFrame(animate);
  });
  video.addEventListener('pause', () => {
    updatePlaybackButton();
    if (!hasError) render();
  });
  video.addEventListener('error', showMediaError);
  video.querySelector('source').addEventListener('error', showMediaError);
  motionPreference.addEventListener('change', () => {
    if (motionPreference.matches) {
      video.pause();
      clearSeekFrame();
      captionFade?.cancel();
    }
    else updateAutoplay();
    if (!hasError) render();
  });
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting && entry.intersectionRatio >= .35;
      if (inView) updateAutoplay();
      else video.pause();
    }, { threshold: .35 });
    observer.observe(video);
  }
  window.addEventListener('resize', () => {
    if (!hasError) render();
  });
  window.addEventListener('hashchange', openLinkedChapter);
  chapterLinks.forEach(link => link.addEventListener('click', () => {
    if (link.hash === location.hash) openLinkedChapter();
  }));
  window.addEventListener('beforeprint', () => {
    transcriptWasOpen = transcript.open;
    transcript.open = true;
  });
  window.addEventListener('afterprint', () => {
    transcript.open = transcriptWasOpen;
  });

  render();
  openLinkedChapter();
  // A cached source error can arrive before this deferred script attaches its listeners.
  if (video.error || (video.currentSrc && video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE)) showMediaError();
}

initializeGenerationWalkthrough();

function initializeCityClip(video) {
  if (!('IntersectionObserver' in window)) return;
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
  let inView = false;
  let resumeOnEntry = true;
  let automaticPauses = 0;

  function pauseForPolicy() {
    if (video.paused) return;
    // The native pause event arrives later, including for pauses we request.
    automaticPauses++;
    resumeOnEntry = true;
    video.pause();
  }

  function autoplayIfAllowed() {
    if (inView && !document.hidden && !motionPreference.matches && resumeOnEntry && video.paused) {
      resumeOnEntry = false;
      video.play().catch(() => {
        // The native Play button remains available when the browser blocks autoplay.
      });
    }
  }

  video.addEventListener('pause', () => {
    if (automaticPauses > 0) automaticPauses--;
    else resumeOnEntry = false;
  });
  // Native controls change paused state before their play/pause events are delivered.
  for (const eventName of ['pointerdown', 'keydown']) {
    video.addEventListener(eventName, () => { resumeOnEntry = false; });
  }
  video.addEventListener('play', () => {
    if (!video.paused) resumeOnEntry = false;
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pauseForPolicy();
    else autoplayIfAllowed();
  });
  motionPreference.addEventListener('change', () => {
    if (motionPreference.matches) pauseForPolicy();
    else autoplayIfAllowed();
  });
  const observer = new IntersectionObserver(([entry]) => {
    const visible = entry.isIntersecting && entry.intersectionRatio >= .35;
    if (inView === visible) return;
    inView = visible;
    if (inView) autoplayIfAllowed();
    else pauseForPolicy();
  }, { threshold: .35 });
  observer.observe(video);
}

document.querySelectorAll('[data-city-clip]').forEach(initializeCityClip);

const links = [...document.querySelectorAll('.contents a')];
const sections = links.map(link => document.querySelector(link.hash));
function updateContents() {
  const marker = document.querySelector('.mast').offsetHeight + 36;
  const active = sections.filter(section => section.getBoundingClientRect().top <= marker).at(-1);
  for (const [index, link] of links.entries()) {
    if (sections[index] === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
let scheduled = false;
function scheduleContents() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    updateContents();
  });
}
window.addEventListener('scroll', scheduleContents, {passive: true});
window.addEventListener('resize', scheduleContents);
updateContents();

// Keep links to sections from the original overview working after the report was combined.
const overviewAliases = { places: 'cities', team: 'timeline', 'related-work': 'motivation' };
function resolveOverviewAlias() {
  const oldOverviewId = location.hash.slice(1);
  if (Object.hasOwn(overviewAliases, oldOverviewId)) {
    location.replace('#' + overviewAliases[oldOverviewId]);
  }
}
window.addEventListener('hashchange', resolveOverviewAlias);
resolveOverviewAlias();
