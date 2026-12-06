'use strict';

import {joinBoundaryLines, project, boundaryPath, tooltipPosition} from './climate.mjs';

let analysis;
let outlines = {};
let mapBoundaries = [];
let climateHoverTarget = null;
let selectedSpecies = 'lilac';
let selectedRegion = 'All sites';
const $ = (selector) => document.querySelector(selector);
const fmt = (value) => value.toLocaleString('en-US');
const signed = (value, digits = 1) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(digits)}`;
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (char) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
const siteLookup = new Map();
const pages = ['overview', 'climate', 'plant', 'pace'];

function navigate() {
  if (!analysis) return;
  hideClimateTooltip();
  const hash = location.hash.slice(1);
  const page = pages.includes(hash) ? hash : 'plant';
  for (const name of pages) $(`#${name}-view`).hidden = name !== page;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.dataset.page === page) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const titles = {plant: 'Plant clock', climate: 'Climate clock', overview: 'Overview', pace: 'Keeping pace'};
  document.title = `Two Clocks · ${titles[page]}`;
}

function renderSpecies() {
  const max = Math.max(5, Math.ceil(Math.max(...analysis.species.filter((s) => s.range).map((s) => s.range[1]))));
  const min = Math.min(0, Math.floor(Math.min(...analysis.species.filter((s) => s.range).map((s) => s.range[0]))));
  const pct = (n) => 100 * (n - min) / (max - min);
  $('#species-list').innerHTML = analysis.species.map((species) => `
    <button type="button" class="species-row" data-species="${species.id}" aria-pressed="${species.id === selectedSpecies}" ${species.fit ? '' : 'disabled'} aria-label="${escapeHTML(species.name)}: ${species.fit ? `${species.sensitivity.toFixed(1)} days earlier per degree Fahrenheit warmer, ${species.sites} sites. Show scatterplot.` : 'insufficient paired years'}">
      <span><strong>${escapeHTML(species.name)}</strong><small>${fmt(species.sites)} sites · ${fmt(species.points.length)} site-years</small></span>
      ${species.fit ? `<span class="range-track" aria-hidden="true"><span class="range-bar" style="left:${pct(species.range[0])}%;width:${pct(species.range[1]) - pct(species.range[0])}%"></span><span class="range-dot" style="left:${pct(species.sensitivity)}%"></span></span><span class="estimate">${species.sensitivity.toFixed(1)}</span>` : '<span>At least 5 paired years needed</span><span>—</span>'}
    </button>`).join('');
  $('#sensitivity-axis').innerHTML = `<div class="axis-row"><span></span><div class="axis-values">${Array.from({length: max - min + 1}, (_, i) => `<span>${i + min}${i + min === max ? ' days' : ''}</span>`).join('')}</div><span></span></div>`;
  const lilac = analysis.species.find((s) => s.id === 'lilac');
  const maple = analysis.species.find((s) => s.id === 'maple');
  const intro = lilac.fit && maple.fit && Math.abs(lilac.sensitivity - maple.sensitivity) < 0.5
    ? 'Lilac and red maple respond about equally, so the place a species grows, and how much that place warmed, will matter more than the species itself.'
    : 'A larger estimate means flowering is more sensitive to spring warmth. The place a species grows, and how much that place warmed, also shape the change in its bloom date.';
  $('#sensitivity-note').textContent = `${intro} The ranges assume each site-year is independent; a fuller version would allow for sites differing.`;
  for (const button of document.querySelectorAll('[data-species]')) button.addEventListener('click', () => {
    selectedSpecies = button.dataset.species;
    // Keep the focused button in the document for keyboard users.
    for (const row of document.querySelectorAll('[data-species]')) row.setAttribute('aria-pressed', String(row.dataset.species === selectedSpecies));
    renderScatter();
  });
}

function renderScatter() {
  const species = analysis.species.find((s) => s.id === selectedSpecies);
  const svg = $('#scatter');
  $('#scatter-title').textContent = `${species.name}: every site-year`;
  $('#scatter-tooltip').hidden = true;
  if (!species.fit) {
    $('#scatter-subtitle').textContent = 'Not enough paired years to estimate a relationship.';
    svg.innerHTML = '';
    $('#point-count').textContent = 'No eligible site-years';
    $('#download').disabled = true;
    return;
  }
  $('#download').disabled = false;
  $('#scatter-subtitle').textContent = `Each dot compares one spring with that site's own average · r = ${signed(species.fit.r, 2)}`;
  const years = species.points.map((p) => p.year);
  $('#point-count').textContent = `${fmt(species.points.length)} site-years · ${Math.min(...years)}–${Math.max(...years)}`;
  $('#scatter-description').textContent = `${species.name}: ${fmt(species.points.length)} site-years from ${species.sites} sites. Flowers opened an estimated ${species.sensitivity.toFixed(1)} days earlier per degree Fahrenheit warmer, with a 95% range from ${species.range[0].toFixed(2)} to ${species.range[1].toFixed(2)}. Temperature is on the horizontal axis; bloom day relative to each site's mean is on the vertical axis. Negative bloom-day differences mean earlier flowers. Download data for individual values.`;
  const width = 560, height = 440;
  const margin = {top: 15, right: 7, bottom: 53, left: 47};
  const xMax = Math.max(6, Math.ceil(Math.max(...species.points.map((p) => Math.abs(p.x))) / 2) * 2);
  const yMax = Math.max(40, Math.ceil(Math.max(...species.points.map((p) => Math.abs(p.y))) / 20) * 20);
  const x = (value) => margin.left + (value + xMax) / (xMax * 2) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (yMax - value) / (yMax * 2) * (height - margin.top - margin.bottom);
  let markup = `<defs><clipPath id="plot-clip"><rect x="${margin.left}" y="${margin.top}" width="${width - margin.left - margin.right}" height="${height - margin.top - margin.bottom}"/></clipPath></defs>`;
  markup += `<line class="grid-line" x1="${x(0)}" y1="${y(yMax)}" x2="${x(0)}" y2="${y(-yMax)}"/><line class="grid-line" x1="${x(-xMax)}" y1="${y(0)}" x2="${x(xMax)}" y2="${y(0)}"/>`;
  markup += `<line class="axis-line" x1="${x(-xMax)}" y1="${y(yMax)}" x2="${x(-xMax)}" y2="${y(-yMax)}"/><line class="axis-line" x1="${x(-xMax)}" y1="${y(-yMax)}" x2="${x(xMax)}" y2="${y(-yMax)}"/>`;
  for (const value of [-yMax, 0, yMax]) markup += `<text class="tick" x="${margin.left - 5}" y="${y(value) + 4}" text-anchor="end">${value === 0 ? '0' : `${signed(value, 0)} d`}</text>`;
  for (const value of [-xMax, 0, xMax]) markup += `<text class="tick" x="${x(value)}" y="${height - margin.bottom + 19}" text-anchor="${value < 0 ? 'start' : value > 0 ? 'end' : 'middle'}">${value === 0 ? '0' : `${signed(value, 0)} °F`}</text>`;
  markup += '<g clip-path="url(#plot-clip)">';
  markup += species.points.map((point, i) => `<circle class="data-point" data-index="${i}" cx="${x(point.x).toFixed(2)}" cy="${y(point.y).toFixed(2)}" r="3.35"/>`).join('');
  markup += `<line class="trend-line" x1="${x(-xMax)}" y1="${y(-xMax * species.fit.slope)}" x2="${x(xMax)}" y2="${y(xMax * species.fit.slope)}"/></g>`;
  markup += `<text class="axis-label" x="${(margin.left + width - margin.right) / 2}" y="${height - 17}" text-anchor="middle">Spring warmer than the site's average → (dots lower = bloomed earlier)</text>`;
  svg.innerHTML = markup;
}

function showTooltip(event) {
  const circle = event.target.closest('.data-point');
  const tooltip = $('#scatter-tooltip');
  if (!circle) { tooltip.hidden = true; return; }
  const species = analysis.species.find((s) => s.id === selectedSpecies);
  const point = species.points[Number(circle.dataset.index)];
  const site = siteLookup.get(point.site);
  tooltip.innerHTML = `<strong>${escapeHTML(site.name)} · ${point.year}</strong><br>${escapeHTML(site.state || '')} · Site ${point.site}<br>Spring: ${signed(point.x)} °F vs site average<br>Flowering: ${Math.abs(point.y).toFixed(1)} days ${point.y < 0 ? 'earlier' : 'later'}`;
  tooltip.hidden = false;
  const box = $('#scatter-wrap').getBoundingClientRect();
  tooltip.style.left = `${Math.max(0, Math.min(event.clientX - box.left + 12, box.width - tooltip.offsetWidth))}px`;
  tooltip.style.top = `${Math.max(0, event.clientY - box.top - tooltip.offsetHeight - 10)}px`;
}

function downloadData() {
  const species = analysis.species.find((s) => s.id === selectedSpecies);
  const csvCell = (v) => `"${String(v).replaceAll('"', '""')}"`;
  const rows = [['Species', 'Site_ID', 'Site_Name', 'State', 'Year', 'Spring_Mean_F', 'Bloom_DOY', 'Spring_Difference_F', 'Bloom_Difference_Days'], ...species.points.map((point) => [species.name, point.site, siteLookup.get(point.site).name, siteLookup.get(point.site).state, point.year, point.temperature, point.bloomDay, point.x, point.y])];
  const blob = new Blob([rows.map((row) => row.map(csvCell).join(',')).join('\r\n') + '\r\n'], {type: 'text/csv;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `two-clocks-${species.id}-site-years.csv`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const colorStops = ['#1e4e8c', '#3b73b9', '#79a3d6', '#bbd0ea', '#ececea', '#f3c1a8', '#e68a60', '#c8541f', '#93320f'];
function temperatureColor(value, limit = 3) {
  const position = Math.max(0, Math.min(1, (value + limit) / (limit * 2))) * (colorStops.length - 1);
  const a = Math.floor(position), b = Math.min(colorStops.length - 1, a + 1);
  const rgb = (hex) => [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
  return `rgb(${rgb(colorStops[a]).map((channel, i) => Math.round(channel + (rgb(colorStops[b])[i] - channel) * (position - a))).join(',')})`;
}

function stripes(region) {
  return region.series.map((point) => `<span class="stripe" data-climate-hover="stripe" data-climate-region="${escapeHTML(region.name)}" data-year="${point.year}" style="background:${temperatureColor(point.anomaly)}"></span>`).join('');
}

function renderClimate() {
  hideClimateTooltip();
  const region = analysis.regions.find((r) => r.name === selectedRegion);
  $('#climate-region-title').textContent = `${region.name} · ${signed(region.trend, 2)} °F per decade`;
  $('#climate-summary').textContent = `Spring temperature trend · ${analysis.meta.startYear}–${analysis.meta.endYear} · relative to 1951–1980`;
  $('#main-stripes').innerHTML = stripes(region);
  $('#main-stripes').setAttribute('role', 'group');
  $('#main-stripes').setAttribute('aria-label', `${region.name} spring warming stripes from 1950 to 2025. Trend: ${signed(region.trend, 2)} degrees Fahrenheit per decade. Blue is cooler than the 1951 to 1980 baseline; red is warmer. Use left and right arrow keys for year details.`);
  $('#region-options').innerHTML = analysis.regions.map((r) => `<button type="button" data-region="${escapeHTML(r.name)}" aria-pressed="${r.name === selectedRegion}">${escapeHTML(r.name)}</button>`).join('');
  $('#region-stripes').innerHTML = analysis.regions.filter((r) => r.name !== 'All sites').map((r) => `<button type="button" class="mini-region" data-region="${escapeHTML(r.name)}" aria-pressed="${r.name === selectedRegion}" aria-label="Select ${escapeHTML(r.name)}, ${signed(r.trend, 2)} degrees Fahrenheit per decade"><span><strong>${escapeHTML(r.name)}</strong> <span class="mini-trend">${signed(r.trend, 2)} °F/decade</span></span><span class="mini-strip" aria-hidden="true">${stripes(r)}</span></button>`).join('');
  for (const button of document.querySelectorAll('[data-region]')) button.addEventListener('click', () => {
    const focusRegion = button.dataset.region;
    const fromMini = button.classList.contains('mini-region');
    selectedRegion = focusRegion;
    renderClimate();
    const replacement = [...document.querySelectorAll(fromMini ? '.mini-region' : '#region-options button')].find((node) => node.dataset.region === focusRegion);
    replacement?.focus({preventScroll: true});
  });
  renderMap();
}

function renderMap() {
  let markup = '';
  // Draw each complete region once; islands remain separate subpaths. Open
  // boundaries are stroked only, so malformed input cannot create triangles.
  for (const {name, paths} of mapBoundaries) {
    const selected = name === selectedRegion;
    const closed = paths.filter((path) => path.closed).map(boundaryPath).join(' ');
    const open = paths.filter((path) => !path.closed).map(boundaryPath).join(' ');
    markup += `<path class="map-region" d="${closed}" fill="${selected ? '#e3ebe2' : '#f5f7f3'}" fill-rule="evenodd" stroke="${selected ? '#59775d' : '#b8c5b6'}" stroke-width="${selected ? 1.5 : 0.8}"/>`;
    if (open) markup += `<path d="${open}" fill="none" stroke="#b8c5b6" stroke-width="0.8"/>`;
  }
  let firstActive = true;
  for (const site of analysis.sites) {
    if (site.lon < -126 || site.lon > -66 || site.lat < 24 || site.lat > 50 || site.trend === undefined) continue;
    const [x, y] = project(site.lon, site.lat);
    const active = selectedRegion === 'All sites' || site.region === selectedRegion;
    const tabIndex = active && firstActive ? 0 : -1;
    if (active) firstActive = false;
    markup += `<circle class="map-site" data-climate-hover="site" data-site="${site.id}" data-active="${active}" tabindex="${tabIndex}" role="img" aria-label="Site S${site.id}, ${escapeHTML(site.state || '')}, spring trend ${signed(site.trend, 2)} °F per decade" cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="3.4" fill="${temperatureColor(site.trend, 0.4)}" stroke="#879586" stroke-width="0.5" opacity="${active ? 0.9 : 0.16}"/>`;
  }
  $('#site-map').innerHTML = markup;
}

function hideClimateTooltip() {
  climateHoverTarget?.classList.remove('is-highlighted');
  climateHoverTarget = null;
  $('#climate-tooltip').hidden = true;
}

function showClimateTooltip(target, event) {
  if (!target) { hideClimateTooltip(); return; }
  const tooltip = $('#climate-tooltip');
  if (target !== climateHoverTarget) {
    hideClimateTooltip();
    if (target.dataset.climateHover === 'stripe') {
      const region = analysis.regions.find((r) => r.name === target.dataset.climateRegion);
      const point = region?.series.find((p) => p.year === Number(target.dataset.year));
      if (!point) return;
      tooltip.innerHTML = `<strong>Spring ${point.year} · ${escapeHTML(region.name)}</strong><br>${signed(point.anomaly)} °F vs 1951–1980<br>${fmt(point.sites)} sites · March–June average`;
    } else {
      const site = siteLookup.get(Number(target.dataset.site));
      if (!site) return;
      tooltip.innerHTML = `<strong>Site S${site.id} · ${escapeHTML(site.state || '')}</strong><br>${escapeHTML(site.name)}<br>${escapeHTML(site.region || '')}<br>Spring trend: <b>${signed(site.trend, 2)} °F per decade</b><br>${analysis.meta.startYear}–${analysis.meta.endYear} · March–June`;
    }
    climateHoverTarget = target;
    target.classList.add('is-highlighted');
    tooltip.hidden = false;
  }
  const rect = target.getBoundingClientRect();
  const anchor = event ? {x: event.clientX, y: event.clientY} : {x: rect.left + rect.width / 2, y: rect.top};
  const position = tooltipPosition(anchor, {width: tooltip.offsetWidth, height: tooltip.offsetHeight}, {width: window.innerWidth, height: window.innerHeight});
  tooltip.style.left = `${position.left}px`;
  tooltip.style.top = `${position.top}px`;
}

function bindClimateInteractions() {
  const view = $('#climate-view');
  view.addEventListener('pointermove', (event) => showClimateTooltip(event.target.closest('[data-climate-hover]'), event));
  view.addEventListener('pointerleave', hideClimateTooltip);
  view.addEventListener('click', (event) => {
    const target = event.target.closest('[data-climate-hover]');
    if (target?.isConnected) showClimateTooltip(target, event);
    else hideClimateTooltip();
  });
  view.addEventListener('focusin', (event) => {
    const target = event.target.closest('[data-climate-hover]');
    if (target) showClimateTooltip(target);
    else if (event.target.id === 'main-stripes') showClimateTooltip(event.target.lastElementChild);
    else hideClimateTooltip();
  });
  view.addEventListener('focusout', hideClimateTooltip);
  view.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') { hideClimateTooltip(); return; }
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key)) return;
    const isStripes = event.target.id === 'main-stripes';
    const isMap = event.target.matches('.map-site');
    if (!isStripes && !isMap) return;
    event.preventDefault();
    const targets = [...document.querySelectorAll(isStripes ? '#main-stripes .stripe' : '#site-map .map-site[data-active="true"]')];
    const current = targets.indexOf(isStripes ? climateHoverTarget : event.target);
    const step = ['ArrowLeft', 'ArrowUp'].includes(event.key) ? -1 : 1;
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? targets.length - 1 : Math.max(0, Math.min(targets.length - 1, current + step));
    if (isMap) {
      event.target.setAttribute('tabindex', '-1');
      targets[next].setAttribute('tabindex', '0');
      targets[next].focus();
    } else showClimateTooltip(targets[next]);
  });
  window.addEventListener('scroll', hideClimateTooltip, {passive: true});
  window.addEventListener('resize', hideClimateTooltip);
}

function renderOverview() {
  const meta = analysis.meta;
  $('#overview-stats').innerHTML = [[meta.temperatureSites, 'temperature sites'], [meta.pairedSites, 'sites in the plant analysis'], [analysis.species.length, 'flowering species']].map(([value, label]) => `<div class="overview-stat"><strong>${fmt(value)}</strong><span>${label}</span></div>`).join('');
}

function renderPace() {
  const eligible = analysis.species.filter((s) => s.fit);
  const values = eligible.flatMap((s) => [s.bloomEarlierPerDecade, s.sensitivity * s.warmingPerDecade]);
  const max = Math.max(2, ...values.map(Math.abs)) * 1.15;
  $('#pace-chart').innerHTML = eligible.map((s) => `<div class="pace-species"><div class="pace-label"><strong>${escapeHTML(s.name)}</strong><small>${fmt(s.sites)} sites · ${fmt(s.points.length)} paired site-years · ${signed(s.warmingPerDecade, 2)} °F/decade</small></div>${[['Observed bloom trend', s.bloomEarlierPerDecade, 'observed'], ['Associated with warming', s.sensitivity * s.warmingPerDecade, 'expected']].map(([label, value, className]) => {
    // Reserve enough negative space if any species has a later-flowering trend.
    const negativeLimit = Math.min(0, ...values);
    const min = Math.min(-0.5, negativeLimit * 1.2);
    const left = (v) => 100 * (v - min) / (max - min);
    const zero = left(0), endpoint = left(value);
    return `<div class="pace-bar-row"><span>${label}</span><div class="pace-track" role="img" aria-label="${escapeHTML(s.name)}, ${label.toLowerCase()}: ${value.toFixed(2)} days earlier per decade"><span style="position:absolute;left:${zero}%;top:0;bottom:0;border-left:1px solid #b8c9b7;z-index:1"></span><span class="pace-bar ${className}" style="left:${Math.min(zero, endpoint)}%;width:${Math.abs(endpoint - zero)}%"></span></div><strong>${signed(value)}</strong></div>`;
  }).join('')}</div>`).join('');
}

async function initialize() {
  $('#loading').hidden = false;
  $('#error').hidden = true;
  try {
    const [response, outlineResponse] = await Promise.all([fetch('/api/analysis'), fetch('/api/outlines')]);
    if (!response.ok || !outlineResponse.ok) throw new Error('Data request failed');
    [analysis, outlines] = await Promise.all([response.json(), outlineResponse.json()]);
    mapBoundaries = Object.entries(outlines).map(([name, lines]) => ({name, paths: joinBoundaryLines(lines)}));
    for (const site of analysis.sites) siteLookup.set(site.id, site);
    $('#data-badge').textContent = `${analysis.meta.temperatureSites} sites · real data`;
    renderSpecies();
    renderScatter();
    renderClimate();
    renderOverview();
    renderPace();
    $('#loading').hidden = true;
    navigate();
  } catch (error) {
    console.error(error);
    for (const page of pages) $(`#${page}-view`).hidden = true;
    $('#loading').hidden = true;
    $('#error').hidden = false;
    $('#data-badge').textContent = 'Local data · unavailable';
  }
}

window.addEventListener('hashchange', () => { navigate(); $('#main').focus({preventScroll: true}); window.scrollTo(0, 0); });
$('#retry').addEventListener('click', initialize);
$('#scatter').addEventListener('pointermove', showTooltip);
$('#scatter').addEventListener('pointerleave', () => { $('#scatter-tooltip').hidden = true; });
$('#download').addEventListener('click', downloadData);
$('#method-toggle').addEventListener('click', () => {
  const button = $('#method-toggle');
  const expanded = button.getAttribute('aria-expanded') !== 'true';
  button.setAttribute('aria-expanded', String(expanded));
  $('#method-detail').hidden = !expanded;
  button.querySelector('span').textContent = expanded ? '−' : '+';
});
bindClimateInteractions();
initialize();
