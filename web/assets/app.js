/* Minimal client: one sentence in, sheet / agenda / alarms out. No framework. */

const $ = (id) => document.getElementById(id);
const notifiedReminders = new Set();

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

async function api(path, payload) {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  let data = {};
  try {
    data = await response.json();
  } catch (_) {
    throw new Error(`Réponse invalide du serveur (HTTP ${response.status})`);
  }
  if (!response.ok) {
    throw new Error(data?.error?.message || `Erreur HTTP ${response.status}`);
  }
  return data;
}

function fmtWhen(value) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString('fr-FR', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
}

function emptyLine(text, colspan) {
  if (!colspan) return element('div', 'empty', text);
  const row = document.createElement('tr');
  const cell = element('td', 'empty', text);
  cell.colSpan = colspan;
  row.appendChild(cell);
  return row;
}

function setTag(id, text, kind = 'muted') {
  const node = $(id);
  if (!node) return;
  if (!text) {
    node.hidden = true;
    node.textContent = '';
    return;
  }
  node.textContent = text;
  node.className = `tag tag-${kind}`;
  node.hidden = false;
}

function setFeedback(answer, meta = '', isError = false) {
  const box = $('feedback');
  $('assistantAnswer').textContent = answer;
  $('assistantMeta').textContent = meta;
  box.classList.toggle('error', isError);
  box.hidden = false;
}

function renderState(state) {
  const sheet = $('sheetBody');
  sheet.replaceChildren();
  $('sheetCount').textContent = state.tasks.length;
  if (!state.tasks.length) sheet.appendChild(emptyLine('Aucune tâche.', 3));
  state.tasks.forEach((task) => {
    const row = document.createElement('tr');
    if (task.status === 'done') row.classList.add('done');
    row.appendChild(element('td', '', task.title));
    row.appendChild(element('td', '', fmtWhen(task.due_at)));
    const cell = element('td');
    const button = element('button', 'mini-btn', task.status === 'done' ? '✓' : 'Terminer');
    button.type = 'button';
    button.disabled = task.status === 'done';
    button.title = task.status;
    button.addEventListener('click', () => postAction(`/v1/assistant/tasks/${encodeURIComponent(task.id)}/status`, { status: 'done' }));
    cell.appendChild(button);
    row.appendChild(cell);
    sheet.appendChild(row);
  });

  const agenda = $('agendaList');
  agenda.replaceChildren();
  $('agendaCount').textContent = state.calendar.length;
  if (!state.calendar.length) agenda.appendChild(emptyLine('Aucun créneau.'));
  state.calendar.forEach((entry) => {
    const node = element('div', 'entry');
    node.appendChild(element('span', 'when', `${fmtWhen(entry.start)} → ${fmtWhen(entry.end)}`));
    node.appendChild(element('div', '', entry.title));
    agenda.appendChild(node);
  });

  const alarms = $('alarmList');
  alarms.replaceChildren();
  $('alarmCount').textContent = state.reminders.length;
  if (!state.reminders.length) alarms.appendChild(emptyLine('Aucune alarme.'));
  state.reminders.forEach((reminder) => {
    const node = element('div', `entry alarm${reminder.fired ? ' fired' : ''}`);
    const body = element('div');
    body.appendChild(element('span', 'when', fmtWhen(reminder.trigger_at)));
    body.appendChild(element('div', '', reminder.label));
    const button = element('button', 'mini-btn', reminder.fired ? '✓' : 'Acquitter');
    button.type = 'button';
    button.disabled = reminder.fired;
    button.addEventListener('click', () => postAction(`/v1/assistant/reminders/${encodeURIComponent(reminder.id)}/ack`, {}));
    node.appendChild(body);
    node.appendChild(button);
    alarms.appendChild(node);
  });

  scheduleNotifications(state.reminders);
}

async function postAction(path, payload) {
  try {
    const data = await api(path, payload);
    renderState(data.state);
    renderGoogle(null);
  } catch (error) {
    setFeedback('Action impossible.', error.message, true);
  }
}

async function loadState() {
  try {
    const response = await fetch('/v1/assistant/state');
    if (!response.ok) return;
    const data = await response.json();
    renderState(data.state);
    renderGoogle(null);
    if ('Notification' in window && Notification.permission === 'granted') {
      $('notifyEnable').textContent = 'Notifications actives';
    }
  } catch (_) {
    // An empty store is a normal first-run state.
  }
}

function scheduleNotifications(reminders) {
  if (!('Notification' in window) || Notification.permission !== 'granted') return;
  reminders.forEach((reminder) => {
    if (reminder.fired || notifiedReminders.has(reminder.id)) return;
    const delay = new Date(reminder.trigger_at).getTime() - Date.now();
    if (delay < 0 || delay > 2147483647) return;
    setTimeout(() => {
      notifiedReminders.add(reminder.id);
      try {
        new Notification('Rappel Smart Work-Life AI', { body: reminder.label });
      } catch (_) {
        /* Notifications can be blocked by the browser after permission changes. */
      }
    }, delay);
  });
}

function shortWarnings(warnings) {
  return warnings
    .filter((warning) => !warning.includes('masquée(s) avant traitement'))
    .map((warning) => {
      if (warning.includes('repli sur les règles')) return 'mode hors-ligne';
      if (warning.includes('Intention de suppression')) return 'mode sûr';
      return warning.split(' (')[0];
    });
}

function shortWarning(warning) {
  return warning.split(' (')[0];
}

function googleBadge(google) {
  if (!google || !google.enabled) return { text: 'Google : local uniquement', kind: 'muted' };
  const writes = [];
  if (google.sheet_appended) writes.push(`${google.sheet_rows} ligne(s) Sheet`);
  if (google.sheet_cleared) writes.push(`${google.sheet_rows_cleared} ligne(s) Sheet vidée(s)`);
  if (google.tables_written) writes.push(`${google.tables_written} tableau(x) Sheet`);
  if (google.tables_cleared) writes.push(`${google.tables_cleared} tableau(x) Sheet vidé(s)`);
  if (google.calendar_created) writes.push(`${google.calendar_created} événement(s) Agenda`);
  if (google.calendar_deleted) writes.push(`${google.calendar_deleted} événement(s) Agenda supprimé(s)`);
  if (!google.configured || google.warnings.length) {
    return {
      text: `Google : non synchronisé — ${shortWarning(google.warnings[0] || 'configuration manquante')}`,
      kind: 'warn',
    };
  }
  if (!writes.length) return { text: 'Google : aucune écriture', kind: 'muted' };
  return { text: `Google : ${writes.join(' · ')}`, kind: 'good' };
}

function renderGoogle(google) {
  if (!google) {
    setTag('assistantGoogle', '');
    setTag('sheetSync', '');
    setTag('agendaSync', '');
    return;
  }
  const badge = googleBadge(google);
  setTag('assistantGoogle', badge.text, badge.kind);
  const sheetDone = Boolean(
    google?.sheet_appended || google?.sheet_cleared || google?.tables_written || google?.tables_cleared
  );
  const agendaDone = Boolean(google?.calendar_created || google?.calendar_deleted);
  const sheetTag = google?.tables_written
    ? `✓ ${google.tables_written} tableau(x)`
    : google?.tables_cleared
      ? `✓ ${google.tables_cleared} tableau(x) vidé(s)`
      : google?.sheet_cleared
        ? '✓ Sheet vidé'
        : '✓ Sheet';
  setTag('sheetSync', sheetDone ? sheetTag : '', sheetDone ? 'good' : 'muted');
  setTag('agendaSync', agendaDone ? (google?.calendar_deleted ? '✓ Agenda nettoyé' : '✓ Agenda') : '', agendaDone ? 'good' : 'muted');
}

function summary(data) {
  const parts = [
    data.mode,
    `${data.tasks_created} tâche(s)`,
    `${data.calendar_created} créneau(x)`,
    `${data.reminders_created} alarme(s)`,
    `${data.tables_created || 0} tableau(x)`,
    `${data.pii_masked} PII masquée(s)`,
  ];
  if (data.google?.tables?.length) {
    parts.push(data.google.tables.map((table) => `${table.name} (${table.rows} l.)`).join(', '));
  }
  parts.push(...shortWarnings(data.warnings));
  return parts.join(' · ');
}

function googleHealth(payload) {
  if (!payload.ui_google_sync) return { text: 'Google : local', kind: 'muted' };
  const ready =
    payload.google_calendar_configured &&
    payload.google_sheets_configured &&
    payload.google_write_consent;
  return ready
    ? { text: 'Google : prêt', kind: 'good' }
    : { text: 'Google : à configurer', kind: 'warn' };
}

function setPill(id, text, kind) {
  const node = $(id);
  node.textContent = text;
  node.className = `pill pill-${kind}`;
}

function setSheetLinks(url) {
  const header = $('sheetLink');
  const column = $('sheetColumnLink');
  if (url) {
    header.href = url;
    header.target = '_blank';
    header.rel = 'noopener noreferrer';
    header.textContent = 'Google Sheets ↗';
    header.removeAttribute('title');
    header.className = 'pill pill-good';
    header.setAttribute('aria-disabled', 'false');
    column.href = url;
    column.hidden = false;
    return;
  }
  header.href = 'https://sheets.google.com/';
  header.target = '_blank';
  header.rel = 'noopener noreferrer';
  header.textContent = 'Google Sheets ↗ (non configuré)';
  header.title = 'Aucun SWL_GOOGLE_SHEET_ID : ouvre Google Sheets';
  header.className = 'pill pill-muted';
  header.setAttribute('aria-disabled', 'false');
  column.removeAttribute('href');
  column.hidden = true;
}

function setConfigStatus(text, kind = 'muted') {
  const node = $('googleConfigStatus');
  if (!node) return;
  node.textContent = text;
  node.className = `tag tag-${kind}`;
  node.hidden = !text;
}

async function loadGoogleConfig() {
  try {
    const response = await fetch('/v1/google/config');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const config = await response.json();
    const sheetInput = $('googleSheetInput');
    const calendarInput = $('googleCalendarInput');
    if (document.activeElement !== sheetInput) sheetInput.value = config.sheet_id || '';
    if (document.activeElement !== calendarInput) calendarInput.value = config.calendar_id || 'primary';
    $('googleSyncToggle').checked = config.ui_google_sync;
    $('calendarConsentToggle').checked = config.calendar_write_consent;
    $('sheetsConsentToggle').checked = config.sheets_write_consent;

    if (config.oauth_in_progress) {
      setConfigStatus('Connexion Google en cours…', 'warn');
    } else if (config.oauth_error) {
      setConfigStatus(`Erreur Google : ${config.oauth_error.split(' (')[0]}`, 'bad');
    } else if (config.setup_complete) {
      setConfigStatus('Google prêt · synchro active', 'good');
    } else if (config.client_secret_present && config.sheet_id) {
      setConfigStatus('Secret enregistré · clique sur Connecter', 'warn');
    } else {
      setConfigStatus('Configuration incomplète', 'muted');
    }
    $('googleConnectBtn').disabled = config.oauth_in_progress;
    checkHealth();
    return config;
  } catch (error) {
    setConfigStatus(`Configuration indisponible : ${error.message}`, 'bad');
    return null;
  }
}

async function saveGoogleConfig() {
  const button = $('googleSaveBtn');
  button.disabled = true;
  try {
    const secret = $('clientSecretInput').value.trim();
    await api('/v1/google/config', {
      sheet_id: $('googleSheetInput').value,
      calendar_id: $('googleCalendarInput').value,
      client_secret_json: secret || null,
      enable_sync: $('googleSyncToggle').checked,
      calendar_write_consent: $('calendarConsentToggle').checked,
      sheets_write_consent: $('sheetsConsentToggle').checked,
    });
    $('clientSecretInput').value = '';
    setConfigStatus('Configuration enregistrée.', 'good');
    await loadGoogleConfig();
  } catch (error) {
    setConfigStatus(`Enregistrement impossible : ${error.message}`, 'bad');
  } finally {
    button.disabled = false;
  }
}

async function connectGoogle() {
  const button = $('googleConnectBtn');
  button.disabled = true;
  try {
    const result = await api('/v1/google/connect', {});
    setConfigStatus(result.message, result.status === 'already_connected' ? 'good' : 'warn');
  } catch (error) {
    setConfigStatus(`Connexion impossible : ${error.message}`, 'bad');
    button.disabled = false;
    return;
  }
  for (let attempt = 0; attempt < 180; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 2000));
    const config = await loadGoogleConfig();
    if (!config || !config.oauth_in_progress) break;
  }
  button.disabled = false;
}

async function checkHealth() {
  try {
    const response = await fetch('/health');
    const payload = await response.json();
    setPill('apiStatus', `API ${payload.status} · ${payload.llm_mode}`, response.ok ? 'good' : 'bad');
    const google = googleHealth(payload);
    setPill('googleStatus', google.text, google.kind);
    setSheetLinks(payload.google_sheet_url);
    $('introText').textContent = payload.ui_google_sync
      ? 'Écrivez ce que vous avez à faire. L’assistant crée vos tâches, réserve les créneaux, conçoit les tableaux utiles et synchronise le résultat avec Google.'
      : 'Écrivez ce que vous avez à faire. L’assistant crée vos tâches, réserve les créneaux, programme les rappels et conçoit les tableaux utiles.';
  } catch (_) {
    setPill('apiStatus', 'API : indisponible', 'bad');
    setPill('googleStatus', 'Google : inconnu', 'bad');
    setSheetLinks(null);
  }
}

$('assistantForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = $('assistantSubmit');
  const message = $('assistantInput').value.trim();
  if (!message) return;
  button.disabled = true;
  button.textContent = 'Organisation…';
  try {
    const data = await api('/v1/assistant/organize', { message, language: 'fr' });
    setFeedback(data.answer, summary(data));
    renderGoogle(data.google);
    renderState(data.state);
  } catch (error) {
    setFeedback('Organisation impossible.', error.message, true);
    renderGoogle(null);
  } finally {
    button.disabled = false;
    button.textContent = 'Organiser';
  }
});

$('notifyEnable').addEventListener('click', async () => {
  if (!('Notification' in window)) {
    $('notifyEnable').textContent = 'Non supporté';
    return;
  }
  const permission = await Notification.requestPermission();
  $('notifyEnable').textContent = permission === 'granted' ? 'Notifications actives' : 'Refusées';
  if (permission === 'granted') loadState();
});

$('googleSaveBtn').addEventListener('click', saveGoogleConfig);
$('googleConnectBtn').addEventListener('click', connectGoogle);

checkHealth();
loadState();
loadGoogleConfig();
