// Bird Audio Suite: review site. Plain ES module, no build step (like MyFinance).
// Data: Supabase schema `birds` (see supabase/birds_schema.sql), open to the publishable key.
// The site changes only the review columns; everything else is written by `bird_audio_cli.py sync`.

import { setupRecorder } from "./registra.js?v=7";
import { observationsCsv } from "./report-csv.js?v=1";

const config = window.APP_CONFIG || {};
const PAGE_SIZE = 25;
const VISIBLE_CLIPS = 3; // the rest of a long observation stays folded
const STATUS_LABELS = {
  pending: "da rivedere",
  confirmed: "confermata",
  rejected: "scartata",
  uploaded: "caricata",
};

// from here an identification is "likely", below "unsure": LIKELY_CONFIDENCE of the PC's
// config.py, which the uploader copies to birds.shared_settings (this value only until it is read)
let LIKELY_CONFIDENCE = 0.9;

function confidenceClass(confidence) {
  return Number(confidence) >= LIKELY_CONFIDENCE ? "likely" : "unsure";
}

const BUCKET = "bird-audio";
// files live in Storage: the database keeps only their path (clips.media_path)
const MEDIA_BASE = config.mediaBaseUrl || `${config.supabaseUrl}/storage/v1/object/public/${BUCKET}`;

function mediaUrls(mediaPath) {
  const base = `${MEDIA_BASE}/${String(mediaPath || "").split("/").map(encodeURIComponent).join("/")}`;
  return { audio: `${base}.mp3`, spectrogram: `${base}-spectrogram.jpg` };
}

// a clip recorded on the site (Registra) is a WAV in inbox/ until the PC makes its MP3 and
// spectrogram (within a minute when it is on): played, cut and sent to iNaturalist from there
function inboxUrl(clipId) {
  return `${MEDIA_BASE}/inbox/${encodeURIComponent(clipId)}`;
}

// the audio of a clip: its MP3, or the WAV still in inbox/; { response, extension }
async function clipAudio(clip) {
  const mp3 = await fetch(mediaUrls(clip.media_path).audio);
  if (mp3.ok) return { response: mp3, extension: ".mp3" };
  const wav = await fetch(inboxUrl(clip.id));
  if (wav.ok) return { response: wav, extension: ".wav" };
  throw new Error(`audio non scaricabile (${mp3.status})`);
}

// everything about an observation that is computed from its clips, never stored
function observationFacts(observation) {
  const clips = [...(observation.clips || [])].sort((a, b) => a.recorded_at.localeCompare(b.recorded_at));
  const first = clips[0] || {};
  return {
    clips,
    // clips placed by hand have no score for this species (confidence 0): they never raise it
    maxConfidence: clips.reduce((best, clip) => Math.max(best, Number(clip.confidence) || 0), 0),
    byHandOnly: clips.length > 0 && clips.every((clip) => clip.manual),
    firstHeard: first.recorded_at || null,
    lastHeard: clips.length ? clips[clips.length - 1].recorded_at : null,
    place: first.place_name || "",
    latitude: first.latitude ?? null,
    longitude: first.longitude ?? null,
  };
}
const OBSERVATION_SELECT = "*, species(italian_name,english_name,german_name), clips(*)";

const state = {
  client: null,
  view: "observations",
  offset: 0,
  species: new Map(),
  trash: new Map(), // observation id -> { whole, clips } shown in the Cestino
  observations: new Map(), // id -> observation currently shown, for the iNaturalist upload
  // "Seleziona": observations (ids) and clips (ids) picked for an action in bulk
  selection: { on: false, observations: new Set(), clips: new Set() },
};

const $ = (selector) => document.querySelector(selector);
const content = $("#content");

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

const timeFormat = new Intl.DateTimeFormat("it-IT", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const hourFormat = new Intl.DateTimeFormat("it-IT", { hour: "2-digit", minute: "2-digit" });
const dayFormat = new Intl.DateTimeFormat("it-IT", { weekday: "short", day: "numeric", month: "short", year: "numeric" });
const dayThisYearFormat = new Intl.DateTimeFormat("it-IT", { weekday: "short", day: "numeric", month: "short" });
const shortDateFormat = new Intl.DateTimeFormat("it-IT", { day: "numeric", month: "short" });

// "mer 14 ott", with the year only when it is not this one
function formatDay(isoDay) {
  const date = new Date(`${isoDay}T12:00:00`);
  return (date.getFullYear() === new Date().getFullYear() ? dayThisYearFormat : dayFormat).format(date);
}

// "Berlin, Berlin, Germany" -> "Berlin, Germany"
function placeLabel(place) {
  const parts = String(place || "").split(",").map((part) => part.trim()).filter(Boolean);
  return parts.filter((part, index) => index === 0 || part.toLowerCase() !== parts[index - 1].toLowerCase()).join(", ");
}

// how long a message stays: results go quickly, errors stay longer to be read, "in progress"
// ones ("Elimino…") are normally replaced by the result and only time out as a safety net
const STATUS_SECONDS = { done: 4, error: 8, progress: 15, undo: 7 };
let statusTimer = null;

// undo: a function that takes the change back, offered as "Annulla" while the message stays
function setStatus(message, isError = false, undo = null) {
  const line = $("#status-line");
  line.textContent = message;
  line.classList.toggle("error", isError);
  clearTimeout(statusTimer);
  if (!message) return;
  if (undo) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "undo";
    button.textContent = "Annulla";
    button.addEventListener("click", async (event) => {
      event.stopPropagation();
      setStatus("Annullo…");
      try {
        await undo();
        setStatus("Annullato.");
      } catch (error) {
        setStatus(`Errore: ${errorReason(error)}`, true);
      }
    });
    line.append(" ", button);
  }
  const kind = isError ? "error" : undo ? "undo" : message.endsWith("…") ? "progress" : "done";
  // a long sentence stays long enough to be read (about 15 characters a second)
  statusTimer = setTimeout(() => setStatus(""), Math.max(STATUS_SECONDS[kind], message.length / 15) * 1000);
}

$("#status-line").addEventListener("click", () => setStatus("")); // tap to dismiss

// ---------------------------------------------------------------- client

// 20 s, not less: the 1000-row pages of the trash, the report and the CSV export are one long download
const READ_TIMEOUT_MS = 20000;

// Reads give up after READ_TIMEOUT_MS (no network, or a very slow one); writes do not: a slow insert
// can still arrive, and asking again would leave a duplicate.
function fetchWithTimeout(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  if (method !== "GET" && method !== "HEAD") return fetch(url, options);
  const timeout = AbortSignal.timeout(READ_TIMEOUT_MS);
  return fetch(url, { ...options, signal: options.signal ? AbortSignal.any([options.signal, timeout]) : timeout });
}

function createClient() {
  if (!config.supabaseUrl || !config.supabaseKey) return null;
  // retry: false because supabase-js would retry by itself 3 times (up to ~40 s with the network hung);
  // the person retries with "Riprova"
  return window.supabase.createClient(config.supabaseUrl, config.supabaseKey, {
    db: { schema: config.schema || "birds", retry: false },
    global: { fetch: fetchWithTimeout },
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

// ---------------------------------------------------------------- data

async function loadSharedSettings() {
  const { data, error } = await state.client.from("shared_settings").select("key,value");
  if (error) return; // the table not created yet (schema not re-run): the value above stays
  const likely = Number(data.find((row) => row.key === "likely_confidence")?.value);
  if (Number.isFinite(likely) && likely > 0) LIKELY_CONFIDENCE = likely;
  $('[data-filter-confidence="likely"]').title = `Almeno una clip con confidenza da ${LIKELY_CONFIDENCE} in su`;
  $('[data-filter-confidence="unsure"]').title = `Nessuna clip da ${LIKELY_CONFIDENCE} in su`;
  showPc(data.find((row) => row.key === "pc_status")?.value);
}

async function loadSpecies() {
  let { data, error } = await state.client
    .from("species_stats")
    .select("scientific_name,italian_name,english_name,first_seen_date,ebird_code,inat_taxon_id");
  if (error) {
    // the database without the eBird / iNaturalist codes yet (schema not re-run): just the names
    ({ data, error } = await state.client.from("species_stats").select("scientific_name,italian_name,english_name,first_seen_date"));
  }
  if (error) throw error;
  state.species = new Map(data.map((row) => [row.scientific_name, row]));
  $("#species-list").innerHTML = data
    .map((row) => `<option value="${escapeHtml(row.scientific_name)}">${escapeHtml(row.italian_name)}</option>`)
    .join("");
}

async function refreshCounts() {
  const [pending, rejected, wrongClips] = await Promise.all([
    state.client.from("observations").select("id", { count: "exact", head: true }).eq("status", "pending"),
    state.client.from("observations").select("id", { count: "exact", head: true }).eq("status", "rejected"),
    state.client.from("clips").select("id, observations!inner(status)", { count: "exact", head: true })
      .eq("review", "wrong").neq("observations.status", "rejected"),
  ]);
  // not read (no connection): the numbers shown stay, not blanks that look like "nothing to review"
  if (pending.error || rejected.error || wrongClips.error) return;
  $("#pending-count").textContent = pending.count ? String(pending.count) : "";
  const trash = (rejected.count || 0) + (wrongClips.count || 0);
  $("#trash-count").textContent = trash ? String(trash) : "";
  // what the numbers count, for a screen reader (on a computer the tooltip says it too)
  $('[data-view="observations"]').setAttribute("aria-label", `Osservazioni${pending.count ? `, ${pending.count} da rivedere` : ""}`);
  $('[data-view="trash"]').setAttribute("aria-label", `Cestino${trash ? `, ${trash} ${trash === 1 ? "elemento" : "elementi"}` : ""}`);
}

async function matchingSpecies(text) {
  const needle = text.trim().toLowerCase();
  return [...state.species.values()]
    .filter((row) => [row.scientific_name, row.italian_name, row.english_name]
      .some((name) => (name || "").toLowerCase().includes(needle)))
    .map((row) => row.scientific_name);
}

// likely: at least one clip >= LIKELY_CONFIDENCE; unsure: none (an anti-join on a second, aliased embedding,
// so the observation still brings all its clips)
function withConfidenceFilter(query) {
  const confidence = $("#filter-confidence").value;
  if (confidence === "likely") return query.gte("strong.confidence", LIKELY_CONFIDENCE).not("strong", "is", null);
  if (confidence === "unsure") return query.gte("strong.confidence", LIKELY_CONFIDENCE).is("strong", null);
  return query;
}

function observationSelect() {
  return $("#filter-confidence").value ? `${OBSERVATION_SELECT}, strong:clips(id)` : OBSERVATION_SELECT;
}

// species and dates of the list (a species in the report sets them)
async function withListFilters(query) {
  if ($("#filter-from").value) query = query.gte("day", $("#filter-from").value);
  if ($("#filter-to").value) query = query.lte("day", $("#filter-to").value);
  const speciesText = $("#filter-species").value;
  if (speciesText.trim()) {
    // BirdNET's species or your correction (the one the report counts)
    const names = (await matchingSpecies(speciesText)).map((name) => `"${name}"`).join(",");
    query = query.or(`scientific_name.in.(${names}),corrected_scientific_name.in.(${names})`);
  }
  return query;
}

// The list holds what is left to manage: what is on iNaturalist is done, and lives in the report
// (its "Su iNaturalist" list) and in the database for the statistics.
async function fetchObservations() {
  let query = state.client
    .from("observations")
    .select(observationSelect())
    .neq("status", "uploaded")
    .order("day", { ascending: false })
    .order("id", { ascending: false })
    .range(state.offset, state.offset + PAGE_SIZE - 1);

  const status = $("#filter-status").value;
  if (status) query = query.eq("status", status);
  query = await withListFilters(withConfidenceFilter(query));

  const { data, error } = await query;
  if (error) throw error;
  return data;
}

// a list narrowed to a species or dates (opened from the report): how many of those are on
// iNaturalist, so its count matches the report's; 0 otherwise
async function uploadedAlongside() {
  const narrowed = $("#filter-species").value.trim() || $("#filter-from").value || $("#filter-to").value;
  if (!narrowed || $("#filter-status").value) return 0;
  const query = await withListFilters(state.client.from("observations")
    .select("id", { count: "exact", head: true }).eq("status", "uploaded"));
  const { count, error } = await query;
  return error ? 0 : count || 0;
}

// changes: { status, corrected }; a missing field is left as it is, "" clears the correction
async function updateObservation(id, changes) {
  const row = { reviewed_at: new Date().toISOString() };
  if (changes.status !== undefined) row.status = changes.status;
  if (changes.corrected !== undefined) row.corrected_scientific_name = changes.corrected.trim() || null;
  const { error } = await state.client.from("observations").update(row).eq("id", id);
  if (error) throw error;
}

async function updateClip(id, review) {
  const { error } = await state.client.from("clips").update({ review }).eq("id", id);
  if (error) throw error;
}

// ---------------------------------------------------------------- observation cards

// where to check a species: icons, the name stays in the tooltip and for screen readers
const SPECIES_LINK_ICONS = {
  wikipedia: `<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="15" fill="#fff" stroke="#c8ccd1"/>
    <text x="16" y="22" text-anchor="middle" font-family="Georgia, 'Times New Roman', serif" font-size="17" fill="#202122">W</text></svg>`,
  inaturalist: `<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="15" fill="#74ac00"/>
    <text x="16" y="21" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#fff">iN</text></svg>`,
  ebird: `<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="15" fill="#2a6ebb"/>
    <text x="16" y="21" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#fff">eB</text></svg>`,
};
const ICON_NOTE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v10.55A4 4 0 1 0 14 17V7h4V3h-6z"/></svg>';
const ICON_LINK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.9 12c0-1.71 1.39-3.1 3.1-3.1h4V7H7a5 5 0 0 0 0 10h4v-1.9H7c-1.71 0-3.1-1.39-3.1-3.1zM8 13h8v-2H8v2zm9-6h-4v1.9h4c1.71 0 3.1 1.39 3.1 3.1s-1.39 3.1-3.1 3.1h-4V17h4a5 5 0 0 0 0-10z"/></svg>';
const ICON_UNLINK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M17 7h-4v1.9h4a3.1 3.1 0 0 1 0 6.2h-4V17h4a5 5 0 0 0 0-10zM2 4.27 4.73 7A5 5 0 0 0 7 17h4v-1.9H7a3.1 3.1 0 0 1-2.53-4.88L6.56 12.3 8 13h1.27L11 14.73V13h.73l4.25 4.25 1.27-1.25L3.27 3 2 4.27zM7 8.9h1.73l-1.9-1.9L7 7v1.9z"/></svg>';

// "Pica pica  W iN  status" over "Gazza · Eurasian Magpie"
// the first day of listening: on it every species was new, so NEW means nothing up to there
function firstListeningDay() {
  return [...state.species.values()].map((row) => row.first_seen_date).filter(Boolean).sort()[0] || "";
}

function newBadge(firstSeen) {
  return `<span class="new-badge" title="Prima volta in assoluto: ${formatDay(firstSeen)}">NEW</span>`;
}

// NEW on a card: the species it counts as (the correction, if any) was never heard before its day.
// Worth a careful listen: a first time is also where BirdNET's mistakes hide
function heardForTheFirstTime(observation) {
  const counted = observation.corrected_scientific_name || observation.scientific_name;
  const firstSeen = state.species.get(counted)?.first_seen_date;
  const firstEver = firstListeningDay();
  return observation.status !== "rejected" && observation.day && firstEver && observation.day > firstEver
    && firstSeen === observation.day ? firstSeen : "";
}

function speciesHeaderHtml(observation, label, kind = observation.status, selectable = false) {
  const species = observation.species || {};
  const firstTime = heardForTheFirstTime(observation);
  const names = [species.italian_name, species.english_name].filter(Boolean).map(escapeHtml).join(" · ");
  return `
      <header class="obs-head">
        <div class="title-row">
          ${selectable ? selectBox("observation", observation.id, "Seleziona l'osservazione") : ""}
          <h2><i>${escapeHtml(observation.scientific_name)}</i>${firstTime && !names ? newBadge(firstTime) : ""}</h2>
          ${speciesLinks(observation.scientific_name)}
          ${label ? `<span class="badge badge-${kind}">${escapeHtml(label)}</span>` : ""}
        </div>
        ${names ? `<p class="common-names">${names}${firstTime ? newBadge(firstTime) : ""}</p>` : ""}
      </header>`;
}

// where to check a species: icons, the name stays in the tooltip and for screen readers.
// iNaturalist points at the exact taxon when its id is known (on Android the app opens it), eBird
// at the species page (the same Macaulay Library sounds Merlin plays); ♪ plays an example here.
function speciesLinks(scientificName) {
  const name = String(scientificName || "").trim();
  if (!name) return "";
  const known = state.species.get(name) || {};
  const links = [
    ["wikipedia", `https://it.wikipedia.org/wiki/${encodeURIComponent(name.replace(/ /g, "_"))}`, `${name} su Wikipedia`],
    ["inaturalist", known.inat_taxon_id
      ? `https://www.inaturalist.org/taxa/${Number(known.inat_taxon_id)}`
      : `https://www.inaturalist.org/taxa/search?q=${encodeURIComponent(name)}`, `${name} su iNaturalist`],
  ];
  if (known.ebird_code) {
    links.push(["ebird", `https://ebird.org/species/${encodeURIComponent(known.ebird_code)}`,
      `${name} su eBird (foto e suoni della Macaulay Library, quelli di Merlin)`]);
  }
  return `<span class="species-links">${links
    .map(([icon, url, label]) => `<a href="${escapeHtml(url)}" target="_blank" rel="noopener"
      title="${escapeHtml(label)}" aria-label="${escapeHtml(label)}">${SPECIES_LINK_ICONS[icon]}</a>`)
    .join("")}<button type="button" class="example-button" data-example="${escapeHtml(name)}"
      title="Ascolta un esempio (iNaturalist, i più votati): tocca ancora per il successivo"
      aria-label="Ascolta un esempio di ${escapeHtml(name)}">${ICON_NOTE}</button></span>`;
}

// ---------------------------------------------------------------- clip player

const ICON_PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>';
const ICON_TRASH = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l1 2h4v2H4V5h4l1-2zM6 9h12l-1 12H7L6 9zm4 2v8h2v-8h-2zm4 0v8h2v-8h-2z"/></svg>';
const ICON_CHECK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 16.2 4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4z"/></svg>';
const ICON_CROSS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.4 17.6 5 12 10.6 6.4 5 5 6.4 10.6 12 5 17.6 6.4 19 12 13.4 17.6 19 19 17.6 13.4 12z"/></svg>';
const ICON_UNDO = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12.5 8c-2.65 0-5.05 1-6.9 2.6L2 7v9h9l-3.62-3.62A7.97 7.97 0 0 1 20.1 15.5l2.37-.78A10.48 10.48 0 0 0 12.5 8z"/></svg>';
const ICON_EDIT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/></svg>';
const ICON_DENOISE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7.5 5.6 10 7 8.6 4.5 10 2 7.5 3.4 5 2l1.4 2.5L5 7zm12 9.8L17 14l1.4 2.5L17 19l2.5-1.4L22 19l-1.4-2.5L22 14zM22 2l-2.5 1.4L17 2l1.4 2.5L17 7l2.5-1.4L22 7l-1.4-2.5zm-7.63 5.29a1 1 0 0 0-1.41 0L1.29 18.96a1 1 0 0 0 0 1.41l2.34 2.34a1 1 0 0 0 1.41 0L16.7 11.05a1 1 0 0 0 0-1.41l-2.33-2.35zm-1.03 5.49-2.12-2.12 2.44-2.44 2.12 2.12-2.44 2.44z"/></svg>';
const ICON_MORE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4zm6 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4zm6 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4z"/></svg>';
const ICON_UPLOAD = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 20h14v-2H5v2zm7-18-7 7h4v6h6v-6h4l-7-7z"/></svg>';
const ICON_DOWNLOAD = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 20h14v-2H5v2zM19 9h-4V3H9v6H5l7 7 7-7z"/></svg>';
const ICON_LOOP = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg>';
const SKIP_SECONDS = 2;
const BAND_PADDING_SECONDS = 0.5;
// slower to hear the details, faster to go through a long clip
const PLAYBACK_RATES = [[0.5, "½×"], [1, "1×"], [1.25, "1.25×"], [1.5, "1.5×"], [2, "2×"]];

function formatSeconds(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  return `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;
}

function percentOf(seconds, duration) {
  return `${(Math.min(Math.max(seconds / duration, 0), 1) * 100).toFixed(3)}%`;
}

// free JSON in a table anyone may write: only numbers reach the page
function clipSegments(clip) {
  return Array.isArray(clip.segments) ? clip.segments.filter(Array.isArray).map((s) => [0, 1, 2].map((i) => Number(s[i]) || 0)) : [];
}

function isTrimmed(clip) {
  return clip.trim_start_s != null && clip.trim_end_s != null;
}

// the clip object (and its observation) behind a figure, from what the page loaded
function findClip(clipId) {
  for (const observation of state.observations.values()) {
    const clip = (observation.clips || []).find((item) => item.id === clipId);
    if (clip) return { clip, observation, observationId: observation.id };
  }
  for (const [observationId, entry] of state.trash.entries()) {
    const clip = entry.clips.find((item) => item.id === clipId);
    if (clip) return { clip, observation: null, observationId };
  }
  return null;
}

// clip_conf: BirdNET on the saved clip (the bands come from the same analysis); the live's own
// score, from other chunks of the stream, in the tooltip. A clip placed by hand in an observation
// of another species has neither: BirdNET's numbers were for the species it came from.
// single: the observation's only clip, whose number is already the card's "conf. max"
function clipFacts(clip, single = false) {
  const when = timeFormat.format(new Date(clip.recorded_at));
  const seconds = `${Math.round(clip.duration_s || 0)} s`;
  if (clip.manual) {
    const also = clip.linked_from ? " La stessa registrazione è anche nell'osservazione da cui viene." : "";
    return `${when} · <b class="by-hand" title="Messa qui a mano: BirdNET l'aveva analizzata per un'altra specie, quindi niente confidenza né bande.${also}">collegata a mano</b> · ${seconds}`;
  }
  const live = clip.live_confidence != null && Math.abs(clip.live_confidence - clip.confidence) >= 0.005
    ? ` title="BirdNET sulla clip salvata; il live aveva dato ${Number(clip.live_confidence).toFixed(3)}"` : "";
  const linked = clip.linked_from ? ' · <span title="La stessa registrazione è anche in un\'altra osservazione">collegata</span>' : "";
  if (clip.segments == null) {
    return `${when} · confidenza in analisi… · ${seconds}${linked}`;
  }
  if (single) return `${when}${linked} · ${seconds}`;
  return `${when}${linked} · conf <b class="conf-${confidenceClass(clip.confidence)}"${live}>${Number(clip.confidence).toFixed(3)}</b>
    · ${seconds}`;
}

// the X of a clip, as the one of an observation; once discarded the same button puts it back (↺)
function clipReviewLook(wrong) {
  return wrong
    ? { icon: ICON_UNDO, label: "Rimetti la clip nell'osservazione" }
    : { icon: ICON_CROSS, label: "Scarta: la clip non contiene la specie, va nel Cestino" };
}

// canUnlink: only when the observation has other clips (a lone clip is already on its own, and
// can still be linked elsewhere); onInat: its observation is on iNaturalist (the bin then removes
// only the files)
function clipHtml(clip, { folded = false, canUnlink = true, onInat = false, single = false } = {}) {
  const urls = mediaUrls(clip.media_path);
  const duration = Number(clip.duration_s) || 1;
  const segments = clipSegments(clip);
  const trimmed = isTrimmed(clip);
  const wrong = clip.review === "wrong";
  return `
    <figure class="clip review-${clip.review}${folded ? " folded" : ""}${state.selection.clips.has(clip.id) ? " selected" : ""}" data-clip="${escapeHtml(clip.id)}" data-duration="${duration}">
      <div class="spectrogram-box" title="Tocca una banda (verde: likely, ambra: unsure) per sentire dove BirdNET riconosce la specie, altrove per ascoltare da lì; trascina per selezionare">
        <img class="spectrogram" src="${escapeHtml(urls.spectrogram)}" alt="Spettrogramma" loading="lazy" draggable="false">
        ${segments.map(([start, end, confidence]) => `<span class="band band-${confidenceClass(confidence)}" style="left:${percentOf(start, duration)};width:${percentOf(end - start, duration)};--strength:${confidence}"></span>`).join("")}
        ${trimmed ? `<span class="trim-shade" style="left:0;width:${percentOf(clip.trim_start_s, duration)}"></span>
          <span class="trim-shade" style="left:${percentOf(clip.trim_end_s, duration)};right:0"></span>` : ""}
        <span class="selection hidden"></span>
        <span class="playhead"></span>
        <span class="clip-info">${clipFacts(clip, single)}</span>
        ${selectBox("clip", clip.id, "Seleziona la clip")}
        ${trimmed ? `<button type="button" class="trim-chip" data-player="untrim"
          title="Tagliata (il file resta intero): tocca per togliere il taglio">✂ ${Number(clip.trim_start_s).toFixed(1)}–${Number(clip.trim_end_s).toFixed(1)} ✕</button>` : ""}
        <span class="player-time">0:00 / ${formatSeconds(duration)}</span>
      </div>
      <audio preload="none" crossorigin="anonymous" src="${escapeHtml(urls.audio)}"></audio>
      <div class="player">
        <button type="button" class="play-button" data-player="toggle" aria-label="Riproduci">${ICON_PLAY}</button>
        <button type="button" class="tool" data-player="back" title="Indietro di ${SKIP_SECONDS} secondi">−${SKIP_SECONDS}s</button>
        <select class="tool" data-speed title="Velocità: più lenta per sentire i dettagli, più veloce per scorrere la clip"
          aria-label="Velocità di riproduzione">${PLAYBACK_RATES.map(([rate, label]) => `<option value="${rate}"${rate === 1 ? " selected" : ""}>${label}</option>`).join("")}</select>
        <button type="button" class="tool" data-player="loop" title="Ripeti in continuazione" aria-label="Ripeti" aria-pressed="false">${ICON_LOOP}</button>
        <button type="button" class="tool denoise" data-player="denoise" aria-label="Riduci il rumore" aria-pressed="false"
          title="Riduci il rumore: stima il fondo fuori dalle bande e lo sottrae. Tocca ancora per più forte, poi per l'originale">${ICON_DENOISE}</button>
        <span class="clip-tools">
        <button type="button" class="tool" data-player="link" title="Collega la clip anche a un'altra osservazione (o spostala): poi «Collega qui» su quella giusta"
          aria-label="Collega a un'altra osservazione">${ICON_LINK}<span class="tool-label">Collega</span></button>
        ${canUnlink ? `<button type="button" class="tool" data-player="unlink" title="Non è lo stesso uccello (o la stessa specie): stacca la clip in un'osservazione a sé"
          aria-label="Stacca la clip">${ICON_UNLINK}<span class="tool-label">Stacca</span></button>` : ""}
        <button type="button" class="tool${wrong ? " on" : ""}" data-clip-review="wrong"
          title="${clipReviewLook(wrong).label}" aria-label="${clipReviewLook(wrong).label}">${clipReviewLook(wrong).icon}</button>
        ${onInat && !wrong
          ? `<button type="button" class="tool trash-button" data-delete-clip
          title="Togli subito audio e spettrogramma da Supabase (sono su iNaturalist): la clip resta nei report" aria-label="Togli i file da Supabase">${ICON_TRASH}<span class="tool-label">Togli i file</span></button>`
          : `<button type="button" class="tool trash-button" data-delete-clip
          title="Elimina subito e per sempre questa clip" aria-label="Elimina definitivamente questa clip">${ICON_TRASH}<span class="tool-label">Elimina</span></button>`}
        <button type="button" class="tool more-tools" data-player="more" aria-expanded="false"
          title="Collega, stacca o elimina la clip" aria-label="Altre azioni sulla clip">${ICON_MORE}</button>
        </span>
      </div>
      ${candidatesHtml(clip)}
      <div class="selection-actions hidden">
        <span class="selection-label"></span>
        <button type="button" class="tool" data-player="play-selection">▶ Ascolta</button>
        <button type="button" class="tool on" data-player="trim" title="Tieni solo questa parte (il file resta intero)">✂ Taglia</button>
        <button type="button" class="tool" data-player="clear-selection" aria-label="Annulla la selezione">✕</button>
      </div>
    </figure>`;
}

// withDay: false in the Osservazioni list, where the day is already in the heading above the cards
function observationMeta(observation, facts, extra = "", withDay = true) {
  const first = facts.firstHeard ? hourFormat.format(new Date(facts.firstHeard)) : "";
  const last = facts.clips.length > 1 && facts.lastHeard ? hourFormat.format(new Date(facts.lastHeard)) : "";
  const hours = last && last !== first ? `${first}–${last}` : first;
  const when = withDay ? `${formatDay(observation.day)} ${hours}` : hours;
  return `<p class="meta">${when ? `<span>${when}</span>` : ""}
    ${facts.place ? `<span class="place">${escapeHtml(placeLabel(facts.place))}</span>` : ""}
    ${facts.byHandOnly ? '<span title="Confidenza massima di BirdNET tra le clip">conf. max <b class="by-hand">a mano</b></span>'
      : `<span title="Confidenza massima di BirdNET tra le clip">conf. max <b class="conf-${confidenceClass(facts.maxConfidence)}">${facts.maxConfidence.toFixed(3)}</b>
      <span class="conf-tag conf-${confidenceClass(facts.maxConfidence)}">${confidenceClass(facts.maxConfidence)}</span></span>`}
    ${facts.clips.length > 1 || facts.clips.every((clip) => clip.media_deleted_at)
      ? `<span>${facts.clips.length} clip</span>` : ""}${extra}</p>`;
}

// the clips still with their files: those on iNaturalist lost them after the upload and are not
// shown (their rows stay, counted in the card's facts and in the reports)
function clipsHtml(allClips, options = {}) {
  const clips = allClips.filter((clip) => !clip.media_deleted_at);
  if (!clips.length) return "";
  return `<div class="obs-clips">
      <div class="clips">${clips.map((clip, index) => clipHtml(clip, { single: allClips.length === 1, ...options,
        folded: index >= VISIBLE_CLIPS })).join("")}</div>
      ${clips.length > VISIBLE_CLIPS
        ? `<button type="button" class="show-clips" data-show-clips>Mostra altre ${clips.length - VISIBLE_CLIPS} clip</button>`
        : ""}
    </div>`;
}

// only the actions that make sense for the current status
function observationActions(observation) {
  const status = observation.status;
  const buttons = [];
  if (state.linking && state.linking.observation.id !== observation.id) {
    buttons.push('<button type="button" class="primary link-here" data-link-here>Collega qui</button>');
  }
  if (status === "confirmed") {
    buttons.push(`<button type="button" class="round inat" data-inat-upload title="Carica su iNaturalist (serve il token, pannello iNat)"
      aria-label="Carica su iNaturalist">${ICON_UPLOAD}</button>`);
  }
  if (observation.inat_observation_id) {
    buttons.push(`<a class="inat-link" href="https://www.inaturalist.org/observations/${Number(observation.inat_observation_id)}"
      target="_blank" rel="noopener">Vedi su iNat ↗</a>`);
  }
  // the round ones on the right, within reach of a right thumb; the tick last, the bin first (the
  // farthest from it)
  buttons.push('<span class="spacer"></span>');
  if (status !== "uploaded") buttons.push(`<button type="button" class="round ghost delete" data-delete-observation
    title="Elimina per sempre l'osservazione con tutte le sue clip (chiede conferma)" aria-label="Elimina definitivamente l'osservazione">${ICON_TRASH}</button>`);
  if (status !== "uploaded") buttons.push(`<button type="button" class="round ghost" data-fix-toggle title="Correggi la specie se BirdNET ha sbagliato"
    aria-label="Correggi la specie">${ICON_EDIT}</button>`);
  // on iNaturalist is final: its species follows iNaturalist, its files are gone
  if (status !== "pending" && status !== "uploaded") {
    buttons.push(`<button type="button" class="round ghost" data-status="pending" title="Rimetti da rivedere"
      aria-label="Rimetti da rivedere">${ICON_UNDO}</button>`);
  }
  if (status !== "rejected" && status !== "uploaded") {
    buttons.push(`<button type="button" data-status="rejected" class="round reject" title="Scarta: non è questa specie, va nel Cestino (tasto S, dopo averla ascoltata; Ctrl+Z annulla)"
      aria-label="Scarta">${ICON_CROSS}</button>`);
  }
  if (status === "pending" || status === "rejected") {
    buttons.push(`<button type="button" data-status="confirmed" class="round confirm" title="Conferma: la specie è giusta (tasto C, dopo averla ascoltata; Ctrl+Z annulla)"
      aria-label="Conferma">${ICON_CHECK}</button>`);
  }
  return buttons.join("");
}

function observationHtml(observation) {
  const facts = observationFacts(observation);
  const corrected = observation.corrected_scientific_name || "";
  // on iNaturalist the taxon is iNaturalist's: the PC's uploader copies it here every hour
  const onInat = observation.status === "uploaded";
  // in a list filtered on its status the badge would only repeat the filter
  const statusShownByFilter = $("#filter-status").value === observation.status;
  return `
    <article class="observation status-${observation.status} ${confidenceClass(facts.maxConfidence)}${facts.clips.some((clip) => !clip.media_deleted_at) ? "" : " no-clips"}${state.selection.observations.has(observation.id) ? " selected" : ""}" data-id="${observation.id}">
      ${speciesHeaderHtml(observation, statusShownByFilter ? "" : STATUS_LABELS[observation.status] || observation.status, observation.status, true)}
      ${observationMeta(observation, facts, "", state.view !== "observations")}
      <div class="fix${corrected ? "" : " hidden"}">
        <span>${onInat ? "Su iNaturalist" : "Specie corretta"}</span>
        <input data-field="corrected" list="species-list" placeholder="nome scientifico o italiano" aria-label="Specie corretta" value="${escapeHtml(corrected)}"
          ${onInat ? 'readonly title="La decide iNaturalist (identificazioni della comunità e tue): si aggiorna da sola ogni ora"' : ""}>
        ${fixExtrasHtml(corrected)}
      </div>
      <div class="actions">${observationActions(observation)}</div>
      ${clipsHtml(facts.clips, { canUnlink: facts.clips.length > 1, onInat: observation.status === "uploaded" })}
    </article>`;
}

content.addEventListener("click", async (event) => {
  const card = event.target.closest(".observation");
  if (!card) return;
  const id = Number(card.dataset.id);

  const pick = event.target.closest("[data-select-observation], [data-select-clip]");
  if (pick) {
    if (pick.dataset.selectObservation) toggleSelected(state.selection.observations, Number(pick.dataset.selectObservation), pick, ".observation");
    else toggleSelected(state.selection.clips, pick.dataset.selectClip, pick, ".clip");
    return;
  }

  const showClips = event.target.closest("[data-show-clips]");
  if (showClips) {
    card.querySelectorAll(".clip.folded").forEach((clip) => clip.classList.remove("folded"));
    showClips.remove();
    return;
  }

  const clipButton = event.target.closest("[data-clip-review]");
  if (clipButton) {
    const figure = clipButton.closest(".clip");
    const value = clipButton.classList.contains("on") ? "unreviewed" : "wrong";
    try {
      await updateClip(figure.dataset.clip, value);
      figure.classList.toggle("review-wrong", value === "wrong");
      figure.classList.toggle("review-unreviewed", value !== "wrong");
      clipButton.classList.toggle("on", value === "wrong");
      const look = clipReviewLook(value === "wrong");
      clipButton.innerHTML = look.icon;
      clipButton.title = look.label;
      clipButton.setAttribute("aria-label", look.label);
      const found = findClip(figure.dataset.clip);
      if (found) found.clip.review = value;
      if (state.view === "trash" && value !== "wrong") figure.remove();
      // no good clip left in a kept observation: the ✕ meant may have been the observation's
      const allWrong = [...card.querySelectorAll(".clip")].every((clip) => clip.classList.contains("review-wrong"));
      if (value === "wrong" && allWrong && state.view === "observations" && !card.classList.contains("status-rejected")) {
        setStatus("Nessuna clip buona rimasta: se non è questa specie, scarta l'osservazione con la ✕ tonda.");
      }
      refreshCounts();
    } catch (error) {
      setStatus(`Errore: ${errorReason(error)}`, true);
    }
    return;
  }

  const inatButton = event.target.closest("[data-inat-upload]");
  if (inatButton) {
    const observation = state.observations.get(id);
    if (!observation) return;
    inatButton.disabled = true;
    try {
      const released = await uploadObservationToInat(observation, (step) => setStatus(`iNaturalist: ${step}…`));
      setStatus(`Caricata su iNaturalist: ${released ? UPLOADED_MESSAGE : UPLOADED_LATER}.`);
      // now "caricata": it leaves a list filtered on another status (e.g. the confirmed ones)
      if (leavesFilteredView("uploaded")) removeCard(card);
      else card.outerHTML = observationHtml(observation);
      refreshCounts();
    } catch (error) {
      inatButton.disabled = false;
      setStatus(`iNaturalist: ${errorReason(error)}`, true);
    }
    return;
  }

  const deleteClipButton = event.target.closest("[data-delete-clip]");
  if (deleteClipButton) {
    const figure = deleteClipButton.closest(".clip");
    const found = findClip(figure.dataset.clip);
    if (!found) return;
    figure.querySelector("audio").pause();
    const deleted = await deleteForGood([{ observationId: found.observationId, whole: false, clips: [found.clip] }],
      { ask: false });
    if (deleted && found.clip.media_deleted_at && found.observation) {
      // on iNaturalist: only its files went, the clip stays in its observation and in the reports
      redrawObservation(found.observation);
    } else if (deleted && state.view !== "trash") {
      if (found.observation) found.observation.clips = found.observation.clips.filter((clip) => clip.id !== found.clip.id);
      figure.remove();
      if (!card.querySelector(".clip")) card.remove(); // it was its last clip: the observation is gone too
    }
    return;
  }

  // the whole observation, as "Elimina per sempre" of the selection: it asks first, since it takes
  // every clip with it
  if (event.target.closest("[data-delete-observation]")) {
    const observation = state.observations.get(id);
    if (!observation || observation.status === "uploaded") return; // final, in the history
    if (state.linking?.observation.id === id) stopLinking();
    card.querySelectorAll("audio").forEach((audio) => audio.pause());
    if (!(await deleteForGood([{ observationId: id, whole: true, clips: observation.clips || [] }]))) return;
    state.selection.observations.delete(id);
    (observation.clips || []).forEach((clip) => state.selection.clips.delete(clip.id));
    state.observations.delete(id);
    removeCard(card);
    updateBulkBar();
    return;
  }

  const deleteButton = event.target.closest("[data-delete]");
  if (deleteButton) {
    const entry = state.trash.get(id);
    if (entry) await deleteForGood([{ observationId: id, ...entry }]);
    return;
  }

  if (event.target.closest("[data-link-here]")) {
    try {
      await linkClipTo(id);
    } catch (error) {
      setStatus(`Collegamento non riuscito: ${errorReason(error)}`, true);
    }
    return;
  }

  const fixToggle = event.target.closest("[data-fix-toggle]");
  if (fixToggle) {
    const fix = card.querySelector(".fix");
    fix.classList.toggle("hidden");
    if (!fix.classList.contains("hidden") && matchMedia("(pointer: fine)").matches) fix.querySelector("input").focus();
    return;
  }

  const statusButton = event.target.closest("[data-status]");
  if (statusButton) {
    const changes = { status: statusButton.dataset.status };
    const corrected = card.querySelector('[data-field="corrected"]');
    if (corrected) changes.corrected = scientificName(corrected.value); // "" clears a previous correction
    const observation = state.observations.get(id);
    // what "Annulla" puts back: in the Cestino the observation was a rejected one
    const before = observation
      ? { status: observation.status, corrected: observation.corrected_scientific_name || "" }
      : state.view === "trash" ? { status: "rejected" } : null;
    try {
      await updateObservation(id, changes);
      // the species in the message: "Annulla" says what it takes back
      const species = card.querySelector(".obs-head h2")?.textContent.trim();
      setStatus(species ? `${species}: ${STATUS_LABELS[changes.status]}.` : `Osservazione ${STATUS_LABELS[changes.status]}.`, false, before && (async () => {
        await updateObservation(id, before);
        await Promise.all([render(), refreshCounts()]);
      }));
      if (leavesFilteredView(changes.status)) {
        removeCard(card);
      } else if (observation) {
        // drawn again: the actions depend on the status
        observation.status = changes.status;
        if (changes.corrected !== undefined) observation.corrected_scientific_name = changes.corrected.trim() || null;
        card.querySelectorAll("audio").forEach((audio) => audio.pause());
        card.outerHTML = observationHtml(observation);
      }
      refreshCounts();
    } catch (error) {
      setStatus(`Errore: ${errorReason(error)}`, true);
    }
  }
});

// next to the corrected species: its Italian name, to see it is the one meant, and the links
function fixExtrasHtml(name) {
  if (!name) return "";
  const italian = state.species.get(name)?.italian_name;
  return `<span class="fix-extras">${italian ? `<span class="fix-name">${escapeHtml(italian)}</span>` : ""}${speciesLinks(name)}</span>`;
}

// what was typed as the correction: a species already heard, written in Italian or English (or
// with other capitals), becomes its scientific name; anything else stays as typed
function scientificName(text) {
  const needle = text.trim().toLowerCase();
  if (!needle) return "";
  const known = [...state.species.values()].find((row) => [row.scientific_name, row.italian_name, row.english_name]
    .some((name) => (name || "").toLowerCase() === needle));
  return known ? known.scientific_name : text.trim();
}

// the corrected species is saved when you leave the field (or press Enter), without changing the status
content.addEventListener("change", async (event) => {
  const input = event.target.closest('[data-field="corrected"]');
  if (!input) return;
  const card = input.closest(".observation");
  const id = Number(card.dataset.id);
  input.value = scientificName(input.value); // now, before a ✓ tapped right after reads it
  try {
    await updateObservation(id, { corrected: input.value });
    const observation = state.observations.get(id);
    if (observation) observation.corrected_scientific_name = input.value.trim() || null;
    card.querySelector(".fix-extras")?.remove();
    input.insertAdjacentHTML("afterend", fixExtrasHtml(input.value.trim()));
    const name = input.value.trim();
    // a name never heard here may be a typo: it is what goes to iNaturalist
    // several clips: the correction is the whole observation's (one that is not the same bird: Stacca)
    const whole = card.querySelectorAll(".clip").length > 1 ? " Vale per tutte le clip: se una sola è diversa, staccala." : "";
    setStatus((!name ? "Correzione tolta."
      : state.species.has(name) ? `Specie corretta: ${name}.`
      : `Specie corretta: ${name} (mai sentita finora: controlla che il nome scientifico sia giusto).`) + (name ? whole : ""));
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  }
});

// a card leaves only when its new status no longer matches the list it is in: the status you
// are filtering on, or the Cestino (rejected only)
function leavesFilteredView(newStatus) {
  const statusFilter = $("#filter-status").value;
  return (state.view === "observations" && (newStatus === "uploaded" || (Boolean(statusFilter) && newStatus !== statusFilter)))
    || (state.view === "trash" && newStatus !== "rejected");
}

// when you were inside the card (scrolled down to its buttons), the next one comes in from its
// name, not from its middle; the focus moves to it
function removeCard(card) {
  card.querySelectorAll("audio").forEach((audio) => audio.pause());
  card.classList.add("leaving");
  const barBottom = $(".top-bar").offsetHeight; // whole: scrolling up brings back its title row
  const wasInside = card.getBoundingClientRect().top < barBottom && card.getBoundingClientRect().bottom > barBottom;
  const hadFocus = card.contains(document.activeElement); // the keyboard goes on with the next one
  setTimeout(() => {
    let next = card.nextElementSibling; // the next card, past the heading of its day
    while (next && !next.classList.contains("observation")) next = next.nextElementSibling;
    card.remove();
    dropEmptyDays();
    // the last one gone: drawn again, to say the list is empty (and what comes next)
    if (state.view === "observations" && !content.querySelector(".observation")) return render();
    if (!next?.classList.contains("observation")) return;
    if (hadFocus) (next.querySelector(".play-button") || next.querySelector("[data-status]"))?.focus({ preventScroll: true });
    if (wasInside) {
      window.scrollBy({ top: next.getBoundingClientRect().top - barBottom - 8 });
    }
  }, 0); // no fading out: it goes at once
}

// one clip at a time; every playback runs over a range: the kept part (trim), a BirdNET band,
// the selection or from a tapped point; "Ripeti" loops over it
const players = new WeakMap();

function playerState(figure) {
  if (!players.has(figure)) players.set(figure, { range: null, loop: false, selection: null });
  return players.get(figure);
}

function keptRange(figure) {
  const found = findClip(figure.dataset.clip);
  const duration = Number(figure.dataset.duration) || 0;
  if (found && isTrimmed(found.clip)) return { start: Number(found.clip.trim_start_s), end: Number(found.clip.trim_end_s) };
  return { start: 0, end: duration };
}

function seekWhenReady(audio, seconds) {
  if (audio.readyState >= 1) {
    audio.currentTime = seconds;
  } else {
    audio.addEventListener("loadedmetadata", () => { audio.currentTime = seconds; }, { once: true });
  }
}

// ---------------------------------------------------------------- volume

// One volume for every clip, set by you, up to +30 dB (×32): clips recorded until October 2026
// sit 40-50 dB under full scale, newer ones at the microphone's real level. The <audio> element
// stops at 100%, so playback goes through a Web Audio gain. Remembered in this browser.
const VOLUME_KEY = "volumeDb";
const VOLUME_MIN_DB = -20;
const VOLUME_MAX_DB = 30;
let volumeDb = Math.min(Math.max(Number(storageGet(VOLUME_KEY)) || 0, VOLUME_MIN_DB), VOLUME_MAX_DB);
let listeningContext = null;
const volumeGains = new Map(); // gain -> { audio, source }: the clips routed through the volume

function audioContext() {
  if (!listeningContext) {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) return null;
    listeningContext = new Context();
    // iPhone: keep playing with the silent switch on, as the plain <audio> element does
    if (navigator.audioSession) navigator.audioSession.type = "playback";
  }
  return listeningContext;
}

function volumeLabel(db) {
  return `${Math.round(100 * 10 ** (db / 20))}%`;
}

function routeThroughVolume(audio) {
  if (audio.dataset.volume) return;
  const context = audioContext();
  if (!context) return; // no Web Audio: plain playback, at most 100%
  // clips no longer on the page (the list drawn again): let them and their audio go
  for (const [gain, routed] of volumeGains) {
    if (routed.audio.isConnected) continue;
    routed.source.disconnect();
    gain.disconnect();
    volumeGains.delete(gain);
  }
  try {
    const gain = context.createGain();
    gain.gain.value = 10 ** (volumeDb / 20);
    const source = context.createMediaElementSource(audio);
    source.connect(gain).connect(context.destination);
    volumeGains.set(gain, { audio, source });
    audio.dataset.volume = "1";
  } catch (error) {
    console.warn("Volume oltre il 100% non disponibile per questa clip:", error);
  }
}

function setVolume(db) {
  volumeDb = Math.min(Math.max(db, VOLUME_MIN_DB), VOLUME_MAX_DB);
  storageSet(VOLUME_KEY, volumeDb ? String(volumeDb) : "");
  const now = listeningContext ? listeningContext.currentTime : 0;
  // also on what is playing now, smoothed over a few ms (no click)
  for (const gain of volumeGains.keys()) gain.gain.setTargetAtTime(10 ** (volumeDb / 20), now, 0.02);
  $("#volume").value = String(volumeDb);
  $("#volume-value").textContent = volumeLabel(volumeDb);
  $("#volume-value").classList.toggle("on", volumeDb !== 0);
  $("#volume-toggle").title = `Volume ${volumeLabel(volumeDb)}`;
}

// on the phone the volume opens under the bar; on a computer it is always there
$("#volume-toggle").addEventListener("click", () => {
  const open = $("#volume-panel").classList.toggle("open");
  $("#volume-toggle").setAttribute("aria-expanded", String(open));
});
$("#volume").addEventListener("input", (event) => setVolume(Number(event.target.value)));
$("#volume-value").addEventListener("click", () => setVolume(0)); // the percentage itself goes back to 100%
setVolume(volumeDb);

function playRange(figure, start, end) {
  const audio = figure.querySelector("audio");
  playerState(figure).range = { start, end };
  state.currentFigure = figure;
  audioContext()?.resume(); // inside the tap: browsers start audio only on a user gesture
  routeThroughVolume(audio);
  seekWhenReady(audio, start);
  audio.play().catch(playFailed);
}

function togglePlayback(figure) {
  const audio = figure.querySelector("audio");
  state.currentFigure = figure;
  if (!audio.paused) {
    audio.pause();
    return;
  }
  const kept = keptRange(figure);
  const range = playerState(figure).range || kept;
  const resume = audio.currentTime > range.start && audio.currentTime < range.end - 0.05 ? audio.currentTime : range.start;
  playRange(figure, resume, range.end);
  playerState(figure).range = range;
}

function skip(figure, seconds) {
  const audio = figure.querySelector("audio");
  const kept = keptRange(figure);
  audio.currentTime = Math.min(Math.max(audio.currentTime + seconds, kept.start), kept.end);
}

content.addEventListener("play", (event) => {
  document.querySelectorAll("#content audio").forEach((audio) => {
    if (audio !== event.target) audio.pause();
  });
  const figure = event.target.closest(".clip");
  figure?.classList.add("playing");
  const button = figure?.querySelector(".play-button");
  if (button) {
    button.innerHTML = ICON_PAUSE;
    button.setAttribute("aria-label", "Pausa");
  }
}, true);

for (const type of ["pause", "ended"]) {
  content.addEventListener(type, (event) => {
    const figure = event.target.closest(".clip");
    if (!figure) return;
    const player = playerState(figure);
    if (type === "ended" && player.loop && player.range) {
      playRange(figure, player.range.start, player.range.end);
      return;
    }
    figure.classList.remove("playing");
    const button = figure.querySelector(".play-button");
    button.innerHTML = ICON_PLAY;
    button.setAttribute("aria-label", "Riproduci");
  }, true);
}

content.addEventListener("timeupdate", (event) => {
  const audio = event.target;
  const figure = audio.closest(".clip");
  if (!figure) return;
  const duration = Number(figure.dataset.duration) || audio.duration || 1;
  figure.style.setProperty("--progress", String(Math.min(audio.currentTime / duration, 1)));
  figure.querySelector(".player-time").textContent = `${formatSeconds(audio.currentTime)} / ${formatSeconds(duration)}`;
  const player = playerState(figure);
  if (player.range && audio.currentTime >= player.range.end) {
    if (player.loop) {
      audio.currentTime = player.range.start;
    } else {
      audio.pause();
      audio.currentTime = player.range.start;
    }
  }
}, true);

// spectrogram: a tap plays from there, a horizontal drag selects a part
let drag = null;

function fractionAt(box, clientX) {
  const rect = box.getBoundingClientRect();
  return Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1);
}

function showSelection(figure, start, end) {
  const duration = Number(figure.dataset.duration) || 1;
  const mark = figure.querySelector(".selection");
  mark.classList.remove("hidden");
  mark.style.left = percentOf(start, duration);
  mark.style.width = percentOf(end - start, duration);
}

function clearSelection(figure) {
  playerState(figure).selection = null;
  figure.querySelector(".selection").classList.add("hidden");
  figure.querySelector(".selection-actions").classList.add("hidden");
}

content.addEventListener("pointerdown", (event) => {
  const box = event.target.closest(".spectrogram-box");
  if (!box || event.button > 0 || event.target.closest("button")) return; // the trim label is a button
  drag = { box, figure: box.closest(".clip"), x: event.clientX, from: fractionAt(box, event.clientX), moved: false };
  box.setPointerCapture(event.pointerId);
});

content.addEventListener("pointermove", (event) => {
  if (!drag) return;
  if (!drag.moved && Math.abs(event.clientX - drag.x) < 8) return;
  drag.moved = true;
  const duration = Number(drag.figure.dataset.duration) || 1;
  const to = fractionAt(drag.box, event.clientX);
  showSelection(drag.figure, Math.min(drag.from, to) * duration, Math.max(drag.from, to) * duration);
});

content.addEventListener("pointerup", (event) => {
  if (!drag) return;
  const { figure, box, from, moved } = drag;
  drag = null;
  const duration = Number(figure.dataset.duration) || 1;
  if (!moved) {
    const kept = keptRange(figure);
    const at = Math.min(Math.max(from * duration, kept.start), kept.end);
    clearSelection(figure);
    // inside a yellow band: just that band (with a little margin); elsewhere: from there on
    const found = findClip(figure.dataset.clip);
    const band = found ? clipSegments(found.clip).find(([start, end]) => at >= start && at <= end) : null;
    if (band) playRange(figure, Math.max(kept.start, band[0] - BAND_PADDING_SECONDS), Math.min(kept.end, band[1] + BAND_PADDING_SECONDS));
    else playRange(figure, at, kept.end);
    return;
  }
  const to = fractionAt(box, event.clientX);
  const start = Math.min(from, to) * duration;
  const end = Math.max(from, to) * duration;
  if (end - start < 0.3) {
    clearSelection(figure);
    return;
  }
  playerState(figure).selection = { start, end };
  showSelection(figure, start, end);
  figure.querySelector(".selection-label").textContent = `${start.toFixed(1)}–${end.toFixed(1)} s`;
  figure.querySelector(".selection-actions").classList.remove("hidden");
});

content.addEventListener("pointercancel", () => { drag = null; });

// the default rate too: a new source in the same player (noise reduction) would reset it to 1×
content.addEventListener("change", (event) => {
  const speed = event.target.closest("[data-speed]");
  if (!speed) return;
  const audio = speed.closest(".clip").querySelector("audio");
  const rate = Number(speed.value);
  audio.defaultPlaybackRate = rate;
  audio.playbackRate = rate;
  speed.classList.toggle("on", rate !== 1);
});

async function saveTrim(figure, start, end) {
  const found = findClip(figure.dataset.clip);
  if (!found) return;
  const values = { trim_start_s: start == null ? null : Number(start.toFixed(2)), trim_end_s: end == null ? null : Number(end.toFixed(2)) };
  const { error } = await state.client.from("clips").update(values).eq("id", found.clip.id);
  if (error) throw error;
  Object.assign(found.clip, values);
  const folded = figure.classList.contains("folded");
  figure.querySelector("audio").pause();
  figure.outerHTML = clipHtml(found.clip, { folded, canUnlink: (found.observation?.clips || []).length > 1,
    single: (found.observation?.clips || []).length === 1,
    onInat: found.observation?.status === "uploaded" });
  setStatus(start == null ? "Taglio tolto." : `Clip tagliata: ${values.trim_start_s}–${values.trim_end_s} s (il file resta intero).`);
}

// a spectrogram that does not load (file gone, no network): an empty box with a word, not a broken
// image; the bands and the audio still work. Audio that does not load: said in words, not the
// browser's "no supported sources"
content.addEventListener("error", (event) => {
  if (event.target.matches?.(".spectrogram")) {
    const box = event.target.closest(".spectrogram-box");
    box.classList.add("no-image");
    // recorded on the site and its WAV still in inbox/: not lost, the PC has yet to make it
    fetch(inboxUrl(box.closest(".clip").dataset.clip), { method: "HEAD" })
      .then((response) => box.classList.toggle("from-site", response.ok)).catch(() => {});
  }
  const audio = event.target.matches?.("audio") ? event.target : null;
  const figure = audio?.closest(".clip");
  if (audio && figure && audio.getAttribute("src")?.endsWith(".mp3") && !audio.dataset.inbox) {
    // recorded on the site, its MP3 not made yet by the PC: the WAV in inbox/
    audio.dataset.inbox = "1";
    audio.src = inboxUrl(figure.dataset.clip);
    audio.play().catch(playFailed);
    return;
  }
  if (audio && audio.getAttribute("src")) {
    setStatus("Audio non disponibile: nessuna connessione, o il file non è più su Supabase.", true);
  }
}, true);

// play() refused: a file that does not load is said by the error above
function playFailed(error) {
  if (error.name !== "NotSupportedError" && error.name !== "AbortError") setStatus("L'audio non è partito: tocca di nuovo ▶.", true);
}

content.addEventListener("click", async (event) => {
  const figure = event.target.closest(".clip");
  if (!figure) return;
  const control = event.target.closest("[data-player]");
  if (!control) return;
  const audio = figure.querySelector("audio");
  const player = playerState(figure);
  try {
    switch (control.dataset.player) {
      case "toggle":
        togglePlayback(figure);
        break;
      case "back":
        skip(figure, -SKIP_SECONDS);
        break;
      case "loop":
        player.loop = !player.loop;
        control.classList.toggle("on", player.loop);
        control.setAttribute("aria-pressed", String(player.loop));
        break;
      case "play-selection":
        if (player.selection) playRange(figure, player.selection.start, player.selection.end);
        break;
      case "clear-selection":
        clearSelection(figure);
        break;
      case "trim":
        if (player.selection) await saveTrim(figure, player.selection.start, player.selection.end);
        break;
      case "untrim": {
        // a tap on the chip is quick to make by mistake: "Annulla" puts the same cut back
        const { clip } = findClip(figure.dataset.clip) || {};
        const cut = clip && isTrimmed(clip) ? [Number(clip.trim_start_s), Number(clip.trim_end_s)] : null;
        await saveTrim(figure, null, null);
        if (cut) {
          setStatus("Taglio tolto.", false, () => saveTrim(content.querySelector(`.clip[data-clip="${CSS.escape(clip.id)}"]`), ...cut));
        }
        break;
      }
      case "denoise":
        await cycleDenoise(figure, control);
        break;
      case "unlink":
        await unlinkClip(figure);
        break;
      case "link":
        startLinking(figure);
        break;
      case "more": {
        const open = figure.classList.toggle("more-open");
        control.setAttribute("aria-expanded", String(open));
        // they come before ⋯ in the page: the focus goes to the first, Tab then runs through them
        if (open) figure.querySelector('[data-player="link"]')?.focus({ preventScroll: true });
        break;
      }
    }
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  }
});

// ---------------------------------------------------------------- noise reduction (listening only)

// Off -> medium -> strong -> off. The noise is the clip outside its yellow bands; the work runs in
// assets/denoise-worker.js. Measured on 14 real clips: medium lowers the background ~6 dB and
// lifts the bird over it in every clip (+2.5 dB); strong lowers it ~18 dB (+7 dB on average) but
// can eat a faint bird. Only for your ears: the file on Supabase, BirdNET and iNaturalist keep the
// original (BirdNET even scores denoised audio lower: it learnt on raw field recordings).
const DENOISE_LEVELS = [
  null,
  { label: "media", options: { overSubtraction: 1, floor: 0.3, percentile: 0.3 } },
  { label: "forte", options: { overSubtraction: 2, floor: 0.1, percentile: 0.5 } },
];
const denoisedUrls = new Map(); // "clip id|level" -> blob URL of the cleaned WAV
let denoiseWorker = null;
let denoiseJobs = 0;
const denoiseWaiting = new Map();

function denoiseInWorker(samples, rate, segments, options) {
  if (!denoiseWorker) {
    denoiseWorker = new Worker("./assets/denoise-worker.js?v=1");
    denoiseWorker.onmessage = (event) => {
      const { id, samples: cleaned } = event.data;
      denoiseWaiting.get(id)?.resolve(cleaned);
      denoiseWaiting.delete(id);
    };
    // it failed (or its file did not load): the jobs end with an error, not a button that spins
    // forever, and the next tap starts a new worker
    denoiseWorker.onerror = (event) => {
      event.preventDefault();
      denoiseWaiting.forEach(({ reject }) => reject(new Error("riduzione del rumore non riuscita")));
      denoiseWaiting.clear();
      denoiseWorker.terminate();
      denoiseWorker = null;
    };
  }
  const id = ++denoiseJobs;
  return new Promise((resolve, reject) => {
    denoiseWaiting.set(id, { resolve, reject });
    const copy = new Float32Array(samples); // transferred to the worker
    denoiseWorker.postMessage({ id, samples: copy, rate, segments, options }, [copy.buffer]);
  });
}

async function denoisedUrl(clip, level) {
  const key = `${clip.id}|${level}`;
  if (!denoisedUrls.has(key)) {
    const { samples, rate } = await decodeMono(clip);
    const cleaned = await denoiseInWorker(samples, rate, clipSegments(clip), DENOISE_LEVELS[level].options);
    denoisedUrls.set(key, URL.createObjectURL(wavBlob(cleaned, rate)));
  }
  return denoisedUrls.get(key);
}

// another source in the same player: same point, still playing if it was
function swapSource(audio, url) {
  const at = audio.currentTime;
  const playing = !audio.paused;
  audio.preload = "auto";
  audio.src = url;
  audio.load();
  seekWhenReady(audio, at);
  if (playing) audio.play().catch(playFailed);
}

async function cycleDenoise(figure, button) {
  const found = findClip(figure.dataset.clip);
  if (!found || button.classList.contains("working")) return;
  const player = playerState(figure);
  const level = ((player.denoise || 0) + 1) % DENOISE_LEVELS.length;
  const audio = figure.querySelector("audio");
  button.classList.add("working");
  try {
    const original = audio.dataset.inbox ? inboxUrl(found.clip.id) : mediaUrls(found.clip.media_path).audio;
    swapSource(audio, level ? await denoisedUrl(found.clip, level) : original);
    player.denoise = level;
    button.classList.toggle("on", level > 0);
    button.classList.toggle("strong", level === 2);
    button.setAttribute("aria-pressed", String(level > 0));
    // written on the spectrogram ("rumore ridotto: media"): the button stays one icon
    const box = figure.querySelector(".spectrogram-box");
    if (level) box.dataset.denoise = DENOISE_LEVELS[level].label;
    else delete box.dataset.denoise;
  } finally {
    button.classList.remove("working");
  }
}

// ---------------------------------------------------------------- examples, candidates, unlink

// an example of the species from iNaturalist (research grade, most voted), played here; a second
// tap plays the next one, a tap while it plays stops it. Its own <audio>, outside the volume gain:
// iNaturalist's files cannot go through Web Audio (no CORS), and examples are loud enough.
const examples = new Map(); // scientific name -> [{ url, attribution }]
const exampleNext = new Map();
let exampleAudio = null;

async function exampleSounds(name) {
  if (!examples.has(name)) {
    const taxon = state.species.get(name)?.inat_taxon_id;
    const query = taxon ? `taxon_id=${Number(taxon)}` : `taxon_name=${encodeURIComponent(name)}`;
    const response = await fetch(`${INAT_API}/observations?${query}&sounds=true&quality_grade=research&order_by=votes&per_page=10`);
    if (!response.ok) throw new Error(`iNaturalist non risponde (${response.status})`);
    const data = await response.json();
    examples.set(name, (data.results || []).flatMap((observation) => (observation.sounds || [])
      .filter((sound) => sound.file_url)
      .map((sound) => ({ url: sound.file_url, attribution: sound.attribution || "iNaturalist" }))));
  }
  return examples.get(name);
}

function stopExample() {
  if (!exampleAudio) return;
  exampleAudio.pause();
  document.querySelectorAll(".example-button.on").forEach((button) => button.classList.remove("on"));
}

async function playExample(name, button) {
  if (exampleAudio && !exampleAudio.paused && button.classList.contains("on")) {
    stopExample();
    return;
  }
  stopExample();
  document.querySelectorAll("#content audio").forEach((audio) => audio.pause());
  button.classList.add("working");
  try {
    const sounds = await exampleSounds(name);
    if (!sounds.length) {
      setStatus(`Nessun esempio audio di ${name} su iNaturalist.`);
      return;
    }
    // the next one; a file this browser cannot play (an Ogg on an older iPhone): the one after
    let index;
    for (let tries = 0; ; tries += 1) {
      index = (exampleNext.get(name) || 0) % sounds.length;
      exampleNext.set(name, index + 1);
      exampleAudio = new Audio(sounds[index].url);
      try {
        await exampleAudio.play();
        break;
      } catch (error) {
        if (error.name !== "NotSupportedError" || tries + 1 >= sounds.length) throw error;
      }
    }
    exampleAudio.addEventListener("ended", () => button.classList.remove("on"));
    button.classList.add("on");
    setStatus(`Esempio ${index + 1} di ${sounds.length}: ${sounds[index].attribution} (iNaturalist)`);
  } catch (error) {
    setStatus(`Esempio non disponibile: ${errorReason(error)}`, true);
  } finally {
    button.classList.remove("working");
  }
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-example]");
  if (button) playExample(button.dataset.example, button);
});
content.addEventListener("play", stopExample, true); // a clip starts: the example stops

// BirdNET's three most likely species in the clip; a tap opens the correction with that name
// BirdNET's likely species (tap one to correct the observation) and, beside them, what Perch
// hears in the same clip (perch.py): a double check, only to read
function candidatesHtml(clip) {
  const candidates = Array.isArray(clip.candidates) ? clip.candidates : [];
  const perch = Array.isArray(clip.perch) ? clip.perch : [];
  if (!candidates.length && !perch.length) return "";
  return `<div class="candidates">
      ${candidates.length ? `<span class="opinion"><span title="Le specie più probabili per BirdNET in questa clip: tocca per correggere l'osservazione">BirdNET:</span>
      ${candidates.map(([name, english, confidence]) => {
        const label = state.species.get(name)?.italian_name || english || name;
        return `<button type="button" class="candidate conf-${confidenceClass(confidence)}" data-candidate="${escapeHtml(name)}"
          title="${escapeHtml(name)}">${escapeHtml(label)} <b>${Number(confidence).toFixed(2)}</b></button>`;
      }).join("")}</span>` : ""}
      ${perch.length ? `<span class="opinion"><span title="Perch (Google DeepMind) sulla stessa clip: quanto pesa ogni specie tra quelle osservate qui intorno. Un secondo parere, su un'altra scala rispetto a BirdNET">Perch:</span>
      ${perch.map(([name, share]) => `<span class="candidate perch" title="${escapeHtml(name)}">${escapeHtml(state.species.get(name)?.italian_name || name)}
        <b>${Math.round(Number(share) * 100)}%</b></span>`).join("")}</span>` : ""}
    </div>`;
}

content.addEventListener("click", (event) => {
  const chip = event.target.closest("[data-candidate]");
  if (!chip) return;
  const card = chip.closest(".observation");
  const fix = card?.querySelector(".fix");
  if (!fix) return;
  fix.classList.remove("hidden");
  const input = fix.querySelector("input");
  input.value = chip.dataset.candidate;
  // saved at once, as when leaving the field: no keyboard opening on the phone for a name already chosen
  input.dispatchEvent(new Event("change", { bubbles: true }));
});

// a clip that is not the same bird (or species) as the rest: it becomes an observation of its own
function localDay(iso) {
  const date = new Date(iso);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

async function unlinkClip(figure) {
  const found = findClip(figure.dataset.clip);
  const card = figure.closest(".observation");
  if (!found?.observation || !card) return;
  if ((found.observation.clips || []).length < 2) {
    setStatus("È già l'unica clip della sua osservazione.");
    return;
  }
  const { data, error } = await state.client.from("observations")
    .insert({ day: localDay(found.clip.recorded_at), scientific_name: found.observation.scientific_name, status: "pending" })
    .select("*, species(italian_name,english_name,german_name)").single();
  if (error) throw error;
  const { error: moveError } = await state.client.from("clips").update({ observation_id: data.id }).eq("id", found.clip.id);
  if (moveError) {
    // the clip stayed where it was: not an empty observation left behind (else the PC removes it within the hour)
    await state.client.from("observations").delete().eq("id", data.id);
    throw moveError;
  }
  found.observation.clips = found.observation.clips.filter((clip) => clip.id !== found.clip.id);
  found.clip.observation_id = data.id;
  const separate = { ...data, clips: [found.clip] };
  state.observations.set(separate.id, separate);
  figure.querySelector("audio")?.pause();
  card.outerHTML = observationHtml(found.observation);
  content.querySelector(`.observation[data-id="${found.observation.id}"]`)
    .insertAdjacentHTML("afterend", observationHtml(separate));
  refreshCounts();
  setStatus("Clip staccata: ora è un'osservazione a sé, da rivedere (correggi la specie con la matita se serve).");
}

// ---------------------------------------------------------------- selection, actions in bulk

// "Seleziona" puts a round box on every observation and clip of the list, and a bar at the bottom
// with the actions of the single ones: confirm, back to review, discard, iNaturalist, delete. The
// same rules as one at a time: discarding a clip marks it wrong (it goes to the Cestino), what is on
// iNaturalist is final and every action skips it. A clip of an observation picked as a whole goes
// with it. Each action clears what it was done on.
function selectBox(kind, id, label) {
  const on = (kind === "observation" ? state.selection.observations : state.selection.clips).has(id);
  return `<button type="button" class="select-box" data-select-${kind}="${escapeHtml(String(id))}" aria-pressed="${on}"
    aria-label="${label}" title="${label}">${ICON_CHECK}</button>`;
}

function toggleSelected(set, id, box, holder) {
  const on = !set.has(id);
  if (on) set.add(id);
  else set.delete(id);
  box.setAttribute("aria-pressed", String(on));
  box.closest(holder)?.classList.toggle("selected", on);
  updateBulkBar();
}

function clearPicked() {
  state.selection.observations.clear();
  state.selection.clips.clear();
  content.querySelectorAll(".selected").forEach((element) => element.classList.remove("selected"));
  content.querySelectorAll('.select-box[aria-pressed="true"]').forEach((box) => box.setAttribute("aria-pressed", "false"));
  updateBulkBar();
}

function setSelecting(on) {
  state.selection.on = on;
  document.body.classList.toggle("selecting", on);
  $("#select-toggle").classList.toggle("on", on);
  $("#select-toggle").setAttribute("aria-pressed", String(on));
  clearPicked();
}

function pickedObservations() {
  return [...state.selection.observations].map((id) => state.observations.get(id)).filter(Boolean);
}

// clips picked on their own (not inside an observation picked as a whole)
function pickedClips() {
  return [...state.selection.clips].map(findClip)
    .filter((found) => found?.observation && !state.selection.observations.has(found.observation.id));
}

const STATUS_PLURALS = { pending: "da rivedere", confirmed: "confermate", rejected: "scartate", uploaded: "caricate" };

const BULK_ACTIONS = [
  ["pending", "round ghost", ICON_UNDO, "Rimetti da rivedere (le clip scartate tornano nell'osservazione)"],
  ["rejected", "round reject", ICON_CROSS, "Scarta: le osservazioni vanno nel Cestino, le clip anche"],
  ["confirmed", "round confirm", ICON_CHECK, "Conferma le osservazioni"],
  ["inat", "round inat", ICON_UPLOAD, "Carica su iNaturalist le osservazioni confermate"],
  ["delete", "round danger", ICON_TRASH, "Elimina per sempre (chiede conferma)"],
];

$("#bulk-bar").innerHTML = `
  <span id="bulk-count" class="bulk-count"></span>
  <button type="button" data-bulk="all">Tutte</button>
  <span class="spacer"></span>
  <span class="bulk-actions">${BULK_ACTIONS.map(([action, kind, icon, title]) => `<button type="button" class="${kind}"
    data-bulk="${action}" title="${title}" aria-label="${title}">${icon}</button>`).join("")}</span>
  <button type="button" class="bulk-done" data-bulk="done">Fine</button>`;

function updateBulkBar() {
  const bar = $("#bulk-bar");
  bar.classList.toggle("hidden", !state.selection.on);
  if (!state.selection.on) return;
  const observations = pickedObservations();
  const clips = pickedClips();
  const parts = [
    observations.length ? `${observations.length} ${observations.length === 1 ? "osservazione" : "osservazioni"}` : "",
    clips.length ? `${clips.length} clip` : "",
  ].filter(Boolean);
  $("#bulk-count").textContent = parts.join(" · ") || "Tocca i cerchi";
  const open = observations.filter((o) => o.status !== "uploaded"); // on iNaturalist: final
  const able = {
    pending: open.some((o) => o.status !== "pending") || clips.some(({ clip }) => clip.review === "wrong"),
    rejected: open.some((o) => o.status !== "rejected") || clips.some(({ clip }) => clip.review !== "wrong"),
    confirmed: open.some((o) => o.status !== "confirmed"),
    inat: open.some((o) => o.status === "confirmed"),
    delete: open.length + clips.length > 0,
  };
  Object.entries(able).forEach(([action, on]) => { bar.querySelector(`[data-bulk="${action}"]`).disabled = !on; });
  const cards = [...content.querySelectorAll(".observation")];
  bar.querySelector('[data-bulk="all"]').textContent =
    cards.length && cards.every((card) => state.selection.observations.has(Number(card.dataset.id))) ? "Nessuna" : "Tutte";
}

function cardOf(observation) {
  return content.querySelector(`.observation[data-id="${observation.id}"]`);
}

// a status for the observations, and for the clips picked alone what it means for a clip:
// discarded (wrong) or back in their observation (unreviewed)
// Map.groupBy, which phones before iOS 17.4 do not have
function groupBy(items, keyOf) {
  const groups = new Map();
  for (const item of items) {
    const key = keyOf(item);
    groups.set(key, [...(groups.get(key) || []), item]);
  }
  return groups;
}

async function bulkStatus(status) {
  const observations = pickedObservations().filter((o) => o.status !== status && o.status !== "uploaded");
  const clipReview = { rejected: "wrong", pending: "unreviewed" }[status];
  const clips = clipReview ? pickedClips().filter(({ clip }) => clip.review !== clipReview) : [];
  // for "Annulla": each one back to what it was, grouped so that it takes a request per value
  const before = { observations: groupBy(observations, (o) => o.status), clips: groupBy(clips, ({ clip }) => clip.review) };
  if (observations.length) {
    const { error } = await state.client.from("observations")
      .update({ status, reviewed_at: new Date().toISOString() }).in("id", observations.map((o) => o.id));
    if (error) throw error;
  }
  if (clips.length) {
    const { error } = await state.client.from("clips").update({ review: clipReview }).in("id", clips.map(({ clip }) => clip.id));
    if (error) throw error;
  }
  const redraw = new Set();
  for (const observation of observations) {
    observation.status = status;
    state.selection.observations.delete(observation.id);
    if (leavesFilteredView(status)) removeCard(cardOf(observation));
    else redraw.add(observation);
  }
  for (const { clip, observation } of clips) {
    clip.review = clipReview;
    state.selection.clips.delete(clip.id);
    redraw.add(observation);
  }
  redraw.forEach((observation) => { if (cardOf(observation)) redrawObservation(observation); });
  setStatus([
    observations.length ? (observations.length === 1 ? `1 osservazione ${STATUS_LABELS[status]}`
      : `${observations.length} osservazioni ${STATUS_PLURALS[status]}`) : "",
    clips.length ? `${clips.length} clip ${clipReview === "wrong" ? (clips.length === 1 ? "scartata" : "scartate")
      : (clips.length === 1 ? "rimessa nell'osservazione" : "rimesse nell'osservazione")}` : "",
  ].filter(Boolean).join(", ") + ".", false, async () => {
    for (const [previous, group] of before.observations) {
      const { error } = await state.client.from("observations")
        .update({ status: previous, reviewed_at: new Date().toISOString() }).in("id", group.map((o) => o.id));
      if (error) throw error;
    }
    for (const [previous, group] of before.clips) {
      const { error } = await state.client.from("clips").update({ review: previous }).in("id", group.map(({ clip }) => clip.id));
      if (error) throw error;
    }
    await Promise.all([render(), refreshCounts()]);
  });
  refreshCounts();
  updateBulkBar();
}

async function bulkDelete() {
  const observations = pickedObservations().filter((o) => o.status !== "uploaded"); // final, in the history
  const byObservation = new Map();
  for (const { clip, observation } of pickedClips()) {
    if (!byObservation.has(observation.id)) byObservation.set(observation.id, { observationId: observation.id, whole: false, clips: [] });
    byObservation.get(observation.id).clips.push(clip);
  }
  const entries = [...observations.map((o) => ({ observationId: o.id, whole: true, clips: o.clips || [] })), ...byObservation.values()];
  if (!(await deleteForGood(entries))) return; // it asked first, and says how it went
  for (const observation of observations) {
    state.selection.observations.delete(observation.id);
    state.observations.delete(observation.id);
    removeCard(cardOf(observation));
  }
  for (const entry of byObservation.values()) {
    const observation = state.observations.get(entry.observationId);
    entry.clips.forEach((clip) => state.selection.clips.delete(clip.id));
    if (!observation) continue;
    // the rows deleted go; those on iNaturalist stay, without their files
    observation.clips = observation.clips.filter((clip) => !entry.clips.includes(clip) || clip.media_deleted_at);
    if (!observation.clips.length) {
      state.observations.delete(observation.id);
      removeCard(cardOf(observation));
    } else {
      redrawObservation(observation);
    }
  }
  updateBulkBar();
}

async function bulkInat() {
  const observations = pickedObservations().filter((o) => o.status === "confirmed");
  let done = 0;
  for (const [index, observation] of observations.entries()) {
    try {
      await uploadObservationToInat(observation, (step) => setStatus(`iNaturalist ${index + 1}/${observations.length}: ${step}…`));
      done += 1;
      state.selection.observations.delete(observation.id);
      if (leavesFilteredView("uploaded")) removeCard(cardOf(observation));
      else redrawObservation(observation);
    } catch (error) {
      setStatus(`iNaturalist: ${errorReason(error)}`, true);
      if (/token|collega/i.test(error.message)) break; // no point going on without a valid token
    }
  }
  if (done) setStatus(`iNaturalist: caricate ${done} di ${observations.length}.`, done < observations.length);
  refreshCounts();
  updateBulkBar();
}

$("#select-toggle").addEventListener("click", () => setSelecting(!state.selection.on));

$("#bulk-bar").addEventListener("click", async (event) => {
  const button = event.target.closest("[data-bulk]");
  if (!button || button.disabled) return;
  const action = button.dataset.bulk;
  if (action === "done") {
    setSelecting(false);
    return;
  }
  if (action === "all") {
    const cards = [...content.querySelectorAll(".observation")];
    const everything = cards.every((card) => state.selection.observations.has(Number(card.dataset.id)));
    cards.forEach((card) => {
      const id = Number(card.dataset.id);
      if (everything) state.selection.observations.delete(id);
      else state.selection.observations.add(id);
      card.classList.toggle("selected", !everything);
      card.querySelector("[data-select-observation]")?.setAttribute("aria-pressed", String(!everything));
    });
    updateBulkBar();
    return;
  }
  const buttons = [...$("#bulk-bar").querySelectorAll("button")];
  buttons.forEach((each) => { each.disabled = true; });
  try {
    if (action === "delete") await bulkDelete();
    else if (action === "inat") await bulkInat();
    else await bulkStatus(action);
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  } finally {
    buttons.forEach((each) => { each.disabled = false; });
    updateBulkBar();
  }
});

// ---------------------------------------------------------------- link a clip to another observation

// "Collega" on a clip, then "Collega qui" on another observation: the clip appears there too
// ("anche qui": a second clip row with the same files) or moves there ("sposta"), and is part of it
// from then on, ready for iNaturalist. No new analysis: you know what is in it. In an observation of
// another species BirdNET's numbers no longer apply (they were for the species it came from): the
// clip is marked as placed by hand (clips.manual), without clip_conf or bands, and leaves
// max_obs_conf alone; its candidates stay, they still say what BirdNET hears in it. The only clip of
// an observation is never moved away (that observation would be left empty, and its species may
// well be in the clip too): it is linked, and stays there as well.
function showLinking() {
  const banner = $("#link-banner");
  banner.classList.toggle("hidden", !state.linking);
  document.querySelectorAll("[data-link-here]").forEach((button) => button.remove());
  if (!state.linking) return;
  const { clip, observation, mode } = state.linking;
  $("#link-what").textContent = `Collega la clip delle ${timeFormat.format(new Date(clip.recorded_at))} `
    + `(${state.species.get(observation.scientific_name)?.italian_name || observation.scientific_name}): `
    + "tocca «Collega qui» sull'osservazione giusta.";
  const alone = (observation.clips || []).length < 2;
  document.querySelectorAll("[data-link-mode]").forEach((button) => button.classList.toggle("on", button.dataset.linkMode === (alone ? "copy" : mode)));
  const move = document.querySelector('[data-link-mode="move"]');
  move.disabled = alone;
  move.title = alone
    ? "È l'unica clip della sua osservazione: resta anche lì (la sua specie può esserci comunque; se non c'è, scartala lì)"
    : "Lascia la sua osservazione";
  content.querySelectorAll(".observation").forEach((card) => {
    if (Number(card.dataset.id) !== observation.id && !card.classList.contains("trash")) {
      card.querySelector(".actions")?.insertAdjacentHTML("afterbegin",
        '<button type="button" class="primary link-here" data-link-here>Collega qui</button>');
    }
  });
}

function startLinking(figure) {
  const found = findClip(figure.dataset.clip);
  if (!found?.observation) return;
  state.linking = { clip: found.clip, observation: found.observation, mode: state.linking?.mode || "copy" };
  showLinking();
}

function stopLinking() {
  state.linking = null;
  showLinking();
}

function redrawObservation(observation) {
  const card = content.querySelector(`.observation[data-id="${observation.id}"]`);
  if (!card) return;
  card.querySelectorAll("audio").forEach((audio) => audio.pause());
  card.outerHTML = observationHtml(observation);
}

async function linkClipTo(targetId) {
  const { clip, observation: source } = state.linking;
  const target = state.observations.get(targetId);
  if (!target) return;
  const chosen = state.linking.mode;
  const mode = (source.clips || []).length < 2 ? "copy" : chosen;
  const sameSpecies = target.scientific_name === source.scientific_name;
  const byHand = sameSpecies ? {} : { manual: true, confidence: 0, segments: [] };
  if (mode === "move") {
    const { error } = await state.client.from("clips").update({ observation_id: targetId, ...byHand }).eq("id", clip.id);
    if (error) throw error;
    source.clips = source.clips.filter((item) => item.id !== clip.id);
    Object.assign(clip, { observation_id: targetId, ...byHand });
    target.clips = [...(target.clips || []), clip];
    redrawObservation(source);
  } else {
    const { created_at: _created, ...fields } = clip;
    const copy = { ...fields, ...byHand, id: `${clip.linked_from || clip.id}@${targetId}`, observation_id: targetId,
      review: "unreviewed", inat_sound_id: null, linked_from: clip.linked_from || clip.id };
    const { error } = await state.client.from("clips").insert(copy);
    if (error) throw new Error(error.code === "23505" ? "la clip è già in quell'osservazione" : error.message);
    target.clips = [...(target.clips || []), copy];
  }
  stopLinking();
  redrawObservation(target);
  refreshCounts();
  setStatus(`Clip ${mode === "move" ? "spostata" : "collegata anche"} qui: fa parte di questa osservazione e si carica con lei su iNaturalist.`
    + (mode !== chosen ? " Era l'unica della sua osservazione, quindi resta anche lì." : ""));
}

$("#link-cancel").addEventListener("click", stopLinking);
document.querySelectorAll("[data-link-mode]").forEach((button) => button.addEventListener("click", () => {
  if (!state.linking) return;
  state.linking.mode = button.dataset.linkMode;
  showLinking();
}));

// keyboard on a computer: space plays/pauses the last clip used, arrows move by 2 s; C and S
// confirm or reject the observation of that clip (once: then a clip has to be played again);
// Ctrl+Z takes it back
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && state.selection.on) {
    setSelecting(false);
    return;
  }
  // Escape also leaves the linking of a clip, and closes the clips' "⋯"
  if (event.key === "Escape" && (state.linking || content.querySelector(".clip.more-open"))) {
    if (state.linking) stopLinking();
    content.querySelectorAll(".clip.more-open").forEach((clip) => {
      clip.classList.remove("more-open");
      clip.querySelector('[data-player="more"]').setAttribute("aria-expanded", "false");
    });
    return;
  }
  if (event.target.closest("input, textarea, select")) return;
  // Ctrl+Z (Cmd+Z on a Mac): the "Annulla" of the message, while it is there
  const undo = $("#status-line .undo");
  if (undo && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undo.click();
    return;
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const verdict = { c: "confirmed", s: "rejected" }[event.key.toLowerCase()];
  if (verdict) {
    const card = state.currentFigure?.isConnected && state.currentFigure.closest(".observation");
    const button = card && card.querySelector(`.actions [data-status="${verdict}"]`);
    if (button) {
      event.preventDefault();
      button.click();
    }
    return;
  }
  if (event.target.closest("button, a, summary")) return; // space there opens or presses it
  const figure = state.currentFigure?.isConnected ? state.currentFigure : content.querySelector(".clip:not(.folded)");
  if (!figure) return;
  if (event.key === " ") {
    event.preventDefault();
    togglePlayback(figure);
  } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    skip(figure, event.key === "ArrowLeft" ? -SKIP_SECONDS : SKIP_SECONDS);
  }
});

// an empty list says why: all done (and what comes next), or the filters (with a way out of them)
function emptyListHtml(onInat, toUpload = 0) {
  const status = $("#filter-status").value;
  const narrowed = $("#filter-species").value.trim() || $("#filter-from").value || $("#filter-to").value
    || $("#filter-confidence").value;
  if (!narrowed && !status) {
    return `<p class="empty">Nessuna osservazione da gestire: quelle già su iNaturalist sono
      <button type="button" class="species-link" data-open-inat>nel Report</button>.</p>`;
  }
  if (!narrowed && status === "pending") {
    return `<p class="empty">Niente da rivedere: tutto in ordine.${toUpload ? `
      <button type="button" class="species-link" data-open-inat-panel>${toUpload} ${toUpload === 1 ? "confermata" : "confermate"}
      da caricare su iNaturalist</button>` : ""}</p>`;
  }
  return `<p class="empty">Nessuna osservazione ${onInat ? "da gestire " : ""}con questi filtri.
    <button type="button" class="species-link" data-clear-filters>Mostra tutte</button></p>`;
}

// The list goes by day, newest first: one heading per day ("Oggi", "Ieri", "dom 1 nov"), so the
// cards say only the hour. A page loaded later goes on under the last heading when it is the same day.
function daysAgo(isoDay) {
  return Math.round((new Date(`${localDay(new Date().toISOString())}T12:00:00`) - new Date(`${isoDay}T12:00:00`)) / 86400000);
}

function dayHeading(isoDay) {
  const ago = daysAgo(isoDay);
  const label = ago === 0 ? "Oggi" : ago === 1 ? "Ieri" : formatDay(isoDay);
  return `<h2 class="day-head" data-day="${escapeHtml(isoDay)}">${label}${ago <= 1 ? ` <small>${formatDay(isoDay)}</small>` : ""}</h2>`;
}

function listHtml(rows) {
  let day = [...content.querySelectorAll(".day-head")].pop()?.dataset.day;
  return rows.map((row) => {
    const heading = row.day !== day ? dayHeading(row.day) : "";
    day = row.day;
    return heading + observationHtml(row);
  }).join("");
}

// a heading left with no card under it goes too
function dropEmptyDays() {
  content.querySelectorAll(".day-head").forEach((head) => {
    if (!head.nextElementSibling?.classList.contains("observation")) head.remove();
  });
}

// A page is painted when its data arrives: a slower answer to an older request (another tab
// tapped meanwhile, a filter still being typed on a slow phone) must not cover a newer one.
// Each repaint takes a number; "load more" belongs to the list it extends.
let paintToken = 0;
const superseded = (token) => token !== paintToken;

async function renderObservations(append = false) {
  const token = append ? paintToken : ++paintToken;
  if (!append) state.offset = 0;
  const first = !append && firstPage;
  firstPage = null;
  const [rows, onInat] = await Promise.all([first || fetchObservations(), append ? 0 : uploadedAlongside()]);
  if (superseded(token)) return;
  if (!append) {
    // replaced only now that the new list is here: no blank page while it loads
    content.querySelectorAll("audio").forEach((audio) => audio.pause());
    content.innerHTML = "";
    state.observations = new Map();
  }
  rows.forEach((row) => state.observations.set(row.id, row));
  content.insertAdjacentHTML("beforeend", listHtml(rows));
  state.offset += rows.length;
  $("#more").classList.toggle("hidden", rows.length < PAGE_SIZE);
  if (!content.children.length) {
    // nothing left to review: the next step is iNaturalist
    const allReviewed = $("#filter-status").value === "pending";
    const { count } = allReviewed
      ? await state.client.from("observations").select("id", { count: "exact", head: true }).eq("status", "confirmed")
      : {};
    if (superseded(token)) return;
    content.innerHTML = emptyListHtml(onInat, count || 0);
  }
  if (onInat) {
    content.insertAdjacentHTML("afterbegin", `<p class="on-inat-note">+${onInat} ${onInat === 1 ? "osservazione" : "osservazioni"}
      su iNaturalist: <button type="button" class="species-link" data-open-inat>nel Report</button></p>`);
  }
}

// "N confermate da caricare", from an empty "Da rivedere": the iNaturalist panel, open
content.addEventListener("click", (event) => {
  if (!event.target.closest("[data-open-inat-panel]")) return;
  if ($("#inat-panel").classList.contains("hidden")) $("#inat-toggle").click();
  window.scrollTo({ top: 0 });
});

// "Mostra tutte", from an empty list: every filter off
content.addEventListener("click", (event) => {
  if (!event.target.closest("[data-clear-filters]")) return;
  for (const id of ["#filter-status", "#filter-confidence", "#filter-species", "#filter-from", "#filter-to"]) $(id).value = "";
  render();
});

// "nel Report": the report, with its iNaturalist list open
content.addEventListener("click", (event) => {
  if (!event.target.closest("[data-open-inat]")) return;
  state.openInatList = true;
  state.view = "report";
  window.scrollTo({ top: 0 });
  render();
});

// the next page loads by itself when the end of the list comes into view
let loadingMore = false;
async function loadMore() {
  // not while the list is being drawn again: it would load its first page twice
  if (loadingMore || content.classList.contains("busy") || $("#more").classList.contains("hidden")
    || state.view !== "observations") return;
  loadingMore = true;
  $("#more").textContent = "Carico…";
  try {
    await renderObservations(true);
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  } finally {
    loadingMore = false;
    $("#more").textContent = "Carica altre";
  }
}

if ("IntersectionObserver" in window) {
  new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) loadMore();
  }, { rootMargin: "600px 0px" }).observe($("#more"));
}

// ---------------------------------------------------------------- Cestino

async function fetchTrash() {
  // all of them, page by page: "Svuota il cestino" empties what the badge counts
  const [rejected, partial] = await Promise.all([
    fetchAll(() => state.client.from("observations").select(OBSERVATION_SELECT)
      .eq("status", "rejected").order("day", { ascending: false }).order("id")),
    // kept observations, with only their rejected clips
    fetchAll(() => state.client.from("observations").select("*, species(italian_name,english_name,german_name), clips!inner(*)")
      .neq("status", "rejected").eq("clips.review", "wrong").order("day", { ascending: false }).order("id")),
  ]);
  return { rejected, partial };
}

function trashCardHtml(observation, whole) {
  const facts = observationFacts(observation);
  // the whole page is the bin: "scartata" would repeat it; only the observations kept with some clips out say so
  const label = whole ? "" : `${facts.clips.length} ${facts.clips.length === 1 ? "clip scartata" : "clip scartate"}`;
  return `
    <article class="observation trash status-rejected" data-id="${observation.id}">
      ${speciesHeaderHtml(observation, label, "trash")}
      ${observationMeta(observation, facts, whole ? "" : "<span>il resto dell'osservazione resta</span>")}
      <div class="actions">
        <span class="spacer"></span>
        <button type="button" class="round delete" data-delete title="Elimina per sempre: audio, spettrogrammi e righe spariscono da Supabase"
          aria-label="Elimina per sempre">${ICON_TRASH}</button>
        ${whole ? `<button type="button" class="round confirm" data-status="pending" title="Ripristina: torna da rivedere"
          aria-label="Ripristina">${ICON_UNDO}</button>` : ""}
      </div>
      ${clipsHtml(facts.clips, { canUnlink: false })}
    </article>`;
}

function trashSummary(observations, clips) {
  const parts = [];
  if (observations) parts.push(`<b>${observations}</b> ${observations === 1 ? "osservazione scartata" : "osservazioni scartate"}`);
  if (clips) parts.push(`<b>${clips}</b> ${clips === 1 ? "clip scartata" : "clip scartate"} in osservazioni tenute`);
  return `${parts.join(" e ")}.`;
}

async function renderTrash() {
  const token = ++paintToken;
  const { rejected, partial } = await fetchTrash();
  if (superseded(token)) return;
  state.trash = new Map([
    ...rejected.map((observation) => [observation.id, { whole: true, clips: observation.clips || [] }]),
    ...partial.map((observation) => [observation.id, { whole: false, clips: observation.clips || [] }]),
  ]);
  const clipCount = [...state.trash.values()].reduce((sum, entry) => sum + entry.clips.length, 0);
  content.innerHTML = state.trash.size
    ? `<div class="trash-head">
         <p>${trashSummary(rejected.length, partial.reduce((sum, o) => sum + o.clips.length, 0))}
           Eliminandole, audio e spettrogrammi spariscono da Supabase.</p>
         <button type="button" class="round delete" data-empty-trash title="Svuota il cestino: elimina per sempre ${clipCount} clip (chiede conferma)"
           aria-label="Svuota il cestino">${ICON_TRASH}</button>
       </div>
       ${rejected.map((observation) => trashCardHtml(observation, true)).join("")}
       ${partial.map((observation) => trashCardHtml(observation, false)).join("")}`
    : '<p class="empty">Il cestino è vuoto.</p>';
}

function chunks(items, size) {
  const result = [];
  for (let i = 0; i < items.length; i += size) result.push(items.slice(i, i + size));
  return result;
}

// What counts in the reports stays there. A row goes only with what you judged wrong (the Cestino
// holds only that, the bin of a clip says it): a clip of an observation on iNaturalist, and still
// right, loses only its files (they are on iNaturalist), its row stays, marked media_deleted_at.
// The database refuses to delete those rows anyway (the keep_*_history triggers).
function keepsItsRow(observation, clip) {
  return observation?.status === "uploaded" && clip.review !== "wrong";
}

// The files of these clips leave the bucket, from their paths (none when the site runs on local
// files: make web-dev). Files shared with a clip linked to another observation stay while that
// clip uses them.
async function removeFiles(clips) {
  const ids = clips.map((clip) => clip.id);
  // a few paths per request: a whole Cestino in one URL is too long for the server
  const sharing = [];
  for (const part of chunks([...new Set(clips.map((clip) => clip.media_path))], 50)) {
    const { data, error } = await state.client.from("clips").select("id,media_path,media_deleted_at").in("media_path", part);
    if (error) throw error;
    sharing.push(...data);
  }
  const stillUsed = new Set(sharing.filter((row) => !ids.includes(row.id) && !row.media_deleted_at).map((row) => row.media_path));
  const paths = config.mediaBaseUrl ? [] : clips.filter((clip) => !stillUsed.has(clip.media_path))
    .flatMap((clip) => [`${clip.media_path}.mp3`, `${clip.media_path}-spectrogram.jpg`, `inbox/${clip.id}`]);
  for (const part of chunks(paths, 100)) {
    const { error: removeError } = await state.client.storage.from(BUCKET).remove(part);
    if (removeError) throw removeError;
  }
}

// entries: [{ observationId, whole, clips }]; true once done. ask: false for the trash button
// of a single clip, which acts at once.
async function deleteForGood(entries, { ask = true } = {}) {
  const clips = entries.flatMap((entry) => entry.clips);
  const archived = new Set(entries.flatMap((entry) => entry.clips
    .filter((clip) => keepsItsRow(state.observations.get(entry.observationId), clip)).map((clip) => clip.id)));
  const wholeCount = entries.filter((entry) => entry.whole).length;
  const gone = clips.length - archived.size;
  const question = `Eliminare definitivamente ${gone} clip${wholeCount ? ` (${wholeCount} ${wholeCount === 1 ? "osservazione intera" : "osservazioni intere"})` : ""}?\n\n`
    + "Audio e spettrogrammi vengono cancellati da Supabase e non si possono recuperare dal sito. I WAV sul PC restano."
    + (archived.size ? `\n\nDi ${archived.size} clip già su iNaturalist si tolgono solo i file: restano nei report.` : "");
  if (!clips.length || (ask && !window.confirm(question))) return false;
  let deleted = false;

  setStatus("Elimino…");
  try {
    const ids = clips.map((clip) => clip.id);
    const removed = ids.filter((id) => !archived.has(id));
    // 1. first the list `sync` reads: if anything below fails, they are not uploaded again
    for (const part of chunks(removed, 200)) {
      const { error } = await state.client.from("deleted_clips")
        .upsert(part.map((id) => ({ id })), { onConflict: "id", ignoreDuplicates: true });
      if (error) throw error;
    }
    // 2. files in the bucket
    await removeFiles(clips);
    // 3. rows: clips (those on iNaturalist only marked), then whole observations and kept ones
    // left without clips
    for (const part of chunks(removed, 50)) {
      const { error } = await state.client.from("clips").delete().in("id", part);
      if (error) throw error;
    }
    if (archived.size) {
      const now = new Date().toISOString();
      for (const part of chunks([...archived], 50)) {
        const { error } = await state.client.from("clips").update({ media_deleted_at: now }).in("id", part);
        if (error) throw error;
      }
      clips.filter((clip) => archived.has(clip.id)).forEach((clip) => { clip.media_deleted_at = now; });
    }
    const observationIds = entries.filter((entry) => entry.whole).map((entry) => entry.observationId);
    const partialIds = entries.filter((entry) => !entry.whole).map((entry) => entry.observationId);
    if (partialIds.length) {
      const { data, error } = await state.client.from("clips").select("observation_id").in("observation_id", partialIds);
      if (error) throw error;
      const stillWithClips = new Set(data.map((row) => row.observation_id));
      observationIds.push(...partialIds.filter((id) => !stillWithClips.has(id)));
    }
    for (const part of chunks(observationIds, 100)) {
      // one on iNaturalist stays even with all its clips discarded (without clips it counts nowhere)
      const { error } = await state.client.from("observations").delete().in("id", part).neq("status", "uploaded");
      if (error) throw error;
    }
    setStatus([removed.length ? `Eliminate ${removed.length} clip.` : "",
      archived.size ? `Audio tolto da Supabase per ${archived.size} clip su iNaturalist: restano nei report.` : ""].join(" ").trim());
    deleted = true;
  } catch (error) {
    setStatus(`Errore durante l'eliminazione: ${errorReason(error)}`, true);
  }
  await refreshCounts();
  if (state.view === "trash") await renderTrash();
  else if (!deleted) await render(); // stopped halfway: the list as it is now on Supabase
  return deleted;
}

content.addEventListener("click", (event) => {
  if (!event.target.closest("[data-empty-trash]")) return;
  const entries = [...state.trash.entries()].map(([observationId, entry]) => ({ observationId, ...entry }));
  deleteForGood(entries);
});

// ---------------------------------------------------------------- iNaturalist
// Everything runs in the browser: the iNaturalist API accepts calls from any site, the token is
// the personal one from inaturalist.org/users/api_token (24 hours), Supabase keeps track of what
// is already online (observations.inat_observation_id, clips.inat_sound_id, status "uploaded").

const INAT_API = "https://api.inaturalist.org/v1";
const INAT_TOKEN_KEY = "inatToken";
const INAT_LOGIN_KEY = "inatLogin";
const INAT_GEOPRIVACY_KEY = "inatGeoprivacy";
const INAT_MAX_SOUNDS = 5;
const taxonIds = new Map();

function storageGet(key) {
  try {
    return localStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

function storageSet(key, value) {
  try {
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
  } catch {
    // private window: nothing is remembered
  }
}

function tokenExpiry(token) {
  try {
    const payload = JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
    return payload.exp ? new Date(payload.exp * 1000) : null;
  } catch {
    return null;
  }
}

function inatToken() {
  const token = storageGet(INAT_TOKEN_KEY);
  const expiry = tokenExpiry(token);
  if (token && expiry && expiry <= new Date()) {
    storageSet(INAT_TOKEN_KEY, "");
    return "";
  }
  return token;
}

async function renderInatPanel() {
  const token = inatToken();
  const expiry = tokenExpiry(token);
  const login = storageGet(INAT_LOGIN_KEY);
  const until = expiry ? ` fino alle ${expiry.toLocaleTimeString("it-IT", { hour: "2-digit", minute: "2-digit" })}` : "";
  $("#inat-state").textContent = token
    ? `collegato${login ? ` come ${login}` : ""}${until}`
    : "non collegato";
  $("#inat-token-form").classList.toggle("hidden", Boolean(token));
  $("#inat-token-hint").classList.toggle("hidden", Boolean(token));
  $("#inat-state").classList.toggle("error", !token);
  $("#inat-geoprivacy").value = storageGet(INAT_GEOPRIVACY_KEY);
  const { count } = await state.client.from("observations").select("id", { count: "exact", head: true }).eq("status", "confirmed");
  const button = $("#inat-upload-all");
  button.textContent = `Carica le confermate (${count || 0})`;
  button.disabled = !token || !count;
}

async function inatRequest(path, options = {}) {
  const response = await fetch(`${INAT_API}${path}`, {
    ...options,
    headers: { Accept: "application/json", Authorization: `Bearer ${inatToken()}`, ...(options.headers || {}) },
  });
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!response.ok) {
    if (response.status === 401) {
      storageSet(INAT_TOKEN_KEY, "");
      renderInatPanel();
      throw new Error("token scaduto o non valido: ricollegati dal pannello iNat");
    }
    // its own trouble (busy, down): nothing to fix here, only to wait
    if (response.status === 408 || response.status === 429 || response.status >= 500) {
      throw new Error("non risponde, riprova fra un minuto");
    }
    const detail = data?.error?.original?.error || data?.error?.original?.errors?.[0] || data?.error || text.slice(0, 160);
    throw new Error(`rifiuta l'invio (${response.status}): ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  return data;
}

async function resolveTaxonId(scientificName) {
  const name = scientificName.trim();
  if (taxonIds.has(name)) return taxonIds.get(name);
  const response = await fetch(`${INAT_API}/taxa?q=${encodeURIComponent(name)}&rank=species,subspecies,genus&per_page=30`);
  // busy (429) or down: say so, not "species not found"
  if (!response.ok) throw new Error(`errore ${response.status} cercando "${name}", riprova tra poco`);
  const data = await response.json();
  // Exact name, or a name iNaturalist lists as a synonym (Corvus monedula -> Coloeus monedula).
  // Never "the first result": for Pica pica it is a Brazilian woodpecker ("pica-pau").
  const wanted = name.toLowerCase();
  const results = (data.results || []).filter((item) => item.is_active !== false);
  const taxon = results.find((item) => item.name.toLowerCase() === wanted)
    || results.find((item) => String(item.matched_term || "").toLowerCase() === wanted);
  if (!taxon) throw new Error(`specie "${name}" non trovata su iNaturalist`);
  taxonIds.set(name, taxon.id);
  return taxon.id;
}

// the trimmed part of a clip as a 16-bit mono WAV, built in the browser from its MP3
// a clip's MP3 as mono samples at 48 kHz (from the browser cache once it has been played)
async function decodeMono(clip) {
  const { response } = await clipAudio(clip);
  const decoded = await new OfflineAudioContext(1, 1, 48000).decodeAudioData(await response.arrayBuffer());
  return { samples: decoded.getChannelData(0), rate: decoded.sampleRate };
}

// 16-bit mono WAV
function wavBlob(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset, value) => [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let index = 0; index < samples.length; index += 1) {
    view.setInt16(44 + index * 2, Math.max(-1, Math.min(1, samples[index])) * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

// the trimmed part of a clip as a WAV, built in the browser from its MP3
async function trimmedWav(clip, start, end) {
  const { samples, rate } = await decodeMono(clip);
  return wavBlob(samples.subarray(Math.floor(start * rate), Math.min(samples.length, Math.ceil(end * rate))), rate);
}

function localDateTime(iso) {
  // "YYYY-MM-DD HH:MM:SS" in local time, like the CSV the importer used to send
  const date = new Date(iso);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} `
    + `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

// observation: a row with species and clips (OBSERVATION_SELECT); updated in place
async function uploadObservationToInat(observation, onProgress = () => {}) {
  if (!inatToken()) throw new Error("collega iNaturalist dal pannello iNat");
  const name = observation.corrected_scientific_name || observation.scientific_name;
  const facts = observationFacts(observation);
  const clips = (observation.clips || [])
    .filter((clip) => clip.review !== "wrong" && !clip.media_deleted_at)
    // the clips you placed here by hand first (your choice), then BirdNET's best
    .sort((a, b) => (Boolean(b.manual) - Boolean(a.manual)) || (b.confidence - a.confidence))
    .slice(0, INAT_MAX_SOUNDS);
  if (!clips.length) throw new Error("nessuna clip da caricare (sono tutte scartate)");

  if (!observation.inat_observation_id) {
    onProgress(`creo l'osservazione di ${name}`);
    const taxonId = await resolveTaxonId(name);
    const fields = {
      taxon_id: taxonId,
      species_guess: name,
      observed_on_string: localDateTime(facts.firstHeard),
      place_guess: facts.place,
      // BirdNET's score is about the species it heard: none for a corrected one
      description: facts.byHandOnly || name !== observation.scientific_name ? "" : `BirdNET confidence ${facts.maxConfidence.toFixed(3)}`,
      tag_list: "audio,birdnet",
    };
    if (facts.latitude != null && facts.longitude != null) {
      fields.latitude = facts.latitude;
      fields.longitude = facts.longitude;
    }
    const geoprivacy = storageGet(INAT_GEOPRIVACY_KEY);
    if (geoprivacy) fields.geoprivacy = geoprivacy;
    const created = await inatRequest("/observations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ observation: fields }),
    });
    const record = Array.isArray(created) ? created[0] : created?.results?.[0] || created;
    if (!record?.id) throw new Error("nessun id per l'osservazione, riprova");
    // saved at once: if the sounds fail, the next attempt reuses this observation
    const { error } = await state.client.from("observations")
      .update({ inat_observation_id: record.id, inat_uuid: record.uuid || null })
      .eq("id", observation.id);
    if (error) throw error;
    observation.inat_observation_id = record.id;
    observation.inat_uuid = record.uuid || null;
  }

  for (const [index, clip] of clips.entries()) {
    if (clip.inat_sound_id != null) continue; // already online
    onProgress(`${name}: suono ${index + 1} di ${clips.length}`);
    const form = new FormData();
    form.append("observation_sound[observation_id]", String(observation.inat_observation_id));
    if (isTrimmed(clip)) {
      // only the part kept on the site
      const wav = await trimmedWav(clip, Number(clip.trim_start_s), Number(clip.trim_end_s));
      form.append("file", wav, clip.id);
    } else {
      const { response, extension } = await clipAudio(clip);
      form.append("file", await response.blob(), clip.id.replace(/\.wav$/i, extension));
    }
    const sound = await inatRequest("/observation_sounds", { method: "POST", body: form });
    const soundId = Array.isArray(sound) ? sound[0]?.id : sound?.id;
    const { error } = await state.client.from("clips").update({ inat_sound_id: soundId || 0 }).eq("id", clip.id);
    if (error) throw error;
    clip.inat_sound_id = soundId || 0;
  }

  const { error } = await state.client.from("observations")
    .update({ status: "uploaded", reviewed_at: new Date().toISOString(), uploaded_at: new Date().toISOString() })
    .eq("id", observation.id);
  if (error) throw error;
  observation.status = "uploaded";
  try {
    await releaseFiles(observation);
    return true;
  } catch (releaseError) {
    console.warn("File non tolti da Supabase dopo il caricamento:", releaseError);
    return false; // the PC's uploader removes them within the hour
  }
}

// On iNaturalist now: the files of its clips leave Supabase at once, also those of the clips beyond
// the INAT_MAX_SOUNDS sent (the observation is there). The rows stay, marked media_deleted_at, and
// keep counting in the reports. Discarded clips keep their files for the Cestino.
async function releaseFiles(observation) {
  const kept = (observation.clips || []).filter((clip) => clip.review !== "wrong" && !clip.media_deleted_at);
  if (!kept.length) return;
  await removeFiles(kept);
  const now = new Date().toISOString();
  const { error } = await state.client.from("clips").update({ media_deleted_at: now }).in("id", kept.map((clip) => clip.id));
  if (error) throw error;
  kept.forEach((clip) => { clip.media_deleted_at = now; });
}

const UPLOADED_MESSAGE = "audio e spettrogrammi tolti da Supabase, le righe restano nei report";
const UPLOADED_LATER = "i file li toglie da Supabase il PC entro un'ora";

$("#inat-toggle").addEventListener("click", () => {
  const panel = $("#inat-panel");
  panel.classList.toggle("hidden");
  $("#inat-toggle").setAttribute("aria-expanded", String(!panel.classList.contains("hidden")));
  if (!panel.classList.contains("hidden")) {
    renderInatPanel().catch((error) => setStatus(`Errore: ${errorReason(error)}`, true));
  }
});

$("#inat-geoprivacy").addEventListener("change", (event) => storageSet(INAT_GEOPRIVACY_KEY, event.target.value));

$("#inat-token-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  let token = $("#inat-token").value.trim();
  try {
    token = JSON.parse(token).api_token || token; // the page shows {"api_token":"..."}
  } catch {
    // pasted the bare token
  }
  if (!token) return;
  setStatus("Controllo il token…");
  let response;
  try {
    response = await fetch(`${INAT_API}/users/me`, { headers: { Authorization: `Bearer ${token}` } });
  } catch {
    setStatus("iNaturalist non risponde (sei offline?): riprova tra poco.", true);
    return;
  }
  if (!response.ok) {
    setStatus(response.status === 401 ? "Token non valido: copialo di nuovo dalla pagina del token."
      : `iNaturalist ${response.status}: riprova tra poco.`, true);
    return;
  }
  const me = await response.json();
  storageSet(INAT_TOKEN_KEY, token);
  storageSet(INAT_LOGIN_KEY, me.results?.[0]?.login || "");
  $("#inat-token").value = "";
  setStatus("iNaturalist collegato.");
  renderInatPanel();
});

$("#inat-upload-all").addEventListener("click", async () => {
  const button = $("#inat-upload-all");
  const log = $("#inat-log");
  button.disabled = true;
  log.innerHTML = "";
  try {
    const { data, error } = await state.client.from("observations").select(OBSERVATION_SELECT)
      .eq("status", "confirmed").order("day").limit(200);
    if (error) throw error;
    let done = 0, later = 0;
    for (const [index, observation] of data.entries()) {
      const label = `${observation.species?.italian_name || observation.scientific_name}, ${formatDay(observation.day)}`;
      try {
        if (!(await uploadObservationToInat(observation, (step) => setStatus(`iNaturalist ${index + 1}/${data.length}: ${step}…`)))) later += 1;
        done += 1;
        log.insertAdjacentHTML("beforeend", `<li>✓ <a href="https://www.inaturalist.org/observations/${Number(observation.inat_observation_id)}"
          target="_blank" rel="noopener">${escapeHtml(label)}</a></li>`);
      } catch (uploadError) {
        log.insertAdjacentHTML("beforeend", `<li class="error">✗ ${escapeHtml(label)}: ${escapeHtml(uploadError.message)}</li>`);
        if (/token/.test(uploadError.message)) break; // no point going on without a valid token
      }
    }
    setStatus(`iNaturalist: caricate ${done} di ${data.length}${done ? `; ${later ? UPLOADED_LATER : UPLOADED_MESSAGE}` : ""}.`, done < data.length);
  } catch (error) {
    setStatus(`iNaturalist: ${errorReason(error)}`, true);
  }
  try {
    await refreshCounts();
    await renderInatPanel();
  } catch {
    button.disabled = false; // connection gone at the end: the button stays usable for another try
  }
  if (state.view !== "report" && state.view !== "trash") renderObservations().catch(() => {});
});

// ---------------------------------------------------------------- report

// every row of a query: Supabase returns at most 1000 at a time, and a year of clips is many more
async function fetchAll(makeQuery, pageSize = 1000) {
  const rows = [];
  for (let from = 0; ; from += pageSize) {
    const { data, error } = await makeQuery().range(from, from + pageSize - 1);
    if (error) throw error;
    rows.push(...data);
    if (data.length < pageSize) return rows;
  }
}

// Species by month, on what is on iNaturalist (what you are sure of), over the whole history (all
// years together): how many times a day each species is identified, i.e. its uploaded observations
// in that month divided by the month's days with uploads. A species heard every day still shows
// whether it is once or ten times a day.
const MONTH_LETTERS = ["G", "F", "M", "A", "M", "G", "L", "A", "S", "O", "N", "D"];
const monthNameFormat = new Intl.DateTimeFormat("it-IT", { month: "long" });
const MONTH_NAMES = MONTH_LETTERS.map((_, month) => monthNameFormat.format(new Date(2026, month, 1)));

function perDay(value) {
  return value >= 10 ? String(Math.round(value)) : value.toFixed(1);
}

function seasonHtml(uploaded) {
  const days = Array.from({ length: 12 }, () => new Set()); // days with uploads, per month
  const bySpecies = new Map();
  let firstDay = "";
  for (const row of uploaded) {
    const month = Number(row.day.slice(5, 7)) - 1;
    days[month].add(row.day);
    if (!firstDay || row.day < firstDay) firstDay = row.day;
    const entry = bySpecies.get(row.scientific_name) || { row, counts: Array(12).fill(0), total: 0 };
    entry.counts[month] += 1;
    entry.total += 1;
    bySpecies.set(row.scientific_name, entry);
  }
  if (!bySpecies.size) return '<p class="empty">Ancora nessuna osservazione caricata.</p>';
  const species = [...bySpecies.values()].sort((a, b) => b.total - a.total);
  const top = Math.max(...species.flatMap(({ counts }) => counts.map((count, month) => count / (days[month].size || 1))));
  const head = MONTH_LETTERS.map((letter, month) => `<th title="${MONTH_NAMES[month]}: ${days[month].size} ${days[month].size === 1 ? "giorno" : "giorni"} con osservazioni caricate">
    ${letter}<small>${days[month].size || ""}</small></th>`).join("");
  const body = species.map(({ row, counts }) => {
    const name = row.italian_name || row.scientific_name;
    const cells = counts.map((count, month) => {
      const total = days[month].size;
      if (!total) return `<td class="none" title="${MONTH_NAMES[month]}: nessuna osservazione caricata">·</td>`;
      if (!count) return `<td title="${escapeHtml(name)}, ${MONTH_NAMES[month]}: mai"></td>`;
      const rate = count / total;
      return `<td class="${rate / top >= 0.5 ? "strong" : ""}" style="--share:${Math.round(15 + (rate / top) * 85)}%"
        title="${escapeHtml(name)}, ${MONTH_NAMES[month]}: ${count} in ${total} ${total === 1 ? "giorno" : "giorni"}">${perDay(rate)}</td>`;
    }).join("");
    return `<tr><th scope="row"><button type="button" class="species-link" data-species="${escapeHtml(row.scientific_name)}"
      data-from="${firstDay}" title="Vedi le sue osservazioni">${escapeHtml(name)}</button></th>${cells}</tr>`;
  }).join("");
  return `<div class="table-scroll"><table class="season-table">
      <thead><tr><th>Specie <small>giorni →</small></th>${head}</tr></thead>
      <tbody>${body}</tbody>
    </table></div>`;
}

// beside a species name in the report: its scientific name when the shown name is another one
// (a genus like Turdus has only that), and an optional remark
function speciesNote(row, remark = "") {
  const latin = row.italian_name && row.italian_name !== row.scientific_name ? `<i>${escapeHtml(row.scientific_name)}</i>` : "";
  const parts = [latin, remark].filter(Boolean);
  return parts.length ? ` <small>${parts.join(" · ")}</small>` : "";
}

// The species table sorts by any column: tap a header, tap it again to reverse. The choice is
// remembered on this device; ties keep the most frequent first.
const SPECIES_COLUMNS = {
  name: { label: "Specie", first: "asc", value: (row) => (row.italian_name || row.scientific_name).toLocaleLowerCase("it") },
  observations: { label: "Oss.", title: "Osservazioni", first: "desc", value: (row) => row.observations },
  days: { label: "Giorni", first: "desc", value: (row) => row.days },
  best: { label: "Conf.", title: "Confidenza massima di BirdNET", first: "desc", value: (row) => row.best || 0 },
  last: { label: "Ultima", title: "Ultima volta sentita", first: "desc", value: (row) => row.last_heard || "" },
};
const SPECIES_SORT_KEY = "speciesSort";
const speciesTable = { rows: [], rowHtml: () => "" }; // the report on screen, to sort it again

function speciesSort() {
  try {
    const saved = JSON.parse(localStorage.getItem(SPECIES_SORT_KEY) || "null");
    if (saved && SPECIES_COLUMNS[saved.key] && ["asc", "desc"].includes(saved.dir)) return saved;
  } catch {
    // unreadable or blocked storage: the default
  }
  return { key: "days", dir: "desc" };
}

function sortedSpecies(rows) {
  const { key, dir } = speciesSort();
  const value = SPECIES_COLUMNS[key].value;
  const sign = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = value(a), y = value(b);
    const order = typeof x === "string" ? x.localeCompare(y, "it") : x - y;
    return sign * order || b.days - a.days || b.observations - a.observations;
  });
}

function speciesHeadHtml() {
  const { key: sortedBy, dir } = speciesSort();
  return Object.entries(SPECIES_COLUMNS).map(([key, column]) => `
    <th aria-sort="${key === sortedBy ? (dir === "asc" ? "ascending" : "descending") : "none"}"><button type="button" class="sort"
      data-sort="${key}"${column.title ? ` title="${column.title}"` : ""}>${column.label}</button></th>`).join("");
}

function sortSpeciesTable(key) {
  const current = speciesSort();
  const dir = current.key === key ? (current.dir === "asc" ? "desc" : "asc") : SPECIES_COLUMNS[key].first;
  try {
    localStorage.setItem(SPECIES_SORT_KEY, JSON.stringify({ key, dir }));
  } catch {
    // not remembered: it still sorts now
  }
  const table = content.querySelector(".species-table");
  if (!table) return;
  table.querySelector("thead tr").innerHTML = speciesHeadHtml();
  table.querySelector("tbody").innerHTML = sortedSpecies(speciesTable.rows).map(speciesTable.rowHtml).join("");
}

// the local day, like observations.day (the PC's date): not toISOString's UTC day, which until
// 01:00 (02:00 in summer) is still yesterday
function isoDaysAgo(days) {
  const date = new Date();
  date.setDate(date.getDate() - days);
  return localDay(date);
}

// One thing in one place: the period's numbers, when the birds were heard, the species (NEW the
// first time ever), and, folded on top, what is on iNaturalist with its species by month. Every
// count is of observations (visits), the unit you review; clips and reviewing stay in their tabs.
async function renderReport(days = Number(storageGet("reportDays")) || 7) {
  const token = ++paintToken;
  const from = isoDaysAgo(days - 1);
  // a species name opens its observations of exactly this period
  const speciesLink = (row) => `<button type="button" class="species-link" data-species="${escapeHtml(row.scientific_name)}"
    data-from="${from}" title="Vedi le osservazioni di questo periodo">${escapeHtml(row.italian_name || row.scientific_name)}</button>`;
  // the rows stay when the files leave Storage after iNaturalist: a year back is all there
  const [rows, inatHistory] = await Promise.all([
    fetchAll(() => state.client.from("daily_summary").select("*").gte("day", from).neq("status", "rejected")
      .order("observation_id")),
    // the seasons need every month, whatever period is chosen
    fetchAll(() => state.client.from("daily_summary").select("observation_id, day, scientific_name, italian_name")
      .eq("status", "uploaded").order("observation_id")),
  ]);
  if (superseded(token)) return;
  const longer = [30, 90, 365].find((n) => n > days); // an empty period: one tap to a longer one
  const openInat = state.openInatList;
  state.openInatList = false;
  // what is on iNaturalist (its audio lives there now): counted here, shown by the iNaturalist widget
  const uploaded = rows.filter((row) => row.status === "uploaded");

  const bySpecies = new Map();
  const hours = Array.from({ length: 24 }, () => 0);
  for (const row of rows) {
    // one row per observation (a visit): a species can have several in a day
    const entry = bySpecies.get(row.scientific_name) || { ...row, dayset: new Set(), observations: 0, seconds: 0, best: 0 };
    entry.dayset.add(row.day);
    entry.days = entry.dayset.size;
    entry.observations += 1;
    entry.seconds += Number(row.seconds);
    entry.best = Math.max(entry.best, Number(row.max_confidence));
    if (row.last_heard && (!entry.last_heard || row.last_heard > entry.last_heard)) entry.last_heard = row.last_heard;
    bySpecies.set(row.scientific_name, entry);
    if (row.first_heard) hours[new Date(row.first_heard).getHours()] += 1;
  }
  const speciesRows = [...bySpecies.values()];
  const maxHour = Math.max(1, ...hours);
  const totalSeconds = speciesRows.reduce((sum, row) => sum + row.seconds, 0);
  // under half a minute "0 min" would look like no audio at all, beside its observations
  const audioTile = totalSeconds && totalSeconds < 30 ? [Math.round(totalSeconds), "s di audio"] : [Math.round(totalSeconds / 60), "min di audio"];
  // NEW: heard for the first time ever in this period; meaningless when the period reaches back
  // to the first day of listening (then every species would be new)
  const firstEver = firstListeningDay();
  const firstSeen = (row) => state.species.get(row.scientific_name)?.first_seen_date || "";
  const isNew = (row) => firstEver && from > firstEver && firstSeen(row) >= from;
  reportShown = { rows, from };
  speciesTable.rows = speciesRows;
  speciesTable.rowHtml = (row) => `
            <tr>
              <td>${speciesLink(row)}${isNew(row) ? newBadge(firstSeen(row)) : ""}${speciesNote(row)}</td>
              <td>${row.observations}</td><td>${row.days}</td>
              <td class="${row.best ? `conf-${confidenceClass(row.best)}` : ""}">${row.best ? row.best.toFixed(2) : "—"}</td>
              <td>${row.last_heard ? shortDateFormat.format(new Date(row.last_heard)) : ""}</td>
            </tr>`;

  content.innerHTML = `
    <div class="report-head">
      <div class="segmented" role="group" aria-label="Periodo">
        ${[7, 30, 90, 365].map((n) => `<button type="button" data-days="${n}" class="${n === days ? "on" : ""}" aria-pressed="${n === days}">${n === 365 ? "1 anno" : `${n} giorni`}</button>`).join("")}
      </div>
      ${rows.length ? `<button type="button" class="icon-button report-export" data-export
        title="Scarica le ${rows.length} osservazioni del periodo (CSV, per Excel o LibreOffice)" aria-label="Scarica le osservazioni del periodo">${ICON_DOWNLOAD}</button>` : ""}
    </div>
    <details class="inat-uploads"${openInat ? " open" : ""}>
      <summary>Su iNaturalist <b>${uploaded.length}</b> <small>caricate in questo periodo</small></summary>
      ${inatWidgetHtml(from)}
      <h3>Specie per mese <small>identificazioni caricate al giorno, da sempre</small></h3>
      ${seasonHtml(inatHistory)}
    </details>
    <div class="report-grid">
      <section>
        <div class="tiles">
          <div class="tile"><b>${speciesRows.length}</b><span>specie</span></div>
          <div class="tile"><b>${rows.length}</b><span>osservazioni</span></div>
          <div class="tile"><b>${audioTile[0]}</b><span>${audioTile[1]}</span></div>
        </div>
        <h3>Osservazioni per ora</h3>
        <div class="hours">${hours.map((count, hour) => `
          <div class="hour" title="${hour}:00 · ${count} ${count === 1 ? "osservazione" : "osservazioni"}">
            <span class="bar"${count ? ` data-count="${count}"` : ""} style="height:${Math.round((count / maxHour) * 100)}%"></span>
            <span class="label">${hour}</span>
          </div>`).join("")}</div>
      </section>
      <section>
        ${speciesRows.length ? `<div class="table-scroll"><table class="report-table species-table">
          <thead><tr>${speciesHeadHtml()}</tr></thead>
          <tbody>${sortedSpecies(speciesRows).map(speciesTable.rowHtml).join("")}</tbody>
        </table></div>` : `<p class="empty">Nessuna specie in questo periodo.${longer ? ` <button type="button"
          class="species-link" data-days="${longer}">Guarda ${longer === 365 ? "l'ultimo anno" : `gli ultimi ${longer} giorni`}</button>` : ""}</p>`}
      </section>
    </div>`;
  startInatWidget();
}

// The observations on iNaturalist, with the widget of andreaadelfio.github.io (inat-widget, loaded
// in index.html): every observation from the start of the period, the latest first; two rows
// of six, the widget's "+" shows more. It asks
// iNaturalist only when the box is opened (lazy, the default)
function inatWidgetHtml(from) {
  const user = config.inatUser || storageGet(INAT_LOGIN_KEY);
  if (!user) return '<p class="empty">Per vederle qui collega iNaturalist (iNat in alto).</p>';
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  return `<div class="inat-widget" data-inat-widget data-inat-source="${escapeHtml(user)}" data-inat-source-type="user"
    data-inat-date-from="${from}" data-inat-order-by="observed_on"
    data-inat-order="desc" data-inat-limit="30" data-inat-tile-size="xs" data-inat-cols-mode="fixed"
    data-inat-cols="6" data-inat-rows-mode="fixed" data-inat-rows="2" data-inat-show-stats="true"
    data-inat-theme="${dark ? "transparent-dark" : "transparent-light"}"></div>`;
}

// the report is drawn after the page loaded: the widget starts on its new box here
function startInatWidget() {
  const box = content.querySelector("[data-inat-widget]");
  if (!box) return;
  if (window.InatWidget) {
    new window.InatWidget(box);
    return;
  }
  // its script did not load (offline, blocked): the same observations, one tap away
  const url = `https://www.inaturalist.org/observations?user_id=${encodeURIComponent(box.dataset.inatSource)}`
    + `&d1=${encodeURIComponent(box.dataset.inatDateFrom)}`;
  box.innerHTML = `<p class="empty">Il riquadro di iNaturalist non si è caricato:
    <a href="${escapeHtml(url)}" target="_blank" rel="noopener">le tue osservazioni del periodo su iNaturalist</a>.</p>`;
}

// "Scarica": the observations the report counts, with where they were heard and their link on
// iNaturalist (read now: one query, only when asked)
let reportShown = null;
async function exportReport(button) {
  const { rows, from } = reportShown;
  button.classList.add("working");
  try {
    const observations = await fetchAll(() => state.client.from("observations")
      .select("id, inat_observation_id, clips(place_name, latitude, longitude)").gte("day", from).neq("status", "rejected")
      .order("id"));
    const details = new Map(observations.map((row) => [row.id, {
      ...(row.clips.find((clip) => clip.place_name || clip.latitude != null) || {}), inat_observation_id: row.inat_observation_id }]));
    const url = URL.createObjectURL(new Blob([observationsCsv(rows, details)], { type: "text/csv;charset=utf-8" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: `uccelli-${from}-${localDay(new Date())}.csv` });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    setStatus(`Scaricate ${rows.length} ${rows.length === 1 ? "osservazione" : "osservazioni"}.`);
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  } finally {
    button.classList.remove("working");
  }
}

content.addEventListener("click", (event) => {
  const exportButton = event.target.closest("[data-export]");
  if (exportButton) {
    exportReport(exportButton);
    return;
  }
  const speciesButton = event.target.closest("[data-species]");
  if (speciesButton) {
    showSpeciesObservations(speciesButton.dataset.species, speciesButton.dataset.from);
    return;
  }
  const sortButton = event.target.closest("[data-sort]");
  if (sortButton) {
    sortSpeciesTable(sortButton.dataset.sort);
    return;
  }
  const button = event.target.closest("[data-days]");
  if (!button) return;
  storageSet("reportDays", button.dataset.days);
  renderReport(Number(button.dataset.days)).catch((error) => setStatus(`Errore: ${errorReason(error)}`, true));
});

function showSpeciesObservations(scientificName, fromDay) {
  // all of them, as the report counts them: no status, no likely/unsure left on from before
  $("#filter-status").value = "";
  $("#filter-confidence").value = "";
  $("#filter-species").value = scientificName;
  $("#filter-from").value = fromDay;
  $("#filter-to").value = localDay(new Date());
  $("#more-filters").open = true;
  state.view = "observations";
  window.scrollTo(0, 0);
  render();
}

// ---------------------------------------------------------------- navigation

// the current page stays (dimmed) until the new one is ready: no blank flashes
const LIST_STATUS_KEY = "listStatus";
let renderToken = 0;
async function render() {
  const token = ++renderToken;
  // another list: what was picked is not there any more (and only Osservazioni has the selection)
  if (state.view === "observations") clearPicked();
  else setSelecting(false);
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.view === state.view);
    if (tab.dataset.view === state.view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  $("#filters").classList.toggle("hidden", state.view !== "observations");
  storageSet(LIST_STATUS_KEY, $("#filter-status").value); // the list opens again as you left it
  showFilterState();
  content.classList.add("busy");
  const slow = setTimeout(() => setStatus("Carico…"), 400);
  try {
    if (state.view !== "observations") $("#more").classList.add("hidden");
    if (state.view === "report") await renderReport();
    else if (state.view === "trash") await renderTrash();
    else await renderObservations();
    if (token === renderToken) content.dataset.view = state.view;
    if ($("#status-line").textContent === "Carico…") setStatus("");
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
    // nothing shown yet, or the page of another tab under this one (offline, a tap on Report): said
    // in the page, with Riprova. The same tab keeps what it showed
    if (token === renderToken && (content.querySelector(".loading") || content.dataset.view !== state.view)) {
      content.innerHTML = loadErrorHtml(error);
    }
  } finally {
    clearTimeout(slow);
    if (token === renderToken) content.classList.remove("busy");
  }
}

// each view opens again where you left it (the top the first time); the active tab redraws in place
const scrollByView = {};
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", async () => {
  if (state.view === tab.dataset.view) return render();
  scrollByView[state.view] = window.scrollY;
  state.view = tab.dataset.view;
  await render();
  window.scrollTo({ top: scrollByView[state.view] || 0 });
}));

// status: one tap on its pill; species and dates: typed, applied after a short pause
function showFilterState() {
  const status = $("#filter-status").value;
  document.querySelectorAll("[data-filter-status]").forEach((pill) => {
    pill.classList.toggle("on", pill.dataset.filterStatus === status);
    pill.setAttribute("aria-pressed", String(pill.dataset.filterStatus === status));
  });
  const confidence = $("#filter-confidence").value;
  document.querySelectorAll("[data-filter-confidence]").forEach((pill) => {
    pill.classList.toggle("on", pill.dataset.filterConfidence === confidence);
    pill.setAttribute("aria-pressed", String(pill.dataset.filterConfidence === confidence));
  });
  const narrowed = Boolean($("#filter-species").value.trim() || $("#filter-from").value || $("#filter-to").value);
  $("#filters-active").classList.toggle("hidden", !narrowed);
  $("#filters-clear").classList.toggle("hidden", !narrowed);
}

document.querySelectorAll("[data-filter-status]").forEach((pill) => pill.addEventListener("click", () => {
  $("#filter-status").value = pill.dataset.filterStatus;
  render();
}));

// likely / unsure: a second tap on the active one shows both again
document.querySelectorAll("[data-filter-confidence]").forEach((pill) => pill.addEventListener("click", () => {
  const value = pill.dataset.filterConfidence;
  $("#filter-confidence").value = $("#filter-confidence").value === value ? "" : value;
  render();
}));

let filterTimer = null;
document.querySelectorAll("#more-filters input").forEach((input) => input.addEventListener("input", () => {
  showFilterState();
  clearTimeout(filterTimer);
  filterTimer = setTimeout(render, 300);
}));

$("#filters-clear").addEventListener("click", () => {
  for (const id of ["#filter-species", "#filter-from", "#filter-to"]) $(id).value = "";
  render();
});

$("#more").addEventListener("click", loadMore);

// the icon pulses until the page is drawn again
$("#refresh").addEventListener("click", async () => {
  const button = $("#refresh");
  if (!state.client) return window.location.reload(); // opened offline: start again
  if (button.classList.contains("working")) return;
  button.classList.add("working");
  try {
    await Promise.all([loadSpecies(), loadSharedSettings()]);
    await refreshCounts();
    await render();
  } catch (error) {
    setStatus(`Errore: ${errorReason(error)}`, true);
  } finally {
    button.classList.remove("working");
  }
});

// ---------------------------------------------------------------- the PC

// uploader.py writes the PC's state every 10 minutes (health.pc_status): two missed ones, and the PC
// is off or its uploader does not run
const PC_STALE_MS = 25 * 60 * 1000;
const PC_LOOKS = { ok: "in ascolto", problem: "da controllare", unknown: "nessuna notizia" };
let pcStatus = null;

// "alle 09:04", "ieri alle 09:04", "dom 23 nov alle 09:04"
function momentLabel(iso) {
  const ago = daysAgo(localDay(iso));
  const hour = `alle ${hourFormat.format(new Date(iso))}`;
  return ago === 0 ? hour : ago === 1 ? `ieri ${hour}` : `${formatDay(localDay(iso))} ${hour}`;
}

// problems by kind (health.find_problems): "stale" is said here, on the live's line, with its day
function pcLook(status) {
  if (Date.now() - new Date(status.at) > PC_STALE_MS) return "unknown";
  return Object.keys(status.problems || {}).length ? "problem" : "ok";
}

function pcPanelHtml(status) {
  const look = pcLook(status);
  const { stale, ...problems } = status.problems || {};
  const level = status.level > 0 ? `livello ${Math.round(20 * Math.log10(status.level))} dB` : "";
  const where = [placeLabel(status.place), status.device ? `microfono ${status.device}` : "", level].filter(Boolean);
  const heard = !status.heard_at ? "Il live non ha ancora analizzato audio"
    : stale ? `Il live non analizza audio ${momentLabel(status.heard_at).replace(/^alle/, "dalle").replace(/^(?!dalle)/, "da ")}`
      : `Ultimo audio analizzato ${momentLabel(status.heard_at)}`;
  const pending = status.pending == null ? "" : status.pending ? `${status.pending} clip in attesa` : "nessuna clip in attesa";
  const sent = status.sent_at ? `ultima mandata ${momentLabel(status.sent_at)}` : "";
  const others = Object.values(problems);
  return `<h2>PC <span class="pc-state ${look}">${PC_LOOKS[look]}</span></h2>
    ${look === "unknown" ? `<p>Ultime notizie ${momentLabel(status.at)}: il PC è spento, o il servizio di invio non gira.</p>` : ""}
    <p${stale ? ' class="pc-problem"' : ""}>${escapeHtml([heard, ...where].join(" · "))}</p>
    <p>Invio a Supabase: ${escapeHtml([pending, sent].filter(Boolean).join(" · ") || "nessuna notizia")}</p>
    ${others.length ? `<ul class="pc-problems">${others.map((problem) => `<li>${escapeHtml(problem)}</li>`).join("")}</ul>` : ""}
    ${look === "unknown" ? "" : `<p class="hint">Aggiornato ${momentLabel(status.at)}: il PC lo scrive ogni 10 minuti.</p>`}`;
}

// the button's dot says it at a glance; the panel says what and since when
function showPc(status) {
  if (!status?.at) return; // an uploader older than this site: nothing to show
  pcStatus = status;
  const look = pcLook(status);
  const button = $("#pc-toggle");
  button.classList.remove("hidden");
  button.dataset.pc = look;
  button.title = `PC: ${PC_LOOKS[look]}`;
  button.setAttribute("aria-label", `Stato del PC: ${PC_LOOKS[look]}`);
  if (!$("#pc-panel").classList.contains("hidden")) $("#pc-panel").innerHTML = pcPanelHtml(status);
}

$("#pc-toggle").addEventListener("click", async () => {
  const panel = $("#pc-panel");
  panel.classList.toggle("hidden");
  $("#pc-toggle").setAttribute("aria-expanded", String(!panel.classList.contains("hidden")));
  if (panel.classList.contains("hidden")) return;
  panel.innerHTML = pcPanelHtml(pcStatus);
  // the latest: what the button showed may be from when the page opened
  const { data, error } = await state.client.from("shared_settings").select("value").eq("key", "pc_status").maybeSingle();
  if (!error && data) showPc(data.value);
});

// Back to the site (the app on the phone, a tab) after a while: what the PC heard meanwhile.
// The numbers always; the page only near its top and with nothing in progress (a selection, a
// clip being linked, a field being typed in, a clip playing), so nothing is taken from under you.
const STALE_AFTER_MS = 10 * 60 * 1000;
let hiddenSince = null;
document.addEventListener("visibilitychange", async () => {
  if (document.hidden) {
    hiddenSince = Date.now();
    return;
  }
  const away = hiddenSince === null ? 0 : Date.now() - hiddenSince;
  hiddenSince = null;
  if (away < STALE_AFTER_MS || !state.client) return;
  try {
    await Promise.all([refreshCounts(), loadSharedSettings()]);
    const busy = state.selection.on || state.linking || document.activeElement?.matches("input, textarea, select")
      || [...content.querySelectorAll("audio")].some((audio) => !audio.paused);
    if (!busy && window.scrollY < 400) await render();
  } catch {
    // offline on return: the page stays as it was, ↻ tries again
  }
});

// a phone: scrolling down, the title row of the bar slides away (the tabs stay, see styles.css);
// scrolling up brings it back
let lastScroll = 0;
window.addEventListener("scroll", () => {
  const y = window.scrollY;
  if (Math.abs(y - lastScroll) < 12) return;
  $(".top-bar").classList.toggle("compact", y > lastScroll && y > 160 && !$("#volume-panel").classList.contains("open"));
  lastScroll = y;
}, { passive: true });

// species and dates open on wide screens, folded away on the phone
$("#more-filters").open = window.matchMedia("(min-width: 721px)").matches;
$("#filter-status").value = storageGet(LIST_STATUS_KEY);

// the first load failed (no network, Supabase down): said in the page, with a way to try again
function errorReason(error) {
  if (/abort|timeout|timed out/i.test(`${error.name} ${error.message}`)) return "il servizio ci mette troppo a rispondere, riprova fra un minuto";
  return /failed to fetch|network|load failed/i.test(error.message) ? "nessuna connessione, o il servizio non risponde" : error.message;
}

function loadErrorHtml(error) {
  const reason = errorReason(error);
  return `<p class="empty">Non riesco a caricare i dati: ${escapeHtml(reason)}.
    <button type="button" class="species-link" data-retry>Riprova</button></p>`;
}

content.addEventListener("click", (event) => {
  if (!event.target.closest("[data-retry]")) return;
  content.innerHTML = '<p class="empty loading">Carico…</p>';
  start();
});

// The first page of the list is asked together with the species, the settings and the counts (one
// round of network, not three); renderObservations takes it once.
let firstPage = null;

async function start() {
  // only an unfiltered list: the species filter needs the species, the confidence filter the shared threshold
  if (state.view === "observations" && !$("#filter-confidence").value && !$("#filter-species").value.trim()) {
    state.offset = 0;
    firstPage = fetchObservations();
    firstPage.catch(() => {}); // said by render(), when it takes it
  }
  const [species, settings, counts] = await Promise.allSettled([loadSpecies(), loadSharedSettings(), refreshCounts()]);
  const failed = [species, settings, counts].find((result) => result.status === "rejected");
  if (failed) setStatus(`Errore: ${errorReason(failed.reason)}`, true);
  // without the species the list still opens, with the scientific names; nothing at all: the error page
  if (species.status === "rejected" && !firstPage) {
    content.innerHTML = loadErrorHtml(species.reason);
    return;
  }
  render();
}

if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("./service-worker.js", { scope: "./" }).catch((error) => {
    console.warn("Service worker non registrato", error);
  });
}

// Registra (registra.js): also offline, where it records and analyses; saving needs Supabase
setupRecorder({
  client: () => state.client,
  nameOf: (scientific, english) => state.species.get(scientific)?.italian_name || english || scientific,
  say: setStatus,
  confidenceClass,
});

// opened offline (the app on the phone): the page comes from its cache, Supabase's library from
// the internet does not. Said, and the page reloads by itself when the connection is back.
if (!window.supabase) {
  content.innerHTML = `<p class="empty">Nessuna connessione: non riesco a raggiungere Supabase.
    <button type="button" class="species-link" data-reload>Riprova</button></p>`;
  content.addEventListener("click", (event) => {
    if (event.target.closest("[data-reload]")) window.location.reload();
  });
  window.addEventListener("online", () => window.location.reload(), { once: true });
} else if (!(state.client = createClient())) {
  setStatus("Configurazione mancante: compila assets/config.js (URL e chiave publishable di Supabase).", true);
  content.innerHTML = '<p class="empty">Configurazione mancante: compila assets/config.js.</p>';
} else {
  start();
}
