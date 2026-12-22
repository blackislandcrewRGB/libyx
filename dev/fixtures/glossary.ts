// Glossary fixture — long enough that the peek modal and the editor scroll.
//
// `get_glossary` returns a JSON *string*, not an object: the frontend parses it
// (`main.ts:17888`, `compareLoadGlossary`). So the export here is the document,
// and `index.ts` stringifies it at the command boundary — keeping the shape
// readable in this file and correct at the wire.

/** One terminology entry, as `renderGlossaryTermsSection` reads it
 *  (`main.ts:17914`): `term`, `description`, optional `suggested_translation`. */
export interface GlossaryTerm {
  term: string;
  description: string;
  suggested_translation?: string;
}

const NAMES = [
  "Ingrid Halvorsen", "Kaptein Munthe", "Fridtjof", "Sigrid",
  "Anders Bjerke", "Doktor Lindstrøm", "Gamle Nils", "Marta",
  "Overstyrmann Rask", "Elisabet", "Jonas Vik", "Fru Dahl",
  "Lars-Erik", "Tordis", "Havfruen", "Bergljot",
  "Styrmann Holt", "Katrine", "Onkel Sverre", "Vesle-Per",
  "Astrid Moen", "Presten Aall", "Ola Tveit", "Randi",
  "Skipper Falk", "Hedvig", "Trygve", "Nordlyset",
];

/** 34 terms. The peek modal's list is capped by the viewport, so this is past
 *  the point where it must scroll on any window a person actually uses. */
const TERMS: GlossaryTerm[] = [
  { term: "isbre", description: "Glacier; the standing feature, not drift ice.", suggested_translation: "glaciär" },
  { term: "råk", description: "A lead of open water in the pack ice.", suggested_translation: "råk" },
  { term: "skute", description: "The ship, familiar register — never 'vessel'.", suggested_translation: "skuta" },
  { term: "kvitøy", description: "Place name; leave untranslated.", },
  { term: "fangstmann", description: "Overwintering trapper-hunter.", suggested_translation: "fångstman" },
  { term: "hytta", description: "The wintering hut. Definite form throughout.", suggested_translation: "stugan" },
  { term: "polarnatt", description: "The dark season.", suggested_translation: "polarnatt" },
  { term: "kompanjong", description: "Business partner, slightly archaic.", suggested_translation: "kompanjon" },
  { term: "spekk", description: "Blubber, as trade goods.", suggested_translation: "späck" },
  { term: "bre­sprekk", description: "Crevasse.", suggested_translation: "glaciärspricka" },
  { term: "kokk", description: "Ship's cook; a rank, capitalised in address.", suggested_translation: "kock" },
  { term: "skøyte", description: "A small decked working boat.", suggested_translation: "skötbåt" },
  { term: "vinterlaget", description: "The wintering party as a body.", suggested_translation: "vinterlaget" },
  { term: "kaia", description: "The quay at Tromsø.", suggested_translation: "kajen" },
  { term: "dagbok", description: "The expedition journal — always singular.", suggested_translation: "dagbok" },
  { term: "fjæra", description: "The tidal foreshore.", suggested_translation: "strandkanten" },
  { term: "nordvestkuling", description: "A named wind, roughly force 7.", suggested_translation: "nordvästkuling" },
  { term: "provianten", description: "The stores, collectively.", suggested_translation: "provianten" },
  { term: "sledehund", description: "Sledge dog.", suggested_translation: "slädhund" },
  { term: "primus", description: "Trade name, kept as-is.", },
  { term: "havari", description: "Structural damage to the ship.", suggested_translation: "haveri" },
  { term: "loggboka", description: "The navigational log, distinct from dagbok.", suggested_translation: "loggboken" },
  { term: "styrhuset", description: "Wheelhouse.", suggested_translation: "styrhytten" },
  { term: "vaktskiftet", description: "Change of watch.", suggested_translation: "vaktombytet" },
  { term: "brenselet", description: "Fuel, as a countable ration.", suggested_translation: "bränslet" },
  { term: "skarven", description: "Cormorant; also a nickname for Nils.", suggested_translation: "skarven" },
  { term: "kobbe", description: "Seal, the hunted animal.", suggested_translation: "säl" },
  { term: "tåkeluren", description: "Foghorn.", suggested_translation: "mistluren" },
  { term: "landkjenning", description: "First sight of land after a crossing.", suggested_translation: "landkänning" },
  { term: "vinterhavna", description: "The sheltered anchorage they winter in.", suggested_translation: "vinterhamnen" },
  { term: "kaffekjelen", description: "The coffee pot — a recurring object.", suggested_translation: "kaffepannan" },
  { term: "beksøm", description: "Tarred stitching on boots.", suggested_translation: "becksöm" },
  { term: "middagshøyde", description: "Noon solar altitude, a navigation term.", suggested_translation: "middagshöjd" },
  { term: "hjemreisen", description: "The return voyage; capitalised in the last chapter.", suggested_translation: "hemresan" },
];

/** Two entries whose key is ALSO given a target form in another section, with
 *  a different answer each time (D-719): `skute` as a term against `skute` as a
 *  recurring phrase, and `hytta` as a name rendering against a term. This is
 *  the shape measured in 6 of the reference library's 86 glossaries, and the
 *  only way to reach the editor's clash marks from the harness. */
const CLASHING_IDIOMS = [
  { phrase: "skute", suggested_translation: "fartyget", frequency: "frequent",
    context: "Said of their own boat, half affectionately." },
  { phrase: "tvers gjennom natta", suggested_translation: "tvärs genom natten",
    frequency: "occasional", context: "Used at every crossing." },
];
const CLASHING_NAME_RENDERINGS = [
  { source: "hytta", target_rendering: "hyddan" },
  { source: "Tromsø", target_rendering: "Tromsø" },
];

/** The document `get_glossary` hands over as a JSON string. Keys match what
 *  `renderGlossaryTermsSection` and the voice section read. */
export const glossaryDoc: Record<string, unknown> = {
  names: NAMES,
  terms: TERMS,
  idiomatic_phrases: CLASHING_IDIOMS,
  name_renderings: CLASHING_NAME_RENDERINGS,
  voice_style: {
    tone: "Dry, understated; the disasters are reported in the same register as the weather.",
    register: "Plain but educated — a literate man writing for his own record.",
    narrator_pov: "First person, past tense, retrospective.",
    humor_type: "Occasional gallows humour, never signposted.",
    sentence_rhythm: "Long compound sentences broken by very short ones at the turns.",
    pacing: "Slow through the winter chapters, abrupt at the crossings.",
    signature_devices: "Weather as a chapter opening; lists of provisions used as punctuation.",
    period_markers: "1890s Norwegian maritime idiom; keep the archaism, drop the spelling.",
  },
  name_policy: "target_form",
  source_language: "Norwegian",
  target_language: "Swedish",
};

export const emptyGlossaryDoc: Record<string, unknown> = {
  names: [],
  terms: [],
  voice_style: {},
};
