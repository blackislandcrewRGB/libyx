// Browser harness — a fake `window.__TAURI_INTERNALS__`, for dev only.
//
// Why here and not a Vite alias or a wrapper module: the whole @tauri-apps
// surface — `invoke`, `Channel`, all four plugins, `path`, `app`, `event`, and
// `getCurrentWebview()` — bottoms out in five members of this one global
// (see docs/investigations/browser-harness.md §7). Installing it means the app
// runs completely unmodified and believes it is under Tauri. No alias, no
// wrapper, no rewritten call sites.
//
// This module is imported only from the guarded block in index.html, behind
// `import.meta.env.DEV && !("__TAURI_INTERNALS__" in window)` — both, so
// `npm run tauri dev` (where the real internals already exist) never reaches
// it. dev/prod-safety.test.mjs proves it is absent from a production build.
import {
  DEFAULT_SCENARIO,
  progressAt,
  scenarios,
  setBatchStage,
  type Scenario,
} from "./fixtures/index.ts";

type Callback = (raw: unknown) => void;

/** A channel the app opened and handed to `subscribe_progress`. `seq` is the
 *  message index Tauri's own Channel uses to preserve order — it rejects
 *  anything out of sequence, so the harness has to keep count too. */
interface LiveChannel {
  id: number;
  seq: number;
  jobId: string;
}

const callbacks = new Map<number, Callback>();
const liveChannels: LiveChannel[] = [];
let nextCallbackId = 1;

/** Flags written during this session, over the scenario's own map. */
let sessionFlags = new Map<string, boolean>();
let sessionPrefs = new Map<string, number>();
let scenario: Scenario = scenarios[DEFAULT_SCENARIO]!;

/** Commands already warned about, so an unknown command in a render loop does
 *  not fill the console with the same line. */
const warned = new Set<string>();

let timer: ReturnType<typeof setInterval> | null = null;

function resolveCommand(cmd: string, args: Record<string, unknown>): unknown {
  const answer = scenario.commands[cmd];
  if (typeof answer === "function") {
    return (answer as (a: Record<string, unknown>) => unknown)(args);
  }
  return answer;
}

async function invoke(cmd: string, args: Record<string, unknown> = {}): Promise<unknown> {
  // The two durable stores answer from session state first, then the
  // scenario's map, then null — which is what the real `ui_flag_get` returns
  // for a name never written. A scenario naming all thirty flags would rot on
  // the first flag anyone adds.
  if (cmd === "ui_flag_get") {
    const name = String(args.name ?? "");
    if (sessionFlags.has(name)) return sessionFlags.get(name)!;
    return scenario.flags?.[name] ?? null;
  }
  if (cmd === "ui_flag_set") {
    sessionFlags.set(String(args.name ?? ""), Boolean(args.value));
    return null;
  }
  if (cmd === "ui_pref_get_num") {
    const name = String(args.name ?? "");
    if (sessionPrefs.has(name)) return sessionPrefs.get(name)!;
    return scenario.prefs?.[name] ?? null;
  }
  if (cmd === "ui_pref_set_num") {
    sessionPrefs.set(String(args.name ?? ""), Number(args.value));
    return null;
  }

  // Keep the channel the app just built, so the emitter can feed it.
  if (cmd === "subscribe_progress") {
    const channel = args.channel as { id?: number } | undefined;
    if (typeof channel?.id === "number") {
      liveChannels.push({ id: channel.id, seq: 0, jobId: String(args.jobId ?? "") });
      console.info(`[harness] channel ${channel.id} open for job ${args.jobId}`);
    }
    return null;
  }

  if (cmd in scenario.commands) return resolveCommand(cmd, args);

  if (!warned.has(cmd)) {
    warned.add(cmd);
    console.warn(
      `[harness] no fixture for "${cmd}" — returning null. ` +
      `Add it to the "${scenario.name}" scenario in dev/fixtures/index.ts ` +
      `if this view needs it.`,
      args,
    );
  }
  return null;
}

/** Push one message into every open channel, in Tauri's own envelope. */
function pushToChannels(message: unknown): number {
  let sent = 0;
  for (const ch of liveChannels) {
    const cb = callbacks.get(ch.id);
    if (!cb) continue;
    cb({ index: ch.seq++, message });
    sent++;
  }
  if (sent === 0) {
    console.warn(
      "[harness] no channel is open — the app subscribes when a run starts. " +
      "Try __libyxHarness.use('running') and open the run view first.",
    );
  }
  return sent;
}

function stopTimer(): void {
  if (timer !== null) { clearInterval(timer); timer = null; }
}

// ── Install ────────────────────────────────────────────────────────────────

const internals = {
  metadata: {
    currentWebview: { label: "main" },
    currentWindow: { label: "main" },
  },
  invoke,
  convertFileSrc: (filePath: string) => filePath,
  transformCallback: (cb: Callback, once = false) => {
    const id = nextCallbackId++;
    callbacks.set(id, once
      ? (raw: unknown) => { callbacks.delete(id); cb(raw); }
      : cb);
    return id;
  },
  unregisterCallback: (id: number) => { callbacks.delete(id); },
};

(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = internals;

export { invoke, pushToChannels, stopTimer, liveChannels, callbacks, progressAt };
export function currentScenario(): Scenario { return scenario; }
export function setScenario(next: Scenario): void {
  scenario = next;
  sessionFlags = new Map();
  sessionPrefs = new Map();
  // How far the provider has got is per RUN, not per page: left set, the next
  // scenario's batch box opens partway through a run that has sent nothing.
  // Same reasoning as the two session maps above it — except that a scenario
  // may declare where its own restored batch starts, which is boot state and
  // not leakage.
  setBatchStage(next.batchStage ?? -1);
  warned.clear();
}
export function setTimer(t: ReturnType<typeof setInterval> | null): void { timer = t; }
