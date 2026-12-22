// Shared shapes for the browser harness fixtures.
//
// Every import from the app is `import type`. That is not a style preference:
// a value import would pull `src/main.ts` into this module's graph, and the
// production-safety check in `dev/prod-safety.test.mjs` would then be asserting
// something much harder to reason about. A type-only import is erased by the
// compiler, so these modules have no runtime edge to the app at all.
import type {
  AssessResponse,
  BookDetails,
  EpubStats,
  KeyStatusesResult,
  LibraryEntry,
  ProgressEvent,
  StatsSummary,
} from "../../src/main.ts";

export type {
  AssessResponse, BookDetails, EpubStats, KeyStatusesResult, LibraryEntry,
  ProgressEvent, StatsSummary,
};

/** What a fixture set answers for one Tauri command.
 *
 *  Either a value, or a function of the invoke arguments for the handful of
 *  commands whose answer depends on which book was asked about. */
export type CommandAnswer =
  | unknown
  | ((args: Record<string, unknown>) => unknown);

/** One named world the harness can be switched into.
 *
 *  `flags` is deliberately partial. A scenario names only the flags it cares
 *  about and everything else falls through to `null`, which is what the real
 *  `ui_flag_get` returns for a flag never written. Requiring all thirty per
 *  scenario would rot on the first flag anyone adds. */
export interface Scenario {
  name: string;
  description: string;
  flags?: Record<string, boolean>;
  prefs?: Record<string, number>;
  commands: Record<string, CommandAnswer>;
  /** Which batch station this scenario BOOTS at, as an index into
   *  `BATCH_STAGES`; omitted means no batch is in flight.
   *
   *  Declared here rather than pushed in afterwards because it is boot state:
   *  a scenario that restores a live batch (`get_active_batch_job`) has a row
   *  at the provider from its first frame, and the box that reports that row is
   *  filled by a POLL. Left unset, the poll answers "no batch" and the run's
   *  only status surface stays blank until something moves it. */
  batchStage?: number;
}
