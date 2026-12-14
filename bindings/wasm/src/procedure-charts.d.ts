import type { N4aOpenOptions, N4aSource, N4aWriteOptions, N4aWriteResult } from './n4a.js';

/** Dense raw rows by sample ID; `X` is row-major binary64 (non-finite values included). */
export interface ProcedureChartSource {
  sampleIds: string[];
  X: Float64Array;
  cols: number;
  /** Named Methods procedure operands keyed by the ports declared in the recipe. */
  roles?: {
    targets?: { sampleIds: string[]; matrix: { data: Float64Array; rows: number; cols: number } };
    paired?: Record<string, { sampleIds: string[]; values: BigInt64Array }>;
    references?: Record<string, { sampleIds: string[]; matrix: { data: Float64Array; rows: number; cols: number } }>;
    referenceProcedures?: string[];
  };
  /** One finite binary64 coordinate per column when a procedure binds `axis`. */
  axis?: Float64Array;
}

/**
 * A procedure-only chart recipe. Pass the DSL and envelope as their exact JSON text to keep
 * the canonical typing of recipe numbers: a JavaScript object re-serializes `0.0` as `0`,
 * which is another recipe identity (the outputs are unchanged).
 */
export interface ProcedureChartRecipe {
  dsl: string | Record<string, unknown>;
  trainingEnvelope: string | Record<string, unknown>;
  trainingSampleIds: string[];
  packageId: string;
  /** DAG-ML's role input envelopes and ordered sample IDs by port requirement key. */
  procedureReferences?: string | Record<string, unknown>;
}

export interface ProcedureChartOptions {
  /** A loaded DAG-ML WASM module; defaults to `loadDagMlWasm()`. */
  dagMl?: unknown;
  /** A loaded `@nirs4all/methods` module; defaults to `loadMethodsWasm()`. */
  methods?: unknown;
  /** The Core `n4m-procedure-chart` adapter module; defaults to `./methods/n4m_procedure_chart`. */
  chartAdapter?: unknown;
  /**
   * SHA-256 of the n4m.wasm bytes the Methods module instantiated. Required with `methods`;
   * in Node, Core hashes the n4m.wasm it resolves itself.
   */
  methodsWasmSha256?: string;
}

export interface ProcedureResultsOptions {
  /** A loaded DAG-ML WASM module; defaults to `loadDagMlWasm()`. */
  dagMl?: unknown;
  /**
   * The DAG-ML module declaring `PROCEDURE_RESULTS_CONTENT_TYPES`, the `.n4a` content types of
   * the archive members; defaults to `dag-ml-wasm/procedure-results`. Core has no copy of them.
   */
  procedureResults?: unknown;
}

export interface ProcedureChartRuntime {
  abi: string;
  version: string;
  revision: string;
  wasm_sha256: string;
  controller_version: string;
}

export interface ProcedureChartRun {
  /** Exact DAG-ML results-only record text (validated). */
  recordJson: string;
  /** Exact DAG-ML fit-free package text (validated against the record). */
  packageJson: string;
  record: Record<string, unknown>;
  package: Record<string, unknown>;
  dslJson: string;
  controllerManifestsJson: string;
  trainingEnvelopeJson: string;
  trainingSampleIdsJson: string;
  procedureReferencesJson?: string;
  runtime: ProcedureChartRuntime;
  calls: Array<{ phase: 'REFIT' | 'PREDICT'; node_id: string; sample_ids: string[]; procedures: string[] }>;
}

export interface ProcedureChartInput {
  id: string;
  /** The raw input's `sha256.raw.v1` owner identity. */
  identity: { owner: string; schema: string; schema_version: number; fingerprint_profile: 'sha256.raw.v1'; fingerprint: string };
}

export interface ProcedureChartResults {
  recordJson: string;
  dslJson: string;
  controllerManifestsJson: string;
  trainingEnvelopeJson: string;
  trainingSampleIdsJson: string;
  inputs: ProcedureChartInput[];
}

/** Run a procedure-only chart recipe once (DAG-ML initial full refit, no splitter) on raw rows. */
export declare function runProcedureCharts(recipe: {operation:Record<string,unknown>},
  source: import("./browser-native-pipeline.js").ProcedureMatrix,
  options: ProcedureChartOptions & {methodsWasmSha256:string;runId?:string}): Promise<ProcedureChartRun & {effectiveInput:string}>;
export declare function runProcedureCharts(recipe: ProcedureChartRecipe, source: ProcedureChartSource,
  options?: ProcedureChartOptions): Promise<ProcedureChartRun>;

/** Self-referenced PREDICT replay of a fit-free procedure-only package on a new cohort. */
export declare function replayProcedureCharts(packageJson: string, cohort: string | Record<string, unknown>,
  source: ProcedureChartSource, options?: ProcedureChartOptions & { runId?: string }):
  Promise<{ replayOutcome: Record<string, unknown>; calls: ProcedureChartRun['calls'] }>;

/** DAG-ML validation of a stored record alone, against its package, or against a reproduction. */
export declare function validateProcedureChartRecord(recordJson: string,
  options?: { packageJson?: string | null; reproductionJson?: string | null; dagMl?: unknown }): Promise<void>;

/** Seal a results-only `.n4a`: the exact record, its recipe and references to its raw inputs. */
export declare function sealProcedureChartResults(run: ProcedureChartRun, inputs: { inputs: ProcedureChartInput[] },
  options?: N4aWriteOptions & ProcedureResultsOptions): Promise<N4aWriteResult>;

/**
 * Read a results-only `.n4a` by its DAG-ML content types; DAG-ML validates the record alone.
 * Readable is not executable: only a cold re-fit establishes the recipe.
 */
export declare function openProcedureChartResults(bytes: N4aSource,
  options?: N4aOpenOptions & ProcedureResultsOptions): Promise<ProcedureChartResults>;

/** Cold re-fit of a sealed results-only `.n4a` on its stored raw input, validated as a reproduction. */
export declare function reproduceProcedureChartResults(bytes: N4aSource, source: ProcedureChartSource,
  options?: ProcedureChartOptions & N4aOpenOptions & ProcedureResultsOptions):
  Promise<{ archived: ProcedureChartResults; fresh: ProcedureChartRun }>;
