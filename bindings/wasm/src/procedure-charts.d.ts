import type { N4aOpenOptions, N4aSource, N4aWriteOptions, N4aWriteResult } from './n4a.js';

/** Provisional `.n4a` content types; DAG-ML registers none for these members yet. */
export declare const PROCEDURE_CHART_CONTENT_TYPES: Readonly<{
  record: Readonly<{ id: 'dagml.initial_refit_procedure_record'; version: 1 }>;
  dsl: Readonly<{ id: 'dagml.pipeline_dsl'; version: 1 }>;
  controllers: Readonly<{ id: 'dagml.controller_manifests'; version: 1 }>;
  envelope: Readonly<{ id: 'dagml.external_data_plan_envelope'; version: 1 }>;
  trainingSampleIds: Readonly<{ id: 'dagml.training_sample_ids'; version: 1 }>;
}>;

/** Dense raw rows by sample ID; `X` is row-major binary64 (non-finite values included). */
export interface ProcedureChartSource {
  sampleIds: string[];
  X: Float64Array;
  cols: number;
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
}

export interface ProcedureChartOptions {
  /** A loaded DAG-ML WASM module; defaults to `loadDagMlWasm()`. */
  dagMl?: unknown;
  /** A loaded `@nirs4all/methods` module; defaults to `loadMethodsWasm()`. */
  methods?: unknown;
  /** The DAG-ML `n4m-procedure-chart` adapter module; defaults to `dag-ml-wasm/n4m-procedure-chart`. */
  chartAdapter?: unknown;
  /**
   * SHA-256 of the n4m.wasm bytes the Methods module instantiated. Required with `methods`;
   * in Node, Core hashes the n4m.wasm it resolves itself.
   */
  methodsWasmSha256?: string;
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
  options?: N4aWriteOptions & { dagMl?: unknown }): Promise<N4aWriteResult>;

/** Read a results-only `.n4a`; DAG-ML validates the record alone. */
export declare function openProcedureChartResults(bytes: N4aSource,
  options?: N4aOpenOptions & { dagMl?: unknown }): Promise<ProcedureChartResults>;

/** Cold re-fit of a sealed results-only `.n4a` on its stored raw input, validated as a reproduction. */
export declare function reproduceProcedureChartResults(bytes: N4aSource, source: ProcedureChartSource,
  options?: ProcedureChartOptions & N4aOpenOptions): Promise<{ archived: ProcedureChartResults; fresh: ProcedureChartRun }>;
