import type { NativePredictionRow, NativeResultReport } from './result-view.js';
export interface WorkspaceExperimentEvidence {
  readonly runId: string;
  readonly sdkRunId: string;
  readonly winnerVariantId: string;
  /** Digest of the retained experiment.json bytes. */
  readonly sha256: string;
  readonly modelRetained: boolean;
  readonly members: Readonly<Record<string, { readonly sha256: string; readonly byteLength: number }>>;
  /** Copy one retained experiment member while the snapshot is open. */
  read(name: string): Uint8Array;
}

export interface WorkspaceSnapshot {
  readonly validationLevel: 'hashed_sdk_snapshot_and_native_experiments';
  readonly sdkSchemaVersion: number;
  readonly closed: boolean;
  close(): void;
  runs(): Array<{ runId: string; sdkRunId: string; winnerVariantId: string; variantIds: string[] }>;
  /** Inspect a single native experiment without copying the database or executing a model. */
  resolve(runId: string): WorkspaceExperimentEvidence;
  compare(runId: string, query?: { variantId?: string; partition?: string }): NativeResultReport[];
  predictions(runId: string, query?: { variantId?: string; partition?: string; foldId?: string }): NativePredictionRow[];
  predictMethods(runId: string, data: unknown, options?: { methods?: unknown }): Promise<unknown>;
  export(): { indexBytes: Uint8Array; members: Record<string, Uint8Array> };
}
/** SQLite/Parquet bytes are hash checked; native experiments are semantically validated. */
export function openWorkspace(indexBytes: Uint8Array, members: Record<string, Uint8Array>): Promise<WorkspaceSnapshot>;
