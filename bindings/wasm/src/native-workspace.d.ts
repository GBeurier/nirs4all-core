export interface NativeWorkspaceOptions {
  cli?: string;
  /** Defaults to true. Read-only catalog access still allows explicit exports and prediction. */
  readOnly?: boolean;
  expectedRevision?: number;
  methodsLibrary?: string;
}

export interface NativeWorkspaceResponse {
  schema: 'nirs4all.native-workspace.v1';
  workspace_id: string;
  project_id: string;
  revision: number;
  result: unknown;
  /** Original response, including exact integer fingerprints. */
  toNativeJSON(): string;
}

export interface NativeWorkspaceCapabilities {
  schema: 'nirs4all.native-workspace-capabilities.v1';
  request_schema: NativeWorkspaceResponse['schema'];
  operations: Record<string, { read_only: boolean }>;
}

/** Node only. Pass trusted operation JSON text to preserve numeric parameter types. */
export function nativeWorkspace(path: string, operation: string | { name: string; [field: string]: unknown },
  options?: NativeWorkspaceOptions): Promise<NativeWorkspaceResponse>;
export function nativeWorkspaceCapabilities(options?: { cli?: string }): Promise<NativeWorkspaceCapabilities>;
