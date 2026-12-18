import { invoke } from './native-cli.js';

const schema = 'nirs4all.native-workspace.v1';

/** Ask the selected CLI directly, without opening a catalog or launching a worker. */
export async function nativeWorkspaceCapabilities(options = {}) {
  const view = JSON.parse(await invoke('workspace-capabilities', undefined, options));
  if (view.schema !== 'nirs4all.native-workspace-capabilities.v1' || view.request_schema !== schema) {
    throw new Error('Unsupported native workspace capabilities');
  }
  return view;
}

/** Submit an explicit local operation. Only trusted callers should select paths or execution. */
export async function nativeWorkspace(path, operation, options = {}) {
  const { readOnly = true, expectedRevision, methodsLibrary } = options;
  if (typeof path !== 'string' || !path || typeof readOnly !== 'boolean') {
    throw new TypeError('Expected a workspace path and a boolean readOnly option');
  }
  if (expectedRevision !== undefined && (!Number.isSafeInteger(expectedRevision) || expectedRevision < 0)) {
    throw new RangeError('Expected a nonnegative safe integer revision');
  }
  // Preserve the exact operation text for recipes with typed numbers or large seeds.
  const text = typeof operation === 'string' ? operation : JSON.stringify(operation);
  const fields = JSON.parse(text);
  if (!fields || typeof fields.name !== 'string') throw new TypeError('Expected a named workspace operation');
  const revision = expectedRevision === undefined ? '' : ',"expected_revision":' + expectedRevision;
  const request = `{"schema":"${schema}","read_only":${readOnly}${revision},"operation":${text}}`;
  const raw = await invoke('workspace', request, options, { workspace: path, methods_library: methodsLibrary });
  const result = JSON.parse(raw);
  if (result.schema !== schema) throw new Error('Unsupported native workspace schema');
  return { ...result, toNativeJSON: () => raw };
}
