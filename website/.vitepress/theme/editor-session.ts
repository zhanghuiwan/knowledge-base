let editorSessionToken: string | null = null

export function getEditorSession() {
  return editorSessionToken
}

export function setEditorSession(token: string) {
  editorSessionToken = token
}

export function clearEditorSession() {
  editorSessionToken = null
}
