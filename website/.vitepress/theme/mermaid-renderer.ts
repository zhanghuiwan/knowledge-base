// Serialize Mermaid rendering across the article and the live preview.
let enginePromise: Promise<any> | undefined
let queue = Promise.resolve()
let nextId = 0

function getEngine() {
  if (!enginePromise) {
    enginePromise = import('mermaid').then(({ default: engine }) => {
      engine.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: 'default',
        htmlLabels: false,
        suppressErrorRendering: true
      })
      return engine
    }).catch(error => {
      enginePromise = undefined
      throw error
    })
  }
  return enginePromise
}

export function renderMermaid(root: Element) {
  const nodes = Array.from(root.querySelectorAll<HTMLElement>('pre.mermaid:not([data-mermaid-state])'))
  if (!nodes.length) return Promise.resolve()
  for (const node of nodes) node.dataset.mermaidState = 'queued'
  const task = async () => {
    for (const node of nodes) {
      if (!node.isConnected) continue
      const source = node.textContent || ''
      try {
        const engine = await getEngine()
        if (!node.isConnected) continue
        const { svg } = await engine.render('kb-mermaid-' + (++nextId), source)
        if (!node.isConnected) continue
        node.innerHTML = svg
        node.dataset.mermaidState = 'done'
      } catch {
        // Preserve the original Mermaid text if a single chart fails.
        node.textContent = source
        node.dataset.mermaidState = 'error'
      }
    }
  }
  queue = queue.then(task, task)
  return queue
}
