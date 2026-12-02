<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { basicSetup } from 'codemirror'
import { markdown } from '@codemirror/lang-markdown'
import { EditorView } from 'codemirror'
import MarkdownIt from 'markdown-it'
import texmath from 'markdown-it-texmath'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { renderMermaid } from '../mermaid-renderer'
import DOMPurify from 'dompurify'
import { OWNER, REPOSITORY, BRANCH, articleSlug as slugFromPath, readArticle, verifyToken, saveArticleFile, GitHubError } from '../github-editor-api.mjs'
import {
  clearEditorSession,
  getEditorSession,
  setEditorSession
} from '../editor-session'

const { page } = useData()
const articleSlug = computed(() => slugFromPath(page.value.relativePath))
const isArticle = computed(() => Boolean(articleSlug.value))
const articlePath = computed(() => 'website/articles/' + articleSlug.value + '/index.md')
const githubEditUrl = computed(() =>
  'https://github.com/' + OWNER + '/' + REPOSITORY + '/edit/' + BRANCH + '/' + articlePath.value
)

const isOpen = ref(false)
const loading = ref(false)
const saving = ref(false)
const content = ref('')
const originalContent = ref('')
const fileSha = ref('')
const errorMessage = ref('')
const statusMessage = ref('')
const commitUrl = ref('')
const activeTab = ref<'source' | 'preview'>('source')
const isAuthenticated = ref(Boolean(getEditorSession()))
const authBusy = ref(false)
const showAuth = ref(false)
const tokenInput = ref<HTMLInputElement | null>(null)
let previewTimer: ReturnType<typeof setTimeout> | undefined
let previewGeneration = 0
const editorHost = ref<HTMLElement | null>(null)
const previewHost = ref<HTMLElement | null>(null)
let editorView: EditorView | null = null
type ScrollPane = 'source' | 'preview'
type PendingProgrammaticScroll = { expectedTop: number; timer: ReturnType<typeof setTimeout> }
const pendingProgrammaticScroll: Partial<Record<ScrollPane, PendingProgrammaticScroll>> = {}
const hydrated = ref(false)

const isDirty = computed(() => content.value !== originalContent.value)
const busy = computed(() => loading.value || saving.value || authBusy.value)

const markdownRenderer = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: false,
  typographer: false
})
markdownRenderer.use(texmath, { engine: katex, delimiters: 'dollars', katexOptions: { throwOnError: false, trust: false } })
const defaultFence = markdownRenderer.renderer.rules.fence
markdownRenderer.renderer.rules.fence = (tokens, index, options, env, self) => {
  const token = tokens[index]
  const sourceLine = token.map ? ' data-source-line="' + (token.map[0] + 1) + '"' : ''
  if (token.info.trim() === 'mermaid') {
    return '<pre class="mermaid"' + sourceLine + '>' + markdownRenderer.utils.escapeHtml(token.content) + '</pre>'
  }
  const html = defaultFence
    ? defaultFence(tokens, index, options, env, self)
    : self.renderToken(tokens, index, options)
  return sourceLine ? html.replace('<pre>', '<pre' + sourceLine + '>') : html
}

// Attach Markdown source line numbers to rendered block elements. This lets the
// editor and preview follow the same semantic position rather than matching
// their unrelated scroll-height percentages.
for (const rule of ['paragraph_open', 'heading_open', 'blockquote_open', 'bullet_list_open', 'ordered_list_open', 'list_item_open', 'table_open', 'thead_open', 'tbody_open', 'tr_open', 'hr']) {
  const originalRule = markdownRenderer.renderer.rules[rule]
  markdownRenderer.renderer.rules[rule] = (tokens, index, options, env, self) => {
    const token = tokens[index]
    if (token.map) token.attrSet('data-source-line', String(token.map[0] + 1))
    return originalRule
      ? originalRule(tokens, index, options, env, self)
      : self.renderToken(tokens, index, options)
  }
}

function stripFrontmatter(value: string) {
  return value.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '')
}

async function renderPreview() {
  if (!isOpen.value) return
  const generation = ++previewGeneration
  const previousScrollTop = previewHost.value?.scrollTop ?? 0
  try {
    previewHtml.value = DOMPurify.sanitize(markdownRenderer.render(stripFrontmatter(content.value)), {
      FORBID_TAGS: ['iframe', 'object', 'embed', 'form', 'style', 'foreignObject'],
      FORBID_ATTR: ['srcset'],
      ADD_TAGS: ['eq', 'eqn', 'section'],
      ADD_ATTR: ['data-source-line']
    })
  } catch {
    previewHtml.value = '<p>预览暂时无法渲染，Markdown 源码不受影响。</p>'
  }
  await nextTick()
  if (generation !== previewGeneration || !isOpen.value) return
  previewHost.value?.querySelectorAll('a[href]').forEach(link => {
    link.setAttribute('target', '_blank')
    link.setAttribute('rel', 'noopener noreferrer')
  })
  if (previewHost.value) {
    await renderMermaid(previewHost.value)
    const nextScrollTop = Math.min(previousScrollTop, previewHost.value.scrollHeight - previewHost.value.clientHeight)
    if (Math.abs(previewHost.value.scrollTop - nextScrollTop) > 1) {
      previewHost.value.scrollTop = nextScrollTop
      markProgrammaticScroll('preview', previewHost.value.scrollTop)
    }
  }
}
const previewHtml = ref('')

// Programmatic scrolling must not be mistaken for a new user scroll.
// Keep a pane-specific marker until its matching scroll event is received;
// a timeout is only a fallback for browsers that coalesce/no-op the event.
function clearProgrammaticScroll(pane?: ScrollPane) {
  const panes: ScrollPane[] = pane ? [pane] : ['source', 'preview']
  for (const key of panes) {
    const pending = pendingProgrammaticScroll[key]
    if (pending) clearTimeout(pending.timer)
    delete pendingProgrammaticScroll[key]
  }
}

function markProgrammaticScroll(pane: ScrollPane, expectedTop: number) {
  clearProgrammaticScroll(pane)
  const marker: PendingProgrammaticScroll = {
    expectedTop,
    timer: setTimeout(() => {
      if (pendingProgrammaticScroll[pane] === marker) delete pendingProgrammaticScroll[pane]
    }, 250)
  }
  pendingProgrammaticScroll[pane] = marker
}

function consumeProgrammaticScroll(pane: ScrollPane, element: HTMLElement) {
  const pending = pendingProgrammaticScroll[pane]
  if (!pending) return false
  const matchesExpectedPosition = Math.abs(element.scrollTop - pending.expectedTop) <= 1
  clearProgrammaticScroll(pane)
  return matchesExpectedPosition
}

function previewBlocks() {
  if (!previewHost.value) return []
  return Array.from(previewHost.value.querySelectorAll<HTMLElement>('[data-source-line]'))
    .map(element => ({ element, line: Number(element.dataset.sourceLine) }))
    .filter(item => Number.isFinite(item.line))
}

function syncPreviewFromSource() {
  if (!editorView || !previewHost.value) return
  if (consumeProgrammaticScroll('source', editorView.scrollDOM)) return
  const block = editorView.lineBlockAtHeight(editorView.scrollDOM.scrollTop)
  const line = editorView.state.doc.lineAt(block.from).number
  const blocks = previewBlocks()
  let target: HTMLElement | undefined
  for (const item of blocks) {
    if (item.line > line) break
    target = item.element
  }
  if (!target) return
  const top = target.getBoundingClientRect().top - previewHost.value.getBoundingClientRect().top + previewHost.value.scrollTop
  previewHost.value.scrollTop = Math.max(0, top - 12)
  markProgrammaticScroll('preview', previewHost.value.scrollTop)
}

function syncSourceFromPreview() {
  if (!editorView || !previewHost.value) return
  if (consumeProgrammaticScroll('preview', previewHost.value)) return
  const viewportTop = previewHost.value.getBoundingClientRect().top + 20
  const blocks = previewBlocks()
  let target = blocks[0]
  for (const item of blocks) {
    if (item.element.getBoundingClientRect().top > viewportTop) break
    target = item
  }
  if (!target) return
  const lineNumber = Math.min(Math.max(1, target.line), editorView.state.doc.lines)
  const position = editorView.state.doc.line(lineNumber).from
  editorView.dispatch({
    effects: EditorView.scrollIntoView(position, { y: 'start', yMargin: 12 })
  })
  markProgrammaticScroll('source', editorView.scrollDOM.scrollTop)
}

function attachScrollSync() {
  editorView?.scrollDOM.addEventListener('scroll', syncPreviewFromSource, { passive: true })
  previewHost.value?.addEventListener('scroll', syncSourceFromPreview, { passive: true })
}

function detachScrollSync() {
  editorView?.scrollDOM.removeEventListener('scroll', syncPreviewFromSource)
  previewHost.value?.removeEventListener('scroll', syncSourceFromPreview)
  clearProgrammaticScroll()
}

function destroyEditor() {
  detachScrollSync()
  editorView?.destroy()
  editorView = null
}

async function createEditor() {
  await nextTick()
  if (!editorHost.value) return
  destroyEditor()
  editorView = new EditorView({
    doc: content.value,
    extensions: [
      basicSetup,
      markdown(),
      EditorView.lineWrapping,
      EditorView.updateListener.of((update) => {
        if (update.docChanged) content.value = update.state.doc.toString()
      })
    ],
    parent: editorHost.value
  })
  attachScrollSync()
}

async function loadArticle() {
  if (!isArticle.value || busy.value) return
  const slug = articleSlug.value
  loading.value = true
  errorMessage.value = ''
  statusMessage.value = '正在从 GitHub 加载 Markdown…'
  commitUrl.value = ''
  fileSha.value = ''
  try {
    const data = await readArticle(slug, getEditorSession())
    if (!isOpen.value || slug !== articleSlug.value) return
    fileSha.value = data.sha
    originalContent.value = data.content
    content.value = data.content
    statusMessage.value = '已加载最新版本'
  } catch (error) {
    if (error instanceof GitHubError && error.status === 401) logout()
    errorMessage.value = error instanceof Error ? error.message : '文章加载失败。'
    statusMessage.value = ''
  } finally {
    loading.value = false
    if (isOpen.value && slug === articleSlug.value && fileSha.value) {
      await createEditor()
      await renderPreview()
    }
  }
}

function openEditor() {
  content.value = ''
  originalContent.value = ''
  fileSha.value = ''
  previewHtml.value = ''
  isAuthenticated.value = Boolean(getEditorSession())
  isOpen.value = true
  activeTab.value = 'source'
}

function closeEditor() {
  if (busy.value) return
  if (isDirty.value && !window.confirm('当前修改尚未保存，确定关闭编辑器吗？')) return
  isOpen.value = false
  showAuth.value = false
  errorMessage.value = ''
  statusMessage.value = ''
  destroyEditor()
}

async function openAuthorization() {
  showAuth.value = true
  await nextTick()
  tokenInput.value?.focus()
}

async function authorize() {
  if (busy.value || !tokenInput.value) return
  const token = tokenInput.value.value.trim()
  tokenInput.value.value = ''
  authBusy.value = true
  errorMessage.value = ''
  try {
    await verifyToken(token)
    setEditorSession(token)
    isAuthenticated.value = true
    showAuth.value = false
    statusMessage.value = '身份已验证。写入权限将在保存时由 GitHub 检查。'
  } catch (error) {
    clearEditorSession()
    isAuthenticated.value = false
    errorMessage.value = error instanceof Error ? error.message : '授权失败。'
  } finally {
    authBusy.value = false
  }
}

async function reloadArticle() {
  if (busy.value) return
  if (isDirty.value && !window.confirm('重新加载将丢弃当前未保存的修改，确定继续吗？')) return
  destroyEditor()
  await loadArticle()
}

async function saveArticle() {
  if (!isDirty.value || busy.value || !fileSha.value) return
  const token = getEditorSession()
  if (!token) {
    await openAuthorization()
    return
  }
  // Capture the exact submitted version, even if the user edits during the request.
  const submitted = content.value
  const slug = articleSlug.value
  saving.value = true
  errorMessage.value = ''
  statusMessage.value = '正在提交到 GitHub…'
  commitUrl.value = ''
  try {
    const data = await saveArticleFile(slug, submitted, fileSha.value, token)
    fileSha.value = data.sha
    originalContent.value = submitted
    commitUrl.value = data.commitUrl
    statusMessage.value = '已提交到 GitHub，网站将由 GitHub Actions 自动部署。'
  } catch (error) {
    if (error instanceof GitHubError && error.status === 401) logout()
    errorMessage.value = error instanceof Error ? error.message : '保存失败。'
    statusMessage.value = ''
  } finally {
    saving.value = false
  }
}

function downloadMarkdown() {
  const blob = new Blob([content.value], { type: 'text/markdown;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = articleSlug.value + '.md'
  anchor.click()
  URL.revokeObjectURL(url)
}

function logout() {
  clearEditorSession()
  isAuthenticated.value = false
  showAuth.value = false
  statusMessage.value = '已退出网页编辑授权。'
}

function handleKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && isOpen.value) closeEditor()
}

watch(isOpen, async (open) => {
  if (open) await loadArticle()
  else destroyEditor()
})
watch(content, () => {
  clearTimeout(previewTimer)
  previewTimer = setTimeout(() => { void renderPreview() }, 220)
})
function beforeUnload(event: BeforeUnloadEvent) {
  if (!isOpen.value || (!isDirty.value && !saving.value)) return
  event.preventDefault()
  event.returnValue = ''
}
onMounted(() => {
  hydrated.value = true
  window.addEventListener('keydown', handleKeydown)
  window.addEventListener('beforeunload', beforeUnload)
})
onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleKeydown)
  window.removeEventListener('beforeunload', beforeUnload)
  clearTimeout(previewTimer)
  previewGeneration++
  destroyEditor()
})
</script>

<template>
  <div v-if="isArticle" class="kb-article-editor-entry">
    <button class="kb-editor-nav-button" type="button" :disabled="!hydrated" aria-label="网页内编辑" title="网页内编辑本文" @click="openEditor">
      <svg aria-hidden="true" viewBox="0 0 16 16" width="15" height="15" fill="none">
        <path d="M11.9 2.1a1.6 1.6 0 0 1 2.2 2.2L6 12.4l-3.2.8.8-3.2 8.3-7.9Z" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="m10.7 3.3 2 2" stroke="currentColor" stroke-width="1.35"/>
      </svg>
      <span class="kb-editor-nav-label">编辑本文</span>
    </button>
  </div>

  <Teleport to="body">
    <div v-if="isOpen" class="kb-editor-backdrop" @click.self="closeEditor">
      <section class="kb-editor-dialog" role="dialog" aria-modal="true" aria-label="Markdown 文章编辑器">
        <header class="kb-editor-header">
          <div class="kb-editor-heading">
            <div class="kb-editor-heading-title">
              <strong>编辑文章</strong>
              <span v-if="isDirty" class="kb-editor-dirty">未保存</span>
            </div>
            <span class="kb-editor-heading-path" :title="articlePath">{{ articlePath }}</span>
            <span class="kb-editor-status" :class="{ 'kb-editor-error': errorMessage }" :title="errorMessage || statusMessage">
              {{ loading ? '正在加载…' : errorMessage || statusMessage || 'Markdown 源文件是唯一内容来源' }}
            </span>
            <a v-if="commitUrl" class="kb-editor-commit-link" :href="commitUrl" target="_blank" rel="noopener noreferrer">查看 Commit</a>
            <span v-if="isAuthenticated" class="kb-editor-auth-state">已授权：{{ OWNER }}</span>
            <span v-else class="kb-editor-auth-state">未授权</span>
          </div>

          <div class="kb-editor-header-actions">
            <nav class="kb-editor-mobile-tabs" aria-label="编辑器视图">
              <button :class="{ active: activeTab === 'source' }" type="button" @click="activeTab = 'source'">源码</button>
              <button :class="{ active: activeTab === 'preview' }" type="button" @click="activeTab = 'preview'">预览</button>
            </nav>
            <button class="kb-editor-quiet-button" type="button" :disabled="busy" title="重新加载文章" @click="reloadArticle">重载</button>
            <button class="kb-editor-quiet-button" type="button" :disabled="loading || !fileSha" title="下载 Markdown" @click="downloadMarkdown">下载</button>
            <a class="kb-editor-quiet-button" :href="githubEditUrl" target="_blank" rel="noopener noreferrer" title="在 GitHub 上原生编辑本文">GitHub</a>
            <button v-if="!isAuthenticated" class="kb-editor-quiet-button" type="button" :disabled="busy" @click="openAuthorization">授权</button>
            <button v-else class="kb-editor-quiet-button" type="button" :disabled="busy" @click="logout">退出</button>
            <button class="kb-editor-save-button" type="button" :disabled="busy || !fileSha || !isDirty" @click="saveArticle">
              {{ saving ? '保存中' : isAuthenticated ? '保存' : '授权后保存' }}
            </button>
            <button class="kb-editor-close" type="button" aria-label="关闭编辑器" :disabled="busy" @click="closeEditor">×</button>
          </div>

          <form v-if="showAuth" class="kb-editor-auth-popover" @submit.prevent="authorize">
            <label for="kb-editor-pat">GitHub 细粒度访问令牌</label>
            <div class="kb-editor-token-row">
              <input id="kb-editor-pat" ref="tokenInput" type="password" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="github_pat_…" required :disabled="authBusy" />
              <button class="kb-editor-entry-button" type="submit" :disabled="authBusy">{{ authBusy ? '验证中…' : '验证身份' }}</button>
              <button class="kb-editor-quiet-button" type="button" :disabled="authBusy" @click="showAuth = false">取消</button>
            </div>
            <span>仅在当前网页运行内存中保留，不写入本地存储或仓库。令牌可写整个授权仓库，请仅授权 knowledge-base。</span>
            <div>
              <a href="https://github.com/settings/personal-access-tokens/new" target="_blank" rel="noopener noreferrer">创建令牌</a>
              <span aria-hidden="true"> · </span>
              <a href="https://github.com/zhanghuiwan/knowledge-base/blob/main/README.md#在线文章编辑" target="_blank" rel="noopener noreferrer">配置说明</a>
            </div>
          </form>
        </header>

        <main class="kb-editor-workspace" :data-active-tab="activeTab">
          <section class="kb-editor-pane kb-editor-source" aria-label="Markdown 源码">
            <div v-if="loading" class="kb-editor-loading">正在从 GitHub 读取文章…</div>
            <div v-else-if="fileSha" ref="editorHost" class="kb-editor-codemirror"></div>
            <div v-else class="kb-editor-loading">未能加载文章，请重新加载。</div>
          </section>
          <section class="kb-editor-pane kb-editor-preview-pane" aria-label="实时预览">
            <article ref="previewHost" class="kb-editor-preview vp-doc" v-html="previewHtml"></article>
          </section>
        </main>
      </section>
    </div>
  </Teleport>
</template>
