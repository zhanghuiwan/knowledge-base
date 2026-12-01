<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { basicSetup } from 'codemirror'
import { markdown } from '@codemirror/lang-markdown'
import { EditorView } from 'codemirror'
import MarkdownIt from 'markdown-it'
import mathjax3 from 'markdown-it-mathjax3'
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
let mermaidReady = false

const isDirty = computed(() => content.value !== originalContent.value)
const busy = computed(() => loading.value || saving.value || authBusy.value)

const markdownRenderer = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: false,
  typographer: false
})
markdownRenderer.use(mathjax3)
const defaultFence = markdownRenderer.renderer.rules.fence
markdownRenderer.renderer.rules.fence = (tokens, index, options, env, self) => {
  const token = tokens[index]
  if (token.info.trim() === 'mermaid') {
    return '<pre class="mermaid">' + markdownRenderer.utils.escapeHtml(token.content) + '</pre>'
  }
  return defaultFence
    ? defaultFence(tokens, index, options, env, self)
    : self.renderToken(tokens, index, options)
}

function stripFrontmatter(value: string) {
  return value.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '')
}

async function renderPreview() {
  if (!isOpen.value) return
  const generation = ++previewGeneration
  try {
    previewHtml.value = DOMPurify.sanitize(markdownRenderer.render(stripFrontmatter(content.value)), {
      FORBID_TAGS: ['iframe', 'object', 'embed', 'form', 'style', 'foreignObject'],
      FORBID_ATTR: ['srcset']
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
  const nodes = previewHost.value?.querySelectorAll('pre.mermaid:not([data-processed])')
  if (nodes && nodes.length) {
    try {
      const module = await import('mermaid')
      if (!mermaidReady) {
        module.default.initialize({
          startOnLoad: false,
          securityLevel: 'strict',
          theme: 'default'
        })
        mermaidReady = true
      }
      if (generation === previewGeneration && isOpen.value) await module.default.run({ nodes: Array.from(nodes) })
    } catch {
      // Preserve the source and leave an invalid diagram visible as text.
    }
  }
}
const previewHtml = ref('')

function destroyEditor() {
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
    <span class="kb-article-editor-entry-label">发现内容需要调整？</span>
    <button class="kb-editor-entry-button" type="button" @click="openEditor">
      <span aria-hidden="true">✎</span>
      网页内编辑
    </button>
  </div>

  <Teleport to="body">
    <div v-if="isOpen" class="kb-editor-backdrop" @click.self="closeEditor">
      <section class="kb-editor-dialog" role="dialog" aria-modal="true" aria-label="Markdown 文章编辑器">
        <header class="kb-editor-header">
          <div class="kb-editor-heading">
            <strong>编辑文章</strong>
            <span>{{ articlePath }}</span>
          </div>
          <div class="kb-editor-header-actions">
            <span v-if="isDirty" class="kb-editor-dirty">未保存</span>
            <button class="kb-editor-quiet-button" type="button"  :disabled="busy" @click="reloadArticle">重新加载</button>
            <button class="kb-editor-quiet-button" type="button"  :disabled="loading || !fileSha" @click="downloadMarkdown">下载 Markdown</button>
            <a class="kb-editor-quiet-button" :href="githubEditUrl" target="_blank" rel="noopener noreferrer">
              GitHub 原生编辑
            </a>
            <button class="kb-editor-close" type="button" aria-label="关闭编辑器"  :disabled="busy" @click="closeEditor">×</button>
          </div>
        </header>

        <div class="kb-editor-statusbar">
          <div class="kb-editor-status-copy">
            <span v-if="loading">正在加载文章…</span>
            <span v-else-if="errorMessage" class="kb-editor-error">{{ errorMessage }}</span>
            <span v-else>{{ statusMessage || 'Markdown 源文件是唯一内容来源' }}</span>
            <a v-if="commitUrl" :href="commitUrl" target="_blank" rel="noopener noreferrer">查看本次 Commit</a>
          </div>
          <div class="kb-editor-auth">
            <span v-if="isAuthenticated">已授权：{{ OWNER }}</span>
            <span v-else>未授权 · 可直接预览</span>
            <button v-if="!isAuthenticated" type="button" :disabled="busy" @click="openAuthorization">编辑授权</button>
            <button v-else type="button" :disabled="busy" @click="logout">退出授权</button>
          </div>
        </div>

        <form v-if="showAuth" class="kb-editor-setup-notice kb-editor-token-form" @submit.prevent="authorize">
          <label for="kb-editor-pat">GitHub 细粒度访问令牌</label>
          <div class="kb-editor-token-row">
            <input id="kb-editor-pat" ref="tokenInput" type="password" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="github_pat_…" required :disabled="authBusy" />
            <button class="kb-editor-entry-button" type="submit" :disabled="authBusy">{{ authBusy ? '验证中…' : '验证身份' }}</button>
            <button class="kb-editor-quiet-button" type="button" :disabled="authBusy" @click="showAuth = false">取消</button>
          </div>
          <span>仅在当前网页运行内存中保留，不写入本地存储或仓库。令牌可写整个授权仓库，请仅授权 knowledge-base。</span>
          <a href="https://github.com/settings/personal-access-tokens/new" target="_blank" rel="noopener noreferrer">创建令牌</a> ·
          <a href="https://github.com/zhanghuiwan/knowledge-base/blob/main/README.md#在线文章编辑" target="_blank" rel="noopener noreferrer">配置说明</a>
        </form>

        <nav class="kb-editor-mobile-tabs" aria-label="编辑器视图">
          <button :class="{ active: activeTab === 'source' }" type="button" @click="activeTab = 'source'">Markdown 源码</button>
          <button :class="{ active: activeTab === 'preview' }" type="button" @click="activeTab = 'preview'">实时预览</button>
        </nav>

        <main class="kb-editor-workspace" :data-active-tab="activeTab">
          <section class="kb-editor-pane kb-editor-source">
            <div class="kb-editor-pane-heading">Markdown 源码</div>
            <div v-if="loading" class="kb-editor-loading">正在从 GitHub 读取文章…</div>
            <div v-else-if="fileSha" ref="editorHost" class="kb-editor-codemirror"></div>
            <div v-else class="kb-editor-loading">未能加载文章，请重新加载。</div>
          </section>
          <section class="kb-editor-pane kb-editor-preview-pane">
            <div class="kb-editor-pane-heading">实时预览</div>
            <article ref="previewHost" class="kb-editor-preview vp-doc" v-html="previewHtml"></article>
          </section>
        </main>

        <footer class="kb-editor-footer">
          <span>保存直接创建 GitHub Commit；发布状态以 GitHub Actions 为准。</span>
          <div>
            <button class="kb-editor-quiet-button" type="button"  :disabled="busy" @click="closeEditor">取消</button>
            <button
              class="kb-editor-save-button"
              type="button"
              :disabled="busy || !fileSha || !isDirty"
              @click="saveArticle"
            >
              {{ saving ? '正在保存…' : isAuthenticated ? '保存到 GitHub' : '授权后保存' }}
            </button>
          </div>
        </footer>
      </section>
    </div>
  </Teleport>
</template>
