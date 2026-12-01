<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vitepress'
import { basicSetup } from 'codemirror'
import { markdown } from '@codemirror/lang-markdown'
import { EditorView } from 'codemirror'
import MarkdownIt from 'markdown-it'
import mathjax3 from 'markdown-it-mathjax3'
import { EDITOR_API_BASE } from '../editor-config'
import {
  clearEditorSession,
  getEditorSession,
  setEditorSession
} from '../editor-session'

const OWNER = 'zhanghuiwan'
const REPOSITORY = 'knowledge-base'
const BRANCH = 'main'
const API_BASE = EDITOR_API_BASE.replace(/\/+$/, '')

const route = useRoute()
const articleSlug = computed(() => {
  const match = route.path.match(/^\/articles\/([a-z0-9-]+)\/?$/i)
  return match ? decodeURIComponent(match[1]) : ''
})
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
const authenticatedLogin = ref('')
const editorHost = ref<HTMLElement | null>(null)
const previewHost = ref<HTMLElement | null>(null)
let editorView: EditorView | null = null
let mermaidReady = false

const isDirty = computed(() => content.value !== originalContent.value)
const apiConfigured = computed(() => Boolean(API_BASE))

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

function decodeBase64Utf8(value: string) {
  const binary = atob(value.replace(/\s/g, ''))
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0))
  return new TextDecoder().decode(bytes)
}

function stripFrontmatter(value: string) {
  return value.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '')
}

async function renderPreview() {
  previewHtml.value = markdownRenderer.render(stripFrontmatter(content.value))
  await nextTick()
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
      await module.default.run({ nodes: Array.from(nodes) })
    } catch {
      errorMessage.value = 'Mermaid 图表渲染失败，请检查图表语法。'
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
  if (!articlePath.value) return
  loading.value = true
  errorMessage.value = ''
  statusMessage.value = '正在从 GitHub 加载 Markdown…'
  commitUrl.value = ''
  try {
    const encodedPath = articlePath.value.split('/').map(encodeURIComponent).join('/')
    const response = await fetch(
      'https://api.github.com/repos/' + OWNER + '/' + REPOSITORY +
      '/contents/' + encodedPath + '?ref=' + BRANCH,
      { headers: { Accept: 'application/vnd.github+json' } }
    )
    const data = await response.json()
    if (!response.ok || !data.content || !data.sha) {
      throw new Error(data.message || '无法读取 GitHub 上的 Markdown 文件。')
    }
    const source = decodeBase64Utf8(data.content)
    fileSha.value = data.sha
    originalContent.value = source
    content.value = source
    statusMessage.value = '已加载最新版本'
    await createEditor()
    await renderPreview()
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '文章加载失败。'
    statusMessage.value = ''
  } finally {
    loading.value = false
  }
}

function openEditor() {
  isOpen.value = true
  activeTab.value = 'source'
}

function closeEditor() {
  if (isDirty.value && !window.confirm('当前修改尚未保存，确定关闭编辑器吗？')) return
  isOpen.value = false
  errorMessage.value = ''
  statusMessage.value = ''
  destroyEditor()
}

function loginWithGitHub() {
  if (!API_BASE) {
    errorMessage.value = '安全保存服务尚未部署。你仍可在此编辑和预览，或使用 GitHub 原生编辑入口。'
    return
  }
  const loginUrl = API_BASE + '/auth/login?return_to=' + encodeURIComponent(route.path)
  const popup = window.open(
    loginUrl,
    'knowledge-base-github-auth',
    'popup,width=620,height=760'
  )
  if (!popup) errorMessage.value = '浏览器阻止了授权弹窗，请允许此网站打开弹窗后重试。'
  else statusMessage.value = '请在新窗口完成 GitHub 授权。'
}

function handleAuthMessage(event: MessageEvent) {
  if (!API_BASE || event.origin !== new URL(API_BASE).origin) return
  const data = event.data
  if (!data || data.type !== 'knowledge-base-editor-auth' || typeof data.token !== 'string') return
  setEditorSession(data.token)
  isAuthenticated.value = true
  authenticatedLogin.value = data.login || 'GitHub 用户'
  errorMessage.value = ''
  statusMessage.value = '已通过 GitHub 身份验证。'
}

function consumeAuthFragment() {
  if (!window.location.hash.startsWith('#editor_token=')) return
  const params = new URLSearchParams(window.location.hash.slice(1))
  const token = params.get('editor_token')
  if (!token) return
  setEditorSession(token)
  isAuthenticated.value = true
  window.history.replaceState(null, '', window.location.pathname + window.location.search)
}

async function reloadArticle() {
  if (isDirty.value && !window.confirm('重新加载将丢弃当前未保存的修改，确定继续吗？')) return
  destroyEditor()
  await loadArticle()
}

async function saveArticle() {
  if (!API_BASE) {
    errorMessage.value = '网页内保存服务尚未配置。请先部署 services/editor-worker，并在 editor-config.ts 中填写 Worker 地址。'
    return
  }
  const token = getEditorSession()
  if (!token) {
    loginWithGitHub()
    return
  }
  if (!isDirty.value || saving.value || !fileSha.value) return

  saving.value = true
  errorMessage.value = ''
  statusMessage.value = '正在提交到 GitHub…'
  commitUrl.value = ''
  try {
    const response = await fetch(API_BASE + '/api/article', {
      method: 'PUT',
      headers: {
        Authorization: 'Bearer ' + token,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        path: articlePath.value,
        content: content.value,
        sha: fileSha.value,
        message: 'docs: update ' + articleSlug.value
      })
    })
    const data = await response.json()
    if (response.status === 401) {
      clearEditorSession()
      isAuthenticated.value = false
      throw new Error('GitHub 登录已过期，请重新登录后保存。')
    }
    if (response.status === 409) {
      throw new Error('GitHub 上的文章已被其他操作修改。请先重新加载最新版本，再重新应用你的修改。')
    }
    if (!response.ok || !data.ok) {
      throw new Error(data.message || data.error || '提交失败，请稍后重试。')
    }
    fileSha.value = data.content?.sha || fileSha.value
    originalContent.value = content.value
    commitUrl.value = data.commit?.url || ''
    statusMessage.value = '已提交到 GitHub。GitHub Actions 正在重新构建网站。'
  } catch (error) {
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
  authenticatedLogin.value = ''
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
  void renderPreview()
})

onMounted(() => {
  window.addEventListener('message', handleAuthMessage)
  window.addEventListener('keydown', handleKeydown)
  consumeAuthFragment()
})
onBeforeUnmount(() => {
  window.removeEventListener('message', handleAuthMessage)
  window.removeEventListener('keydown', handleKeydown)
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
            <button class="kb-editor-quiet-button" type="button" @click="reloadArticle">重新加载</button>
            <button class="kb-editor-quiet-button" type="button" @click="downloadMarkdown">下载 Markdown</button>
            <a class="kb-editor-quiet-button" :href="githubEditUrl" target="_blank" rel="noopener noreferrer">
              GitHub 原生编辑
            </a>
            <button class="kb-editor-close" type="button" aria-label="关闭编辑器" @click="closeEditor">×</button>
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
            <span v-if="isAuthenticated">已登录：{{ authenticatedLogin || 'GitHub' }}</span>
            <span v-else-if="apiConfigured">尚未登录 GitHub</span>
            <span v-else>网页保存服务未配置</span>
            <button v-if="apiConfigured && !isAuthenticated" type="button" @click="loginWithGitHub">登录 GitHub</button>
            <button v-else-if="apiConfigured && isAuthenticated" type="button" @click="logout">退出授权</button>
          </div>
        </div>

        <div v-if="!apiConfigured" class="kb-editor-setup-notice">
          当前已支持 Markdown 编辑、实时预览和下载。要直接提交到 GitHub，需要先部署仓库中的
          <code>services/editor-worker</code>，再配置 <code>editor-config.ts</code>。
          <a href="https://github.com/zhanghuiwan/knowledge-base/blob/main/services/editor-worker/README.md" target="_blank" rel="noopener noreferrer">查看部署说明</a>。
          在此之前，可以使用右上角的 GitHub 原生编辑入口保存。
        </div>

        <nav class="kb-editor-mobile-tabs" aria-label="编辑器视图">
          <button :class="{ active: activeTab === 'source' }" type="button" @click="activeTab = 'source'">Markdown 源码</button>
          <button :class="{ active: activeTab === 'preview' }" type="button" @click="activeTab = 'preview'">实时预览</button>
        </nav>

        <main class="kb-editor-workspace" :data-active-tab="activeTab">
          <section class="kb-editor-pane kb-editor-source">
            <div class="kb-editor-pane-heading">Markdown 源码</div>
            <div v-if="loading" class="kb-editor-loading">正在从 GitHub 读取文章…</div>
            <div v-else ref="editorHost" class="kb-editor-codemirror"></div>
          </section>
          <section class="kb-editor-pane kb-editor-preview-pane">
            <div class="kb-editor-pane-heading">实时预览</div>
            <article ref="previewHost" class="kb-editor-preview vp-doc" v-html="previewHtml"></article>
          </section>
        </main>

        <footer class="kb-editor-footer">
          <span v-if="apiConfigured">保存将直接创建 GitHub Commit，并触发网站自动部署。</span>
            <span v-else>在线提交服务尚未配置；可下载 Markdown 或使用 GitHub 原生编辑。</span>
          <div>
            <button class="kb-editor-quiet-button" type="button" @click="closeEditor">取消</button>
            <button
              class="kb-editor-save-button"
              type="button"
              :disabled="loading || saving || !isDirty"
              @click="saveArticle"
            >
              {{ saving ? '正在保存…' : '保存到 GitHub' }}
            </button>
          </div>
        </footer>
      </section>
    </div>
  </Teleport>
</template>
