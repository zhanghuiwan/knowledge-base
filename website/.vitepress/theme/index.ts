import DefaultTheme from 'vitepress/theme'
import { h, onMounted, nextTick, watch } from 'vue'
import { useRoute } from 'vitepress'
import ArticleEditor from './components/ArticleEditor.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout: () => h(DefaultTheme.Layout, null, {
    'doc-before': () => h(ArticleEditor)
  }),
  setup() {
    const route = useRoute()
    let mermaid
    const renderDiagrams = async () => {
      await nextTick()
      if (!mermaid) {
        const module = await import('mermaid')
        mermaid = module.default
        mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'default' })
      }
      const nodes = document.querySelectorAll('.mermaid:not([data-processed])')
      if (nodes.length) await mermaid.run({ nodes: Array.from(nodes) })
    }
    onMounted(renderDiagrams)
    watch(() => route.path, renderDiagrams)
  }
}
